"""Use paired ordinary-game returns to learn whether and how to complete native target prompts."""
import argparse
from hashlib import blake2b
from pathlib import Path
from unittest.mock import patch

import test_repeated_cancel37 as repeat

train, base, study, r, c, mix = repeat.train, repeat.base, repeat.study, repeat.r, repeat.c, repeat.mix
torch, np, L, store = train.torch, train.np, train.L, train.store
OUT = train.OUT.parent / "prompt-completion-v1"
RUN = train.RUN.parent / OUT.name
KEYS = {19001: 641_735_037, 29003: 651_735_037}
END = 96
CHOICE = slice(L.A_CHOOSE, L.A_CHOOSE + L.N_CHOICE)


class Completion(torch.nn.Module):
    def __init__(self, card_width):
        super().__init__()
        self.context = torch.nn.Sequential(torch.nn.Linear(L.F["board"][0] + 3 + card_width, 32),
                                           torch.nn.Tanh())
        self.answer = torch.nn.Linear(32, 1)
        self.target = torch.nn.Sequential(torch.nn.Linear(32 + L.ITEM_F + card_width, 24), torch.nn.Tanh(),
                                          torch.nn.Linear(24, 1))
        for layer in (self.answer, self.target[-1]):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        self.answer.bias.data.fill_(-.25)

    def logits(self, glob, options, prior, legal):
        ctx = self.context(glob)
        complete = self.answer(ctx).squeeze(1)
        residual = self.target(torch.cat((ctx[:, None].expand(-1, options.shape[1], -1), options), -1)).squeeze(-1)
        target = (prior + residual).masked_fill(~legal, -1e9).log_softmax(1)
        return torch.cat((torch.nn.functional.logsigmoid(-complete[:, None]),
                          torch.nn.functional.logsigmoid(complete[:, None]) + target), 1), complete


def receipt(seed, update):
    return OUT / str(seed) / f"update-{update:03}.json"


def restore(cat, seed, update):
    actor = train.restore(cat, seed, "whole", 0)[0]
    torch.manual_seed(seed + 1472)
    head = Completion(actor.actor.card.embedding_dim + actor.actor.printed.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.0001)
    if update:
        ck = mix.read(receipt(seed, update))["checkpoint"]
        path = Path(ck["path"])
        r.train.old.expect_sha(path, ck["sha256"])
        z = torch.load(path, weights_only=True, map_location="cpu")
        if (z["seed"], z["update"], z["next_key"]) != (seed, update, KEYS[seed] + (update + 1) * 128):
            raise ValueError("Wrong trained prompt model or sampler")
        head.load_state_dict(z["head"])
        opt.load_state_dict(z["opt"])
    return actor, head, opt


class Controller(torch.nn.Module):
    def __init__(self, actor, head, seed, key, sibling, mode):
        super().__init__()
        self.actor, self.head, self.mode = actor, head, mode
        self.stream = [np.random.default_rng([seed, key, i, sibling, 37081]) for i in range(32)]
        self.indices = np.zeros(32, int)
        self.last_cancel = [None] * 32
        self.seen = [[] for _ in range(32)]
        self.tape = []

    def bind(self, obs, own):
        self.own = own
        self.slots = own[obs["action_mask"][own].sum(1) > 1]
        self.prompts = {}
        for slot in own[obs["action_mask"][own, L.A_CANCEL]]:
            # Same menu only if every learner-visible card, state and native legal flag agrees.
            sig = blake2b(digest_size=16)
            for key, end in (("features", L.F["choice"][1]), ("cards", L.C["choice"][1]), ("action_mask", 245)):
                sig.update(obs[key][slot, :end].tobytes())
            self.prompts[int(slot) // 8] = (sig.digest(), int(obs["cards"][slot, L.C["pending_src"][0]]))

    def accepted(self, moves):
        for slot in self.own:
            h = int(slot) // 8
            if moves[slot] == L.A_CANCEL and h in self.prompts:
                self.last_cancel[h] = (int(self.indices[h]), self.prompts[h][0])
            self.indices[h] += 1

    def forward(self, f, ids, mask, hero):
        pad = torch.arange(32).clamp(max=len(f) - 1)
        z = self.actor(f[pad], ids[pad], mask[pad], hero[pad])[:len(f)].clone()
        cand = mask[:, CHOICE]
        loc = torch.where((z.argmax(1) == L.A_CANCEL) & cand.any(1) & mask[:, L.A_CANCEL])[0]
        if not len(loc):
            return z
        if not torch.all(mask[loc].sum(1) == cand[loc].sum(1) + 1):
            raise ValueError("Cancellable target menu contains a third native action family")
        lanes = (self.slots[loc.numpy()] // 8).tolist()
        data = self.actor.actor
        card_offset = L.C["board"][0]
        src = torch.tensor([self.prompts[h][1] for h in lanes])
        target = ids[loc, L.C["choice"][0] - card_offset:L.C["choice"][1] - card_offset].long()
        unit = f[loc, slice(*L.F["choice"])].reshape(len(loc), L.N_CHOICE, L.ITEM_F)
        repeated = torch.tensor([self.last_cancel[h] == (int(self.indices[h]) - 2, self.prompts[h][0]) for h in lanes])
        legal = cand[loc]
        scores = z[loc, CHOICE].masked_fill(~legal, -1e9)
        offset = scores.max(1).values
        prior = (scores - offset[:, None]).clamp(min=-16)
        ctx = torch.cat((torch.asinh(f[loc, :L.F["board"][0]]), repeated[:, None].float(),
                         legal.sum(1, keepdim=True) / L.N_CHOICE,
                         (z[loc, L.A_CANCEL] - offset).clamp(max=12)[:, None] / 4,
                         data.card(src), data.printed[src]), 1)
        options = torch.cat((torch.asinh(unit), data.card(target), data.printed[target]), -1)
        lp, complete = self.head.logits(ctx, options, prior, legal)
        if self.mode == "sample":
            noise = torch.tensor(np.stack([self.stream[h].gumbel(size=lp.shape[1]) for h in lanes]))
            picked = (lp + noise).argmax(1)
        elif self.mode == "always":
            picked = scores.argmax(1) + 1
        elif self.mode == "initial" or self.mode == "learned":
            picked = torch.where(complete > 0, lp[:, 1:].argmax(1) + 1, 0)
        else:
            raise ValueError(self.mode)
        actions = torch.where(picked > 0, L.A_CHOOSE + picked - 1, L.A_CANCEL)
        if not mask[loc, actions].all():
            raise ValueError("Illegal native prompt choice")
        if self.mode == "sample":
            self.tape.append((ctx, options, prior, legal, picked, lp[torch.arange(len(loc)), picked], torch.tensor(lanes)))
        for j, h in enumerate(lanes):
            self.seen[h].append(dict(index=int(self.indices[h]), source=int(src[j]), turn=int(round(float(f[loc[j], 0]) * 20)),
                                     repeat=bool(repeated[j]), options=int(legal[j].sum()), actual=int(actions[j])))
        z[loc] = -1e9
        z[loc, actions] = 0
        return z


def play(field, actor, head, seed, key, sibling, mode):
    policy = Controller(actor, head, seed, key, sibling, mode)
    observe, step = c.observation, c.step
    def bind(env, seats, live):
        obs, own, moves = observe(env, seats, live)
        policy.bind(obs, own)
        return obs, own, moves
    def apply(env, live, moves, obs):
        result = step(env, live, moves, obs)
        policy.accepted(moves)
        return result
    with patch.object(c, "observation", bind), patch.object(c, "step", apply):
        rows, cost, _ = base.play(study.engine, field, policy, key, 32, False, seed)
    for g, events in zip(rows, policy.seen, strict=True):
        if any(g["actions"][e["index"]] != e["actual"] for e in events):
            raise ValueError("Recorded and observed native actions differ")
        g["completion"] = events
    return rows, cost, policy.tape


def learn(head, opt, pairs):
    entries, advantages = [], []
    base.source_parity({i: [p[0]] for i, p in enumerate(pairs)})
    for side, (rows, _, tape) in enumerate(pairs):
        other = pairs[1 - side][0]
        if [g["native_seed"] for g in rows] != [g["native_seed"] for g in other]:
            raise ValueError("Sibling terminal advantages are not paired by opening")
        delta = torch.tensor([(b["placement"] - a["placement"] + 2.1 * (
            (a["placement"] == 1) - (b["placement"] == 1))) / 4 for a, b in zip(rows, other, strict=True)])
        for entry in tape:
            entries.append(entry[:-1])
            advantages.append(delta[entry[-1]])
    if not entries:
        return dict(eligible=0, updated=False)
    ctx, targets, prior, legal, picked, old = [torch.cat(v) for v in zip(*entries, strict=True)]
    adv = torch.cat(advantages)
    n = torch.arange(len(adv))
    with torch.no_grad():
        actual = head.logits(ctx, targets, prior, legal)[0][n, picked]
        error = float((actual - old).abs().max())
        if error > .0001:
            raise ValueError("Replay changed a sampled prompt probability")
    for _ in range(2):
        lp, _ = head.logits(ctx, targets, prior, legal)
        ratio = (lp[n, picked] - old).exp()
        surrogate = torch.minimum(ratio * adv, ratio.clamp(.85, 1.15) * adv)
        # The expectation is over 64 trajectories; each episode contributes its sum of score functions.
        loss = -surrogate.sum() / 64 - .002 * (-(lp.exp() * lp).sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite completion gradient")
        opt.step()
    return dict(eligible=len(adv), nonzero_advantages=int((adv != 0).sum()),
                answered=int((picked > 0).sum()), preupdate_logprob_error=error, grad_norm=float(norm), updated=True)


def register():
    if not mix.read(repeat.OUT / "results.json")["decisions"]["answer"]["qualifies"]:
        raise ValueError("No independent development evidence for target completion")
    store.freeze(OUT / "protocol.json", dict(code=r.train.sha(Path(__file__)), evidence=r.train.sha(repeat.OUT / "results.json"),
        native=study.repair.NEW, start={s: study.control.state_at(s, 384) for s in KEYS}, keys=KEYS, updates=END,
        normal_keys=[661735037 + 64 * j for j in range(8)], seals=0,
        question="Can the actor learn when and which visible target to answer using terminal return, including the "
        "first cancellation opportunity? Prior interventions answered only a demonstrably repeating prompt and saw "
        "no change in firsts. Source is genuinely provided in the learner observation; the original compact actor "
        "does not condition its choice-target ranking on that source.",
        model="Freeze each B0 native economic/ordering policy. At a cancellable native prompt where B0 would cancel "
        "and there is at least one visible option, a trained actor factorizes cancel/complete and conditional target. "
        "Public input = predecision globals, visible option attributes and card embeddings, own pending source, base "
        "margins/counts and whether this exact prompt was cancelled two accepted learner actions ago. No state hash "
        "used as semantic feature. Target logit uses B0 conditional score and learned source/context by option "
        "interaction. Initial greedy has negative complete log-odds and exactly reproduces B0. Other actions chosen "
        "by B0. Sampling and greedy hierarchical decoding are declared separately. No forced upgrade or script targets.",
        learning="Two independent training seeds. Each update pairs 32 new full native training-bank openings, "
        "two independent prompt sampling streams per opening. No randomness in other actor choices. Both siblings "
        "finish; use each sibling's original rank plus 2.1 first-place utility as the independent action baseline for "
        "the other. Two full-batch clipped ratio steps on actual prompt decisions only, original per-trajectory "
        "objective, entropy .002, gradient cap 1, AdamW .003. Raw rank separately. Fixed 96 updates. Receipts and "
        "checksummed raw action histories; checkpoint includes optimizer and next deterministic environment/policy keys.",
        evaluation="Lock both endpoints. 256 fresh shared ordinary training-bank starts/seed, paired native greedy "
        "natural, unconditional best legal answer whenever B0 would cancel, previously measured repeat-only script, "
        "and learned head. Report mean/first/top-four/eighth, autonomous paid/follow and interventions by repeat "
        "status. Require positive learned gain over B0 in each seed, equal mean >=.10 and paired 95% lower>0, >=16 "
        "changed openings per seed, top4/8th point no worse than 2pp per seed. Report contrasts vs both scripts and "
        "mark contextual superiority only when positive vs both in both seeds and positive pooled lower bounds. "
        "No formal success from prompt skill alone, no deployment or held-out source exposure."))


def run():
    field, cat, _, _ = study.inputs()
    if not (OUT / "engineering.json").exists():
        checks = {}
        for seed in KEYS:
            actor, head, opt = restore(cat, seed, 0)
            key = KEYS[seed] + 64
            natural = repeat.play(field, actor, key, seed, "natural")["rows"]
            initial, _, _ = play(field, actor, head, seed, key, 0, "initial")
            if any(a["actions"] != b["actions"] or a["placement"] != b["placement"] or a["sources"] != b["sources"]
                   for a, b in zip(natural, initial, strict=True)):
                raise ValueError("Initialized prompt head changed the original full-game greedy policy")
            events = [e for g in initial for e in g["completion"]]
            if not any(e["source"] for e in events) or not any(e["options"] > 1 for e in events):
                raise ValueError("Fixture did not cover an identifiable source and multi-target menu")
            checks[seed] = dict(identical_full_games=len(initial), active_prompts=len(events),
                                with_source=sum(e["source"] != 0 for e in events),
                                multiple=sum(e["options"] > 1 for e in events), repeated=sum(e["repeat"] for e in events))
        store.freeze(OUT / "engineering.json", checks)
    models = {}
    for i in range(1, END + 1):
        for seed in KEYS:
            if base.paused():
                return
            destination = receipt(seed, i)
            if destination.exists():
                continue
            if seed not in models:
                models[seed] = restore(cat, seed, i - 1)
            actor, head, opt = models[seed]
            key = KEYS[seed] + 128 * i
            pairs = [play(field, actor, head, seed, key, side, "sample") for side in (0, 1)]
            stats = learn(head, opt, pairs)
            path = RUN / str(seed) / f"update-{i:03}.pt"
            store.durable(path, lambda fd: torch.save(dict(seed=seed, update=i, next_key=key + 128,
                head=head.state_dict(), opt=opt.state_dict()), fd))
            tape = path.with_suffix(".json.gz")
            digest = c.gzip_write(tape, [rows for rows, _, _ in pairs])
            store.freeze(destination, dict(seed=seed, i=i, key=key, checkpoint=dict(path=str(path), sha256=r.train.sha(path)),
                tape=dict(path=str(tape), sha256=digest), costs=[p[1] for p in pairs],
                outcomes=[mix.dev.score(p[0]) for p in pairs], **stats))
            print(seed, i, stats, flush=True)
    store.freeze(OUT / "locked.json", {s: mix.read(receipt(s, END))["checkpoint"] for s in KEYS})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "train"))
    args = cli.parse_args()
    register()
    if args.mode == "train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
            run()
