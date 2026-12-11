"""Learn which supported native actions change full-game value under a known randomized behavior."""
import argparse
from pathlib import Path

import prepare_native_action_returns37 as prep
import train_goal_recruit37 as architecture

d, r, mix, np, c, store, L = prep.d, prep.r, prep.mix, prep.np, prep.c, prep.store, prep.L
torch = r.torch
OUT, RUN = prep.OUT, prep.RUN
ROLES = ("terminal", "boundary")
EPOCHS, BATCH = 8, 512


def action_values(model, f, ids):
    return torch.tanh(model.corrections(f, ids))


def choose(values, reference):
    # Both heads share an encoder but use different sibling action/return draws.
    # Agreement is a conservative decision rule, not an uncertainty interval.
    p = reference.softmax(1)
    incumbent = reference.argmax(1)
    base = values[torch.arange(len(values), device=values.device), incumbent]
    gain = (values - base[:, None]).amin(-1)
    cost = .04*(reference.max(1, keepdim=True).values - reference)
    score = (gain-cost).masked_fill(p < .04, -torch.inf)
    value, target = score.max(1)
    return torch.where(value > .04, target, incumbent)


class Policy:
    def __init__(self, expert, model, n):
        self.expert, self.model = expert, model
        self.changed = np.zeros(n, int)
        self.families = np.zeros((n, 16), int)
        self.paid_changed = np.zeros(n, int)
        self.declined_original_paid = np.zeros(n, int)

    def __call__(self, f, ids, logits, lanes):
        scores = self.expert(f, ids, logits, lanes)
        turns = np.rint(20*f[:, 0]).astype(int)
        ref = scores.astype(np.float32)/.5
        p = np.exp(ref-ref.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        keep = np.flatnonzero((turns >= 4) & (turns <= 14) & ((p >= .04).sum(1) >= 2))
        if not len(keep):
            return scores
        ff, ii = d.public(f[keep], ids[keep])
        with torch.inference_mode():
            values = action_values(self.model, torch.from_numpy(ff).cuda(), torch.from_numpy(ii).cuda())
            selected = choose(values, torch.from_numpy(ref[keep]).cuda()).cpu().numpy()
        old = ref[keep].argmax(1)
        changed = np.flatnonzero(selected != old)
        if len(changed):
            k, a = keep[changed], selected[changed]
            if not np.all(p[k, a] >= .039999):
                raise ValueError("Rank learner proposed an unsupported action")
            ll = lanes[k]
            scores[k, a] = scores[k, old[changed]]+1.
            self.changed[ll] += 1
            group = np.digitize(a, [1,2,3,4,5,6,7,L.A_BUY,L.A_SELL,L.A_ACTIVATE,L.A_CHOOSE,L.A_PLAY,L.A_MAGNETIZE,196,197])
            self.families[ll, group] += 1
            self.paid_changed[ll] += (a == L.A_UPGRADE) & (f[k, 11] > 0)
            self.declined_original_paid[ll] += (old[changed] == L.A_UPGRADE) & (f[k, 11] > 0)
        return scores


def load(s, i, role):
    data = mix.read(d.OUT/str(s)/f"block-{i:03d}.json")
    aux = mix.read(OUT/str(s)/f"target-{i:03d}.json")
    if data["sha256"] != aux["raw_sha"] or aux["n"] != data["examples"]:
        raise ValueError("Cross-fit targets do not belong to this native action tape")
    with np.load(data["arrays"]) as a, np.load(aux["path"]) as y:
        ref = torch.from_numpy(a["reference"]).cuda()
        keep = (ref.softmax(1) >= .04).sum(1) >= 2
        take = keep.cpu().numpy()
        arrays = [a["f"][take], a["ids"][take], a["act"][take].astype(np.int64), a["side"][take].astype(np.int64),
                  a["weight"][take], y["targets"][take, ROLES.index(role)]]
    return [torch.from_numpy(v).cuda() for v in arrays]+[ref[keep]]


def objective(model, arrays, ix):
    f, ids, act, side, w, y, ref = [a[ix] for a in arrays]
    p = ref.softmax(1)
    values = action_values(model, f, ids)
    rel = values-(p[:, :, None]*values).sum(1, keepdim=True)
    rows = torch.arange(len(ix), device=f.device)
    observed = rel[rows, act, side]
    penalty = .03*(p*rel[rows, :, side].square()).sum(1)
    err = (observed-y).square()
    loss = (w*(err+penalty)).sum()/w.sum()
    with torch.no_grad():
        changed = (choose(values, ref) != ref.argmax(1)).sum()
        stats = torch.stack((w.sum(), (w*err).sum(), (w*y.square()).sum(), changed, w.new_tensor(len(w))))
    return loss, stats


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, _, cat, _, ref = r.train.field.inputs()
        qualified = mix.read(OUT/"qualification.json")
        if not qualified["eligible"]:
            raise ValueError("No two-seed cross-fit boundary qualification")
        protocol = OUT/"training-protocol.json"
        store.freeze(protocol, dict(code=r.train.sha(Path(__file__)), encoder=r.train.sha(Path(architecture.__file__)),
            prep=r.train.sha(OUT/"credit-protocol.json"), qualification=r.train.sha(OUT/"qualification.json"),
            archive=r.train.sha(d.OUT/"data-protocol.json"), bank=ref["replay_banks"]["warmstart"],
            engine=engine.build_info()["source_hash"], roles=ROLES, seeds=list(d.SEEDS), epochs=EPOCHS, batch=BATCH,
            model="Reuse the validated public entity/position/target network architecture, random initialization separately for each seed; action values start at zero. For every recorded T4..14 state with >=2 native choices at true behavior probability >=.04, fit the observed utility residual to A(s,executed) minus sum_a p_behavior(a|s)*A(s,a). Both the executed action and all 245 public reference logits belong to the same recorded decision. Keep actual low-probability draws at qualifying states in the loss to preserve the known randomization moment. Two heads share the state encoder and fit different stochastic siblings. Each head bounded by tanh. This is an action-effect contrast under subsequent behavior, without claiming an optimal Q function.",
            targets="MC control learns actual terminal utility, BOUNDARY learns the fixed cross-fit blend at the next completed round. Both subtract identical out-of-root pre-state value and train eight full passes, AdamW .0004 decay .001, gradient cap 1, probability-weighted contrast ridge .03, inverse decision count per reached turn weights. Same initial tensors, batch schedule, data support. No behavioral hindsight imitation or synthetic preference label.",
            deploy="Only current allowed observations and original Gen24 action logits. Keep every legal option; where alternatives have recorded behavior probability >=.04 under temperature .5, compare both heads' utility differences to the original greedy option. Use the smaller difference, subtract .04 times the behavioral log-probability gap, switch only if >.04. Execute this rule at each eligible recruiting decision with no access to an actual later state. No sampling, privileged information or test-time rollouts. Agreement is a decision heuristic, not a statistical confidence bound.",
            evaluation="Fixed eighth epoch for four policies. No use of running held loss for checkpoint selection. Execute all endpoints on 256 new ordinary training-bank openings per policy versus both original parents, actual economic starts, and the same-data terminal-MC control. Comparisons keep all games, including no policy differences. Only open 40-source development for a role that beats own economic start and own 6M in BOTH seeds, average own-6M gain >=.10, both models alter actions in >=16 games and exhibit voluntary payment followed by operation. BOUNDARY additionally must beat TERMINAL in both seeds. Report actual mean rank, first/top4/eighth and paired uncertainty."))
        if mode == "register":
            return
        r.torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.32)
        if mode == "smoke":
            torch.manual_seed(19001)
            model = architecture.GoalActor(cat).cuda()
            arrays = load(19001, 0, "boundary")
            ix = torch.arange(0, min(len(arrays[0]), 256), device="cuda")
            ref = arrays[-1][ix]
            with torch.no_grad():
                values = action_values(model, arrays[0][ix], arrays[1][ix])
                if values.abs().max() != 0 or not torch.equal(choose(values, ref), ref.argmax(1)):
                    raise ValueError("Initial return policy is not exactly its operating parent")
            loss, stats = objective(model, arrays, ix)
            loss.backward()
            grad = float(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None))
            if not np.isfinite(grad) or grad <= 0:
                raise ValueError("No randomized action-effect signal reaches the model")
            store.freeze(OUT/"optimizer-fixture.json", dict(protocol=r.train.sha(protocol), used=len(ix), grad=grad,
                        initial_exact=True, loss=float(loss.detach()), mass=float(stats[0])))
            return
        if mix.read(OUT/"optimizer-fixture.json")["protocol"] != r.train.sha(protocol):
            raise ValueError("Optimizer fixture predates model protocol")
        locked = {}
        for epoch in range(1, EPOCHS+1):
            for s in d.SEEDS:
                for role in ROLES:
                    path = OUT/str(s)/role/f"epoch-{epoch}.json"
                    if path.exists():
                        locked[f"{s}-{role}"] = mix.read(path)["checkpoint"]
                        continue
                    torch.manual_seed(s)
                    model = architecture.GoalActor(cat).cuda()
                    opt = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=.001)
                    if epoch > 1:
                        rec = mix.read(path.parent/f"epoch-{epoch-1}.json")["checkpoint"]
                        r.train.old.expect_sha(Path(rec["path"]), rec["sha256"])
                        state = torch.load(rec["path"], map_location="cuda", weights_only=True)
                        model.load_state_dict(state["model"])
                        opt.load_state_dict(state["optimizer"])
                    results = {}
                    for part in ("fit", "held"):
                        fit = part == "fit"
                        model.train(fit)
                        rng = np.random.default_rng(np.random.SeedSequence([s, epoch, 37261]))
                        blocks = [i for i in range(d.BLOCKS) if (i % 4 != 3) == fit]
                        totals = np.zeros(5)
                        for i in rng.permutation(blocks):
                            if (mix.research.RUN/"pause.requested").exists():
                                return
                            i = int(i)
                            if epoch == 1:
                                rec = mix.read(OUT/str(s)/f"target-{i:03d}.json")
                                r.train.old.expect_sha(Path(rec["path"]), rec["sha"])
                                raw = mix.read(d.OUT/str(s)/f"block-{i:03d}.json")
                                r.train.old.expect_sha(Path(raw["arrays"]), raw["sha256"])
                            arrays = load(s, i, role)
                            n = len(arrays[0])
                            order = torch.as_tensor(rng.permutation(n) if fit else np.arange(n), device="cuda")
                            with torch.set_grad_enabled(fit):
                                for ix in order.split(BATCH):
                                    loss, stats = objective(model, arrays, ix)
                                    if not torch.isfinite(loss):
                                        raise ValueError("Nonfinite action effect loss")
                                    if fit:
                                        opt.zero_grad(set_to_none=True)
                                        loss.backward()
                                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                                        opt.step()
                                    totals += stats.detach().double().cpu().numpy()
                        results[part] = dict(mse=totals[1]/totals[0], zero=totals[2]/totals[0],
                            changed=int(totals[3]), decisions=int(totals[4]), weighted_turns=totals[0])
                    checkpoint = RUN/str(s)/role/f"epoch-{epoch}.pt"
                    store.durable(checkpoint, lambda fd:torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                        epoch=epoch, seed=s, role=role), fd))
                    ck = dict(path=str(checkpoint), sha256=r.train.sha(checkpoint))
                    store.freeze(path, dict(epoch=epoch, metrics=results, checkpoint=ck))
                    locked[f"{s}-{role}"] = ck
                    print(s, role, epoch, results, flush=True)
        store.freeze(OUT/"trained.json", locked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "smoke", "train"))
    main(p.parse_args().mode)
