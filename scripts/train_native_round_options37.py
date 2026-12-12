"""Learn executable full-round operating options from the actual native recruitment histories."""
import argparse
from pathlib import Path

import train_native_iql37 as offline

base, order, dataset = offline.base, offline.order, offline.dataset
mix, store, torch, np, L, r = offline.mix, offline.store, offline.torch, offline.np, offline.L, offline.r
OUT = offline.OUT.parent / "native-round-options-v1"
RUN = offline.RUN.parent / OUT.name
EPOCHS = 5


def protocol():
    store.freeze(OUT / "protocol.json", dict(code=r.train.sha(Path(__file__)),
        dataset=r.train.sha(offline.OUT / "data-lock.json"), base_fit=r.train.sha(offline.OUT / "training-protocol.json"),
        base_weights={s:mix.read(offline.OUT/"locked.json")[f"{s}-bc"] for s in dataset.SEEDS},
        seeds=dataset.SEEDS, fit_blocks=offline.FIT, epochs=EPOCHS, native=order.study.repair.NEW,
        question="One-step payment gating collapsed to decline. Can an entire sequence, including shopping and selling, "
                 "be elicited by a command set before the round? Prior goal conditioning used signed realized outcomes; "
                 "here no placement or victory enters lower policy fitting. A future high-level policy may be learned "
                 "only on prospectively assigned, actually executed commands, never by treating achieved modes as interventions.",
        model="Own frozen epoch-4 unweighted native clone; learn residual family and public entity scores conditioned on "
              "one command for a whole recruit turn, visible current economy and strictly previous elective transaction counts. "
              "No mask changes; retain native position scores relative to best nonmove. Four achieved modes encode whether "
              "a positive-fee purchase of a tavern level occurred, and whether both a sale and a shop purchase occurred, "
              "among elective actions this turn, in either order. The mode is a training condition, not an observed feature "
              "or label for the value of upgrading. At deployment it must be selected prospectively. No current action, "
              "future, source identity or terminal result is passed to the lower policy.",
        optimize="T2 through T14. For every training shard/epoch sample up to 192 different turns for EACH observed "
                 "mode without replacement; select up to eight distinct positions per turn, uniformly, plus the actual "
                 "first positive-fee, sale or shop purchase decision if present. Deduplicate within turn; normalize total "
                 "loss per selected turn equally. Conditional likelihood on exact legal actions with squared residual "
                 "penalty .0005, AdamW .002, weight decay .0001, grad norm 2 on residual only. Fixed 5 epochs.",
        coverage_gate="Each mode must be observed on at least 64 independent fit openings in each seed. If not, stop. "
                      "Hold every eighth block out. Offline likelihood is diagnostic, not a rank or controllability test.",
        execution_gate="256 new shared normal 185-bank openings; fixed one assigned turn T3..10 per root, balanced. "
                       "Run all four fixed commands in that turn, greedy unweighted clone otherwise, plus clone alone. "
                       "Denominator includes dead, missed and infeasible. Average across the other factor within opening. "
                       "Each seed: paid-command increase in actual positive-fee elective payment >=.10 and turnover-command "
                       "increase in actual sell AND buy >=.08, both paired-root 95% lower bounds >0. After payment also "
                       "report deployment and unscaled complete ranks. Only a pass motivates learning the high-level choices; "
                       "assigned commands are not autonomous timing or independent promotion. No protected source."))


def flags(action, fee):
    return np.column_stack(((action == L.A_UPGRADE) & (fee > 0),
                            (action >= L.A_SELL) & (action < L.A_ACTIVATE),
                            (action >= L.A_BUY) & (action < L.A_SELL),
                            (action >= L.A_PLAY) & (action < L.A_MOVE))).astype(np.int16)


def rounds(lane, turns, events):
    start = np.r_[0, 1 + np.flatnonzero((lane[1:] != lane[:-1]) | (turns[1:] != turns[:-1]))]
    end = np.r_[start[1:], len(lane)]
    prefix = np.cumsum(events, axis=0, dtype=np.int32) - events
    previous = prefix - np.repeat(prefix[start], end - start, axis=0)
    total = previous[end - 1] + events[end - 1]
    mode = 2 * (total[:, 0] > 0).astype(int) + ((total[:, 1] > 0) & (total[:, 2] > 0))
    return start, end, previous, mode


def read_rounds(d):
    f = d["f"]
    lane = d["lane"]
    turns = np.rint(20 * f[:, 0]).astype(int)
    events = flags(d["action"], f[:, 11])
    return f, lane, turns, events, *rounds(lane, turns, events)


def fixture():
    lane = np.array([0, 0, 0, 0, 1])
    turn = np.array([3, 3, 3, 4, 4])
    actions = np.array([L.A_SELL, L.A_UPGRADE, L.A_BUY, L.A_PLAY, L.A_UPGRADE])
    ev = flags(actions, np.array([3, 1, 2, 1, 0]))
    a, b, past, mode = rounds(lane, turn, ev)
    assert mode.tolist() == [3, 0, 0] and a.tolist() == [0, 3, 4] and b.tolist() == [3, 4, 5]
    assert past[2].tolist() == [1, 1, 0, 0] and not past[[0, 3, 4]].any()
    changed = ev.copy()
    changed[1:] = 0
    assert np.array_equal(rounds(lane, turn, changed)[2][:2], past[:2])


def coverage():
    dest = OUT / "coverage.json"
    if dest.exists():
        return mix.read(dest)
    counts = {}
    for s in dataset.SEEDS:
        roots = np.zeros(4, int)
        nturn = np.zeros(4, int)
        for i in offline.FIT:
            if base.paused():
                return None
            with offline.shard(s, i, "actor") as d:
                _, lane, turns, _, start, _, _, mode = read_rounds(d)
            valid = (turns[start] >= 2) & (turns[start] <= 14)
            for m in range(4):
                found = start[valid & (mode == m)]
                roots[m] += len(np.unique(lane[found]))
                nturn[m] += len(found)
        counts[str(s)] = dict(roots_with_mode=roots.tolist(), turns=nturn.tolist())
    result = dict(fit=counts, qualifies=all(min(v["roots_with_mode"]) >= 64 for v in counts.values()))
    store.freeze(dest, result)
    return result


class OptionResidual(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original.requires_grad_(False).eval()
        self.context = torch.nn.Sequential(torch.nn.Linear(L.F["board"][0] + 8, 64), torch.nn.SiLU(),
                                           torch.nn.Linear(64, 48), torch.nn.SiLU())
        self.family = torch.nn.Linear(48, 16)
        self.source = torch.nn.Linear(48, 6 * 16)
        for layer in (self.family, self.source):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, f, ids, mask, hero, mode, previous):
        with torch.no_grad():
            orig = self.original(f, ids, mask, hero)
        enc = self.original.actor
        command = torch.nn.functional.one_hot(mode, 4).to(f.dtype)
        ctx = self.context(torch.cat((torch.asinh(f[:, :L.F["board"][0]]), command, torch.log1p(previous.float())), 1))
        family = self.family(ctx)
        query = self.source(ctx).reshape(len(f), 6, 16)
        off = L.C["board"][0]
        def score(zone, k):
            a, b = L.C[zone]
            raw = f[:, slice(*L.F[zone])].reshape(len(f), b-a, -1)
            body = 1 if zone == "board" else 10
            public = torch.stack((raw[:, :, 0], raw[:, :, body], raw[:, :, body+1],
                                  torch.arange(1, b-a+1, device=f.device).expand(len(f), -1)/(b-a)), -1)
            card = enc.card(ids[:, a-off:b-off].long())
            return (torch.cat((card, torch.asinh(public)), -1) * query[:, k:k+1]).sum(-1)
        def add(group, zone, k):
            return family[:, group:group+1] + score(zone, k)
        play = add(12, "hand", 4).repeat_interleave(L.N_POS, 1)
        mag = (add(13, "hand", 4)[:, :, None] + score("board", 5)[:, None, :]).flatten(1)
        delta = torch.cat((family[:, :8], add(8,"shop",0), add(9,"board",1), add(10,"board",2),
                           add(11,"choice",3), play, mag, family[:,14:15]), 1)
        delta = 24 * torch.tanh(delta / 24)
        end = L.A_MOVE + 1
        nonmove = (orig[:, :end] + delta).masked_fill(~mask[:, :end], -1e9)
        # Preserve the old difference between each position score and the best legal economic action.
        shift = nonmove.max(1, keepdim=True).values - orig[:, :end].max(1, keepdim=True).values
        out = torch.cat((nonmove, orig[:, end:] + shift), 1).masked_fill(~mask, -1e9)
        penalty = (delta.square() * mask[:, :end]).sum(1) / mask[:, :end].sum(1).clamp_min(1)
        return out, penalty


def network(cat, seed):
    torch.manual_seed(seed + 873139)
    original = order.restore(cat, seed, "whole", 64)[0]
    offline.restore(seed, "bc", offline.ACTOR, original, None, "cpu")
    return OptionResidual(original)


def receipt(seed, epoch):
    return OUT / str(seed) / f"epoch-{epoch:02}.json"


def subset(rng, start, end, mode, turns, events):
    ids, mass, commands = [], [], []
    for m in range(4):
        valid = np.flatnonzero((mode == m) & (turns[start] >= 2) & (turns[start] <= 14))
        for ix in rng.choice(valid, min(192, len(valid)), replace=False):
            lo, hi = int(start[ix]), int(end[ix])
            pick = rng.choice(hi-lo, min(8, hi-lo), replace=False)
            first = [np.flatnonzero(events[lo:hi, k])[:1] for k in range(3)]
            chosen = lo + np.unique(np.concatenate((pick, *first)))
            ids.extend(chosen); commands.extend([m] * len(chosen)); mass.extend([1/len(chosen)] * len(chosen))
    indices = rng.permutation(len(ids))
    return np.asarray(ids)[indices], np.asarray(commands)[indices], np.asarray(mass, np.float32)[indices]


def restore(seed, epoch, model, opt=None):
    ref = mix.read(receipt(seed, epoch))["checkpoint"]
    path = Path(ref["path"])
    offline.checked(path, ref["sha256"])
    saved = torch.load(path, map_location=next(model.parameters()).device, weights_only=True)
    if (saved["seed"], saved["epoch"], saved["design"]) != (seed, epoch, r.train.sha(OUT/"protocol.json")):
        raise ValueError("Incorrect option update")
    for name in ("context", "family", "source"):
        getattr(model, name).load_state_dict(saved[name])
    if opt is not None:
        opt.load_state_dict(saved["optimizer"])


def train():
    data = coverage()
    if data is None or not data["qualifies"]:
        return
    _, cat, _, _ = order.study.inputs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.32)
    for seed in dataset.SEEDS:
        model = network(cat, seed).to(device)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.002, weight_decay=.0001)
        first = next((e for e in range(1, EPOCHS+1) if not receipt(seed,e).exists()), EPOCHS+1)
        if first > 1:
            restore(seed, first-1, model, opt)
        for ep in range(first, EPOCHS+1):
            rng = np.random.default_rng([seed, ep, 852119])
            total = np.zeros(3)
            counts = np.zeros(4, int)
            for i in rng.permutation(offline.FIT):
                if base.paused():
                    return
                with offline.shard(seed,int(i),"actor") as d:
                    f, _, turns, events, lo, hi, history, modes = read_rounds(d)
                    ix, cmd, weight = subset(rng, lo, hi, modes, turns, events)
                    args = (f[ix], d["ids"][ix], np.unpackbits(d["mask"][ix],axis=1,count=245).astype(bool),
                            d["hero"][ix], cmd, history[ix])
                    tensors = [torch.as_tensor(z, device=device) for z in args]
                    actions = torch.as_tensor(d["action"][ix].astype(np.int64), device=device)
                    weights = torch.as_tensor(weight, device=device)
                counts += np.bincount(cmd, minlength=4)
                for j in torch.arange(len(ix),device=device).split(256):
                    z, penalty = model(*(a[j] for a in tensors))
                    nll = torch.nn.functional.cross_entropy(z, actions[j], reduction="none")
                    w = weights[j]
                    loss = ((nll + .0005*penalty)*w).sum()/w.sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
                    if not torch.isfinite(grad):
                        raise ValueError("Nonfinite round policy update")
                    opt.step()
                    total += [float((w*nll.detach()).sum()), float(w.sum()), float(grad)*len(j)]
            path = RUN/str(seed)/f"epoch-{ep:02}.pt"
            state = {name:getattr(model,name).state_dict() for name in ("context","source","family")}
            state.update(seed=seed, epoch=ep, optimizer=opt.state_dict(), design=r.train.sha(OUT/"protocol.json"))
            store.durable(path, lambda fd: torch.save(state, fd))
            store.freeze(receipt(seed,ep),dict(seed=seed,epoch=ep,draws=counts.tolist(),turn_weight=float(total[1]),
                nll=float(total[0]/total[1]),gradient=float(total[2]/counts.sum()),
                checkpoint=dict(path=str(path),sha256=r.train.sha(path))))
            print(seed, ep, counts.tolist(), total[0]/total[1], flush=True)
    store.freeze(OUT/"locked.json",{str(s):mix.read(receipt(s,EPOCHS))["checkpoint"] for s in dataset.SEEDS})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register","coverage","train"))
    mode = cli.parse_args().mode
    torch.set_num_threads(1)
    fixture()
    protocol()
    if mode != "register":
        with mix.research.run_lock(OUT):
            coverage() if mode == "coverage" else train()
