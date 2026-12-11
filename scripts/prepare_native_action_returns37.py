"""Cross-fit native terminal values at actual turn boundaries for learning randomized action effects."""
import argparse
from pathlib import Path

import learn_recruit_round_growth37 as g

d, r, mix, np, c, store, L = g.d, g.r, g.mix, g.np, g.c, g.store, g.L
OUT = mix.research.OUT/"native-action-returns-v1"
RUN = mix.research.RUN.parent/OUT.name


def block(s, i, enc):
    p = d.OUT/str(s)/f"block-{i:03d}.json"
    meta = mix.read(p)
    r.train.old.expect_sha(Path(meta["arrays"]), meta["sha256"])
    tape = p.with_suffix(".json.gz")
    r.train.old.expect_sha(tape, meta["tapes_sha256"])
    games = c.read_gz(tape)["games"]
    with np.load(meta["arrays"]) as a:
        f, ids, tag, act, side, w, ref = [a[k] for k in ("f", "ids", "tag", "act", "side", "weight", "reference")]
    b = f[:, slice(*L.F["board"])].reshape(len(f), L.N_BOARD, L.MINION_F)
    ff = f[:, [0, 3, 5, 6, 7, 10]]
    h = f[:, slice(*L.F["hand"])].reshape(len(f), L.N_HAND, L.ITEM_F)
    sh = f[:, slice(*L.F["shop"])].reshape(len(f), L.N_SHOP, L.ITEM_F)
    x = g.design(enc, ff, ids[:, :L.N_BOARD], 10*b[:, :, 1:3])
    x = np.column_stack((x, f[:, 11], f[:, slice(*L.F["pending"])], h[:, :, 0].sum(1)/10,
                         sh[:, :, 0].sum(1)/8, ff[:, 0]*ff[:, 1], ff[:, 0]*ff[:, 2])).astype(np.float32)
    lanes = tag[:, 0]
    ranks = np.asarray([[q["placement"] for q in group] for group in games])
    u = ((4.5-ranks+2.1*(ranks == 1))/4.)[side, lanes]
    nxt = np.full(len(tag), -1, int)
    boundaries = np.zeros(len(tag), bool)
    for arm in (0, 1):
        for lane in range(d.N):
            indices = np.flatnonzero((side == arm) & (lanes == lane))
            if not len(indices):
                continue
            steps = tag[indices, 2]
            acts = np.asarray(games[arm][lane]["actions"])[steps]
            if not np.array_equal(acts, act[indices]) or (np.diff(steps) <= 0).any():
                raise ValueError("Corrupt randomized action tape")
            turn = tag[indices, 1]
            ends = (act[indices[:-1]] == L.A_END) & (f[indices[:-1], L.F["pending"][0]] > 0)
            pairs = (np.diff(steps) == 1) & (np.diff(turn) == 1) & ends
            for j, k in zip(indices[:-1][pairs], indices[1:][pairs], strict=True):
                earlier = indices[turn == tag[j, 1]]
                if np.any(nxt[earlier] >= 0) or np.any(earlier >= k):
                    raise ValueError("Ambiguous completed-turn boundary")
                nxt[earlier] = k
                boundaries[k] = True
    pr = np.exp(ref-ref.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    supported = (pr >= .04).sum(1) >= 2
    return dict(x=x, y=u, next=nxt, boundary=boundaries, root=lanes, side=side, support=supported,
                paid=(act == L.A_UPGRADE) & (f[:, 11] > 0), weight=w, block=i,
                sha=meta["sha256"], fold=(i//4+i%4) % 4 if i%4 != 3 else -1)


def fit(parts, boundary):
    size = parts[0]["x"].shape[1]
    cov = np.diag(np.r_[.01, np.full(size-1, 12.)])
    rhs = np.zeros(size)
    for p in parts:
        use = p["boundary"] if boundary else np.ones(len(p["y"]), bool)
        x = p["x"][use].astype(float)
        w = np.ones(len(x)) if boundary else p["weight"][use].astype(float)
        lanes = p["root"][use]
        # One unit per opening normalized to about eight observed rounds.
        w = 8*w/np.bincount(lanes, weights=w, minlength=d.N)[lanes]
        weighted = x.T*w
        cov += weighted @ x
        rhs += weighted @ p["y"][use]
    return np.linalg.solve(cov, rhs)


def transform(p, current, future):
    direct = p["y"]
    pre = np.clip(p["x"] @ current, -.875, 1.40)
    exact = p["next"] >= 0
    post = direct.copy()
    post[exact] = np.clip(p["x"][p["next"][exact]] @ future, -.875, 1.40)
    targets = np.column_stack((direct-pre, .35*direct+.65*post-pre)).astype(np.float32)
    return targets, pre, post


def write_targets(s, p, pars):
    targets, pre, post = transform(p, *pars)
    path = RUN/str(s)/f"target-{p['block']:03d}.npz"
    store.durable(path, lambda fd:np.savez_compressed(fd, targets=targets, exact=p["next"] >= 0))
    counts = []
    for i in range(d.N):
        use = (p["root"] == i) & p["support"] & (p["next"] >= 0)
        if use.any():
            y = p["y"][use]
            counts.append([float(np.mean((y-v[use])**2)) for v in (pre, post)])
    return dict(path=str(path), sha=r.train.sha(path), raw_sha=p["sha"], fold=p["fold"], n=len(targets),
                supported=int(p["support"].sum()), linked=int((p["next"] >= 0).sum()),
                linked_supported_paid=int((p["support"] & (p["next"] >= 0) & p["paid"]).sum()), root_errors=counts)


def stats(parts):
    values = np.concatenate([np.asarray(p["root_errors"]) for p in parts])
    mean = values.mean(0)
    rng = np.random.default_rng(594903)
    sampled = values[rng.integers(len(values), size=(4800, len(values)))].mean(1)
    return dict(roots=len(values), mse=mean.tolist(), relative_reduction=float(1-mean[1]/mean[0]),
                ci95=np.quantile(1-sampled[:, 1]/sampled[:, 0], [.025, .975]).tolist(),
                counts={k:sum(p[k] for p in parts) for k in ("n", "supported", "linked", "linked_supported_paid")})


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, _, cat, _, ref = r.train.field.inputs()
        store.freeze(OUT/"credit-protocol.json", dict(code=r.train.sha(Path(__file__)), input_program=r.train.sha(Path(g.__file__)),
            data=r.train.sha(d.OUT/"data-protocol.json"), engine=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"],
            evidence="Across four fitting blocks per seed, 31109/30680 own decisions had two actual legal choices each at >=4% behavior probability; 15703/15577 sampled a non-modal action, including 824/631 supported positive-fee upgrades. Earlier native outcome-conditioned BC tried to reproduce chosen actions and the return-effect model grouped eight broad action families at four rounds. Neither fitted entity-level randomized treatment effects at all supported visits.",
            target="Original normalized terminal utility (4.5-rank+2.1*first)/4. Both fully sampled native siblings. Fit ridge state baselines to the true terminal utility on all reported public decisions, and a second value model on first next-round decisions, proven by consecutive accepted action indices across an ordinary END. For an action at round t whose exact observed next boundary exists, use Y=.35*actual_terminal+.65*next_boundary_value. All unlinked actions, terminations and truncated archival tails keep the true terminal. Compare to Y=actual_terminal. Subtract the same out-of-original-root pre-state estimate from both. No predicted upgrade or strength bonus.",
            crossfit="Four prespecified folds of the 36 fitting blocks by (block//4+block%4)%4; both siblings and all steps remain together. Both rank regressions trained on the other three folds only. The 12 offline development blocks receive predictions from the full fit set. Current own roster/keywords/public global context only; true outcome and future observations used to construct training targets only. Ridge 12, intercept .01; source-root equal within block, each opening has weight eight. Fit both models separately per seed.",
            gate="Verify on training out-of-fold and separately on archival held blocks. For both seeds in each: at least 128 independent openings with exact linked at-least-two-supported decisions, at least 128 linked actually paid actions, relative terminal prediction MSE reduction using the next boundary versus prior decision at least 3% and positive root-bootstrap 95% lower bound. Only then train the multi-action return learner against full terminal MC. This tests availability and precision of future training signal, not policy skill."))
        if register:
            return
        enc = g.plays.Encoder(cat)
        for s in d.SEEDS:
            modelpath = OUT/str(s)/"baseline.json"
            if not modelpath.exists():
                data = []
                for i in range(d.BLOCKS):
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    if i % 4 != 3:
                        data.append(block(s, i, enc))
                models = {}
                for fold in (-1, 0, 1, 2, 3):
                    train = [p for p in data if p["fold"] != fold]
                    models[str(fold)] = [fit(train, boundary).tolist() for boundary in (False, True)]
                store.freeze(modelpath, models)
                del data
        store.freeze(OUT/"baseline-locks.json", {s:r.train.sha(OUT/str(s)/"baseline.json") for s in d.SEEDS})
        metrics = {}
        for s in d.SEEDS:
            pars = mix.read(OUT/str(s)/"baseline.json")
            parts = []
            for i in range(d.BLOCKS):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                dest = OUT/str(s)/f"target-{i:03d}.json"
                if not dest.exists():
                    p = block(s, i, enc)
                    store.freeze(dest, write_targets(s, p, pars[str(p["fold"])]))
                parts.append(mix.read(dest))
            metrics[s] = {label:stats([p for p in parts if (p["fold"] < 0) == held])
                          for label, held in (("fit_out_of_fold", False), ("development", True))}
        ok = all(q["roots"] >= 128 and q["counts"]["linked_supported_paid"] >= 128 and q["relative_reduction"] >= .03
                 and q["ci95"][0] > 0 for m in metrics.values() for q in m.values())
        store.freeze(OUT/"qualification.json", dict(seeds=metrics, eligible=ok))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    main(parser.parse_args().register)
