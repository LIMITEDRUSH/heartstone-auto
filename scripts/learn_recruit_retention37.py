"""Learn which currently fielded card identities are still present two recruit rounds later."""
import argparse
from collections import Counter
from pathlib import Path

import trace_midgame_growth37 as accounting

d, r, mix, c, np, L, store = accounting.d, accounting.r, accounting.mix, accounting.c, accounting.np, accounting.L, accounting.store
OUT = mix.research.OUT/"spell-allocation-v1"


def features(rows, turns, tier, rich):
    # All normal live-board columns; caller can pass the matching target minion vector.
    a = np.log1p(np.maximum(0, 10*rows[:,1]))/4
    h = np.log1p(np.maximum(0, 10*rows[:,2]))/4
    base = np.column_stack((np.ones(len(rows)), turns/12, tier/6, a, h, a*h))
    if not rich:
        return base
    flags = rows[:,4:21]
    return np.column_stack((base, flags, flags*a[:,None], flags*h[:,None]))


def extract(seed, i):
    p = d.OUT/str(seed)/f"block-{i:03d}.json"
    receipt = mix.read(p)
    r.train.old.expect_sha(Path(receipt["arrays"]), receipt["sha256"])
    with np.load(receipt["arrays"]) as arr:
        act, tags = arr["act"], arr["tag"]
        keep = (act == L.A_END) & (tags[:,1] >= 5) & (tags[:,1] <= 14)
        tags = tags[keep]
        side, ids = arr["side"][keep], arr["ids"][keep,:L.N_BOARD]
        f = arr["f"][keep]
    b = f[:,slice(*L.F["board"])].reshape(len(f), L.N_BOARD, L.MINION_F)
    index = {(int(s), int(lane), int(t)):j for j,(s,(lane,t,_)) in enumerate(zip(side,tags))}
    if len(index) != len(f):
        raise ValueError("Multiple archived voluntary END decisions at the same round")
    records, roots, cards, targets, menus, turns, tier = [], [], [], [], [], [], []
    for (s, lane, t), j in index.items():
        k = index.get((s,lane,t+2))
        if k is None:
            continue
        occ = Counter(ids[j])
        slots = [a for a,key in enumerate(ids[j]) if key and occ[key] == 1]
        if len(slots) < 2:
            continue
        records.extend(b[j,slots])
        cards.extend(ids[j,slots])
        targets.extend(np.isin(ids[j,slots], ids[k]))
        roots.extend([i*d.N+lane]*len(slots))
        menus.extend([j]*len(slots))
        turns.extend([t]*len(slots))
        tier.extend([round(float(f[j,10])*6)]*len(slots))
    obs = np.asarray(records)
    return dict(x=features(obs,np.asarray(turns),np.asarray(tier),True), cards=np.asarray(cards), roots=np.asarray(roots),
        menus=np.asarray(menus), y=np.asarray(targets,float), body=obs[:,1]+obs[:,2])


def fit(parts):
    x = np.concatenate([v["x"] for v in parts])
    y = np.concatenate([v["y"] for v in parts])
    roots = np.concatenate([v["roots"] for v in parts])
    cards = np.concatenate([v["cards"] for v in parts])
    support = Counter(a for a,_ in set(zip(cards.tolist(),roots.tolist())))
    keep = sorted(i for i,v in support.items() if v >= 12)
    index = {i:j for j,i in enumerate(keep)}
    weights = 1/np.bincount(roots)[roots]
    weights /= weights.mean()
    ids = np.zeros((len(cards), len(keep)), np.float32)
    rows = np.flatnonzero(np.isin(cards, keep))
    ids[rows, [index[i] for i in cards[rows]]] = 1.
    co = {}
    for name, design in (("body", x[:,:6]),("rich", np.column_stack((x,ids)))):
        penalty = np.full(design.shape[1], 24.)
        penalty[0] = .01
        normal = design.T*weights
        w = np.linalg.solve(normal @ design+np.diag(penalty), normal @ y)
        if not np.isfinite(w).all():
            raise ValueError("Unstable retention fit")
        co[name] = w.tolist()
    return dict(coef=co, ids=keep, decisions=len(cards), roots=len(set(roots.tolist())))


class Predictor:
    def __init__(self, model, size):
        n = len(model["ids"])
        allcoef = np.asarray(model["coef"]["rich"])
        self.rich = allcoef[:len(allcoef)-n] if n else allcoef
        self.basic = np.asarray(model["coef"]["body"])
        self.offset = np.zeros(size)
        if n:
            self.offset[model["ids"]] = allcoef[-n:]

    def predict(self, x, cards):
        return np.clip(np.column_stack((x[:,:6] @ self.basic, x @ self.rich+self.offset[cards])),.01,.99)


def evaluate(parts, model):
    by = {}
    for part in parts:
        y, roots = part["y"], part["roots"]
        prediction = model.predict(part["x"],part["cards"])
        for root in np.unique(roots):
            at = np.flatnonzero(roots == root)
            err = np.mean((y[at,None]-prediction[at])**2, axis=0)
            selected = []
            for menu in np.unique(part["menus"][at]):
                z = at[part["menus"][at] == menu]
                selected.append([y[z[part["body"][z].argmax()]], *y[z[prediction[z].argmax(0)]]])
            by[int(root)] = np.r_[err,np.mean(selected, axis=0)]
    keys = sorted(by)
    arr = np.asarray([by[k] for k in keys])
    rng = np.random.default_rng(271917)
    boot = arr[rng.integers(len(arr),size=(5000,len(arr)))].mean(1)
    return dict(roots=len(arr), instances=sum(len(v["y"]) for v in parts), brier_body_rich=arr.mean(0)[:2].tolist(),
        relative_reduction=float(1-arr[:,1].mean()/arr[:,0].mean()), reduction95=np.quantile(1-boot[:,1]/boot[:,0],[.025,.975]).tolist(),
        selected_present_largest_body_basic_rich=arr.mean(0)[2:].tolist(),
        rich_vs_largest95=np.quantile(boot[:,4]-boot[:,2],[.025,.975]).tolist())


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if not mix.read(accounting.OUT/"results.json")["qualified"]:
            raise ValueError("Insufficient native spell-use evidence")
        _, _, cat, _, _ = r.train.field.inputs()
        store.freeze(OUT/"retention-protocol.json",dict(code=r.train.sha(Path(__file__)),
            signal=r.train.sha(accounting.OUT/"results.json"),source=r.train.sha(d.OUT/"data-protocol.json"),
            hypothesis="Choosing where to allocate a permanent stat gain should consider whether a recipient remains on the board. Fit a deployable retention predictor independently in both seeds on recorded economic games. At unique valid T5..12 END with a later observed T+2 END, label whether the same public card ID remains anywhere on that board. Only initial non-duplicate IDs, menus of >=2 distinct identifiable units. A changed, golden or replaced instance may change this proxy; this is identity occupancy conditional on reaching a later END, not permanent entity survival.",
            split="Every fourth block held at the original native root boundary (384 roots per seed scheduled), both siblings and all turns kept together. Root-equal fitting, ridge 24, intercept .01, clipped linear probabilities. Compare current turn/tier and body vs additional public capabilities, printed tier and ID terms with >=12 fitting-root support. Score Brier by root and whether the top-ranked identity returns vs largest-body heuristic. Requires positive lower bound on Brier reduction, nonnegative top-pick point gain vs largest body in both seeds. This can only qualify a proposal to target spells, never direct rank certification."))
        if register:
            return
        parts = {}
        for s in d.SEEDS:
            file = OUT/str(s)/"retention.json"
            if not file.exists():
                trained = fit([extract(s,i) for i in accounting.profile.FIT])
                store.freeze(file, trained)
            parts[s] = r.train.sha(file)
        store.freeze(OUT/"retention-locked.json", parts)
        tests = {}
        for s in d.SEEDS:
            model = Predictor(mix.read(OUT/str(s)/"retention.json"), max(cat.cards)+1)
            tests[s] = evaluate([extract(s,i) for i in range(d.BLOCKS) if i%4 == 3], model)
        passed = all(v["reduction95"][0] > 0 and v["selected_present_largest_body_basic_rich"][2] >=
                     v["selected_present_largest_body_basic_rich"][0] for v in tests.values())
        store.freeze(OUT/"retention-held.json", dict(seeds=tests, qualified=bool(passed)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
