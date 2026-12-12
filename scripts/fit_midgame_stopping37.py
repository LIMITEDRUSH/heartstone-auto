"""Learn a first-investment stopping rule with actual terminal outcomes of waiting for later opportunities."""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from fit_menu_payment_timing37 import digest, freeze, read

ROOT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/policy-research/midgame-stopping-v1"
TURNS = tuple(range(4, 9))
SEEDS = (19001, 29003)


def summary(row):
    return dict(rank=row["placement"], paid=any(u["price"] > 0 for u in row["upgrades"]),
                peak=max((e["tier"] for e in row["end_turn"]), default=1),
                fielded=any(u["board"] and u["board"][1] <= u["paid"]["turn"] + 1 and
                            u["printed"] > u["paid"]["tier"] for u in row["acquisitions"]))


def load(seed, ids, lock):
    roots = []
    for i in ids:
        index = ROOT / str(seed) / f"block-{i:03}.json"
        if digest(index) != lock[f"{seed}/{i}"]:
            raise ValueError("Unrecognized block receipt")
        ref = read(index)
        blob = Path(ref["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ref["sha256"]:
            raise ValueError("Unrecognized terminal archive")
        arms = json.loads(gzip.decompress(blob))["arms"]
        for lane, g in enumerate(arms["natural"]):
            x = {int(t): data["features"] for t, data in g["pivots"].items()}
            outcomes = {0: summary(g)}
            for t in x:
                row = arms[str(t)][lane]
                if row["native_seed"] != g["native_seed"] or row["changed"]["turn"] != t:
                    raise ValueError("Wrong counterfactual terminal")
                outcomes[t] = summary(row)
            roots.append(dict(native=g["native_seed"], block=i, x=x, outcomes=outcomes))
    if len({r["native"] for r in roots}) != len(roots) or len(roots) != len(ids)*32:
        raise ValueError("Duplicate or missing native roots")
    return roots


def choose(root, weights, turns):
    for t in turns:
        if t in root["x"] and t in weights:
            theta = weights[t]
            if np.dot(root["x"][t][:len(theta)], theta) > .10:
                return t
    return 0


def fit(roots, fit_ids, dim):
    fold = {i: j % 5 for j, i in enumerate(fit_ids)}
    committee = []
    supports = []
    for j in range(5):
        theta = {}
        by_turn = {}
        for t in reversed(TURNS):
            applicable = [r for r in roots if t in r["x"] and fold[r["block"]] == (j+t-4) % 5]
            by_turn[str(t)] = len(applicable)
            x = np.asarray([r["x"][t][:dim] for r in applicable], dtype=float).reshape(-1, dim)
            y = np.array([r["outcomes"][choose(r, theta, range(t+1, 9))]["rank"] - r["outcomes"][t]["rank"]
                          for r in applicable])
            theta[t] = np.linalg.solve(x.T @ x + 16*np.eye(dim), x.T @ y).tolist()
        committee.append(theta)
        supports.append(by_turn)
    return dict(mean={str(t):np.mean([member[t] for member in committee], axis=0).tolist() for t in TURNS},
                members=[{str(t):v for t,v in member.items()} for member in committee], supports=supports)


def fitted(roots, fit_ids):
    totals = [sum(r["outcomes"][t if t in r["x"] else 0]["rank"] for r in roots) for t in (0,*TURNS)]
    return dict(context=fit(roots, fit_ids, 14), timing=fit(roots, fit_ids, 1),
                fixed=(0,*TURNS)[int(np.argmin(totals))], ranks_for_fixed=totals)


def interval(x):
    rng = np.random.default_rng(122771)
    estimates = np.concatenate([x[rng.integers(len(x), size=(250, len(x)))].mean(1) for _ in range(80)])
    return dict(mean=float(x.mean()), ci=np.quantile(estimates, [.05/6, 1-.05/6]).tolist())


def evaluate(roots, models):
    decisions = {k: [choose(r, {int(t):v for t,v in models[k]["mean"].items()}, TURNS) for r in roots]
                 for k in ("context", "timing")}
    decisions["fixed"] = [models["fixed"] if models["fixed"] in r["x"] else 0 for r in roots]
    decisions["natural"] = [0]*len(roots)
    absolute, ranks = {}, {}
    for name, choices in decisions.items():
        outcomes = [r["outcomes"][t] for r,t in zip(roots, choices, strict=True)]
        z = ranks[name] = np.array([g["rank"] for g in outcomes])
        absolute[name] = dict(rank=float(z.mean()), first=int((z==1).sum()), top4=int((z<=4).sum()),
                              eighth=int((z==8).sum()), paid=sum(v["paid"] for v in outcomes),
                              higher_fielded=sum(v["fielded"] for v in outcomes),
                              peak_tiers=dict(Counter(str(v["peak"]) for v in outcomes)),
                              chosen_turn=dict(Counter(map(str,choices))))
    base, new = absolute["natural"], absolute["context"]
    diffs = {k:ranks[k]-ranks["context"] for k in ("natural","timing","fixed")}
    checks = dict(positive=all(x.mean()>0 for x in diffs.values()), at_least_32=sum(t!=0 for t in decisions["context"])>=32,
                  first=new["first"]>=base["first"], top4=new["top4"]>=base["top4"]-.02*len(roots),
                  eighth=new["eighth"]<=base["eighth"]+.02*len(roots))
    logs = [dict(native=r["native"], block=r["block"], eligible=sorted(r["x"]),
                 choices={k:v[j] for k,v in decisions.items()}, ranks={str(t):v["rank"] for t,v in r["outcomes"].items()})
            for j,r in enumerate(roots)]
    return dict(absolute=absolute, checks=checks, differences={k:interval(v) for k,v in diffs.items()}, roots=logs), diffs


def fixture():
    cases = []
    for block in range(1,26):
        for i in range(32):
            bank = i % 2
            x = {4:[1.,0.]+[0.]*12, 8:[1.,float(bank)]+[0.]*12}
            outcomes = {0:dict(rank=5), 4:dict(rank=4), 8:dict(rank=1 if bank else 7)}
            cases.append(dict(x=x,outcomes=outcomes,block=block))
    model = fit(cases, range(1,26), 14)["mean"]
    weights = {int(t):v for t,v in model.items()}
    if choose(cases[0], weights, TURNS) or choose(cases[1], weights, TURNS)!=8:
        raise ValueError("Later supported opportunity did not change the value of waiting")
    if choose(dict(x={}), weights, TURNS):
        raise ValueError("Changed an absent opportunity")


def main(mode):
    fixture()
    if mode == "fixture":
        return
    lock = read(ROOT/"data-lock.json")
    train = [i for i in range(1,129) if i%4]
    held = [i for i in range(1,129) if not i%4]
    models = {str(s):fitted(load(s,train,lock),train) for s in SEEDS}
    freeze(ROOT/"models.json",dict(code=digest(Path(__file__)), inputs=digest(ROOT/"inputs.json"),
                                   dataset=digest(ROOT/"data-lock.json"), seeds=models, fit=train, held=held))
    per_seed, diffs = {}, []
    for s in SEEDS:
        result, delta = evaluate(load(s, held, lock), models[str(s)])
        per_seed[str(s)] = result
        diffs.append(delta)
    if [r["native"] for r in per_seed["19001"]["roots"]] != [r["native"] for r in per_seed["29003"]["roots"]]:
        raise ValueError("Held roots vary between seed comparisons")
    equal = {k:interval(np.mean([d[k] for d in diffs], axis=0)) for k in diffs[0]}
    ok = all(all(v["checks"].values()) for v in per_seed.values()) and all(v["mean"]>=.08 and v["ci"][0]>0 for v in equal.values())
    freeze(ROOT/"results.json",dict(weights=digest(ROOT/"models.json"), seeds=per_seed, equal=equal,
                                     qualifies=bool(ok), protected_sources=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("fixture","fit"))
    main(cli.parse_args().mode)
