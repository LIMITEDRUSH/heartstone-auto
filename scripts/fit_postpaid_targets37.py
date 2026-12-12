"""Fit one public operating decision from matched complete recruitment trajectories after the first fee."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fit_menu_payment_timing37 import ROOT, digest, freeze, read
from fit_midgame_stopping37 import summary

OUT = ROOT / "postpaid-target-policy-v1"
NATURAL = "natural"
DONORS = ("19001", "29003")
FIXED = (NATURAL, *DONORS)
SEEDS = (19001, 29003)


def choose(x, model):
    if x is None:
        return NATURAL
    scores = [float(np.dot(x, model["weights"][role])) for role in DONORS]
    best = int(np.argmax(scores))
    return DONORS[best] if scores[best] > .10 else NATURAL


def fit(roots):
    paid = [r for r in roots if r["x"] is not None]
    x = np.asarray([r["x"] for r in paid], dtype=float).reshape(-1,14)
    common = x.T @ x + 24 * np.eye(x.shape[1])
    weights = {}
    for role in DONORS:
        y = np.array([r["arms"][NATURAL]["rank"] - r["arms"][role]["rank"] for r in paid])
        weights[role] = np.linalg.solve(common, x.T @ y).tolist()
    totals = [sum(r["arms"][role]["rank"] for r in roots) for role in FIXED]
    return dict(weights=weights, roots=len(roots), paid=len(paid), rank_sums=totals,
                constant=FIXED[int(np.argmin(totals))])


def load(seed, blocks, lock):
    roots = []
    for i in blocks:
        idx = OUT / str(seed) / f"block-{i:03}.json"
        if digest(idx) != lock[f"{seed}/{i}"]:
            raise ValueError(f"Receipt changed at {idx}")
        reference = read(idx)
        blob = Path(reference["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != reference["sha256"]:
            raise ValueError("Terminal archive changed")
        panel = json.loads(gzip.decompress(blob))["arms"]
        for rows in zip(*(panel[k] for k in FIXED), strict=True):
            natural = rows[0]
            event = natural["first_fee"]
            arms, source_map = {}, {}
            for role,row in zip(FIXED, rows, strict=True):
                if any(natural[k]!=row[k] for k in ("native_seed","first_fee")):
                    raise ValueError("Unmatched opening, opponents or payment state")
                for turn,seat,source in row["sources"]:
                    if source_map.setdefault((turn,seat),source)!=source:
                        raise ValueError("Unmatched opponent on an overlapping seat and turn")
                if row["route"] != (role if event else NATURAL):
                    raise ValueError("Unrealized route")
                arms[role] = compress(row)
            roots.append(dict(native=natural["native_seed"], x=event["x"] if event else None, arms=arms))
    if len({r["native"] for r in roots}) != len(blocks)*32 or len(roots) != len(blocks)*32:
        raise ValueError("Duplicate or missing normal openings")
    return roots


def compress(row):
    return dict(**summary(row), edits=dict(Counter(v["family"] for v in row["edits"])), route=row["route"])


def describe(rows):
    n = len(rows)
    ranks = np.array([r["rank"] for r in rows])
    edits, origins = Counter(), Counter()
    for row in rows:
        edits.update(row["edits"])
        origins.update(row["edits"].keys())
    return dict(n=n,mean=float(ranks.mean()),first=int((ranks==1).sum()),top4=int((ranks<=4).sum()),
                eighth=int((ranks==8).sum()), paid=sum(r["paid"] for r in rows),
                higher_fielded=sum(r["fielded"] for r in rows),
                peak=dict(Counter(str(r["peak"]) for r in rows)),changed=sum(bool(r["edits"]) for r in rows),
                edit_count=dict(edits),roots_by_edited_family=dict(origins),allocation=dict(Counter(r["route"] for r in rows)))


def interval(delta):
    rng = np.random.default_rng(127661)
    values = np.concatenate([delta[rng.integers(len(delta),size=(250,len(delta)))].mean(1) for _ in range(80)])
    return dict(mean=float(delta.mean()),ci=np.quantile(values,[.0125,.9875]).tolist())


def assess(panels):
    absolute, paired, gates, differences = {}, {}, {}, {k:[] for k in ("natural","constant")}
    shared = None
    for s,(ids,arms) in panels.items():
        if len(set(ids))!=len(ids) or (shared is not None and ids!=shared):
            raise ValueError("Root pairing across model seeds failed")
        shared=ids
        report=absolute[str(s)]={k:describe(v) for k,v in arms.items()}
        candidate=report["learned"]
        base=report["natural"]
        gates[str(s)]=checks=dict(changed=candidate["changed"]>=32,
            first=candidate["first"]>=max(1,base["first"]),top4=candidate["top4"]>=base["top4"]-.02*len(ids),
            eighth=candidate["eighth"]<=base["eighth"]+.02*len(ids))
        paired[str(s)]={}
        for role in differences:
            d=np.array([a["rank"]-b["rank"] for a,b in zip(arms[role],arms["learned"],strict=True)])
            differences[role].append(d)
            paired[str(s)][role]=interval(d)
            checks["better_than_"+role]=bool(d.mean()>0)
    equal={k:interval(np.mean(v,axis=0)) for k,v in differences.items()}
    qualifies=all(all(checks.values()) for checks in gates.values()) and all(
        v["mean"]>=.08 and v["ci"][0]>0 for v in equal.values())
    return dict(absolute=absolute,paired=paired,equal=equal,gates=gates,qualifies=qualifies)


def run():
    lock=read(OUT/"data-lock.json")
    inputs=read(OUT/"inputs.json")
    if digest(Path(__file__))!=inputs["fitter"]:
        raise ValueError("Registered fitter changed")
    fitting=[i for i in range(1,97) if i%4]
    held=[i for i in range(1,97) if not i%4]
    model_path=OUT/"models.json"
    if not model_path.exists():
        models={str(s):fit(load(s,fitting,lock)) for s in SEEDS}
        freeze(model_path,dict(data=digest(OUT/"data-lock.json"),inputs=digest(OUT/"inputs.json"),seeds=models))
    frozen=read(model_path)
    if frozen["data"]!=digest(OUT/"data-lock.json") or frozen["inputs"]!=digest(OUT/"inputs.json"):
        raise ValueError("Weight lineage changed")
    panels,choices={},{}
    for s in SEEDS:
        rows=load(s,held,lock)
        model=frozen["seeds"][str(s)]
        selected=[choose(r["x"],model) for r in rows]
        arms={k:[r["arms"][k] for r in rows] for k in FIXED}
        arms["constant"]=arms[model["constant"]]
        arms["learned"]=[r["arms"][k] for r,k in zip(rows,selected,strict=True)]
        ids=[r["native"] for r in rows]
        panels[s]=ids,arms
        choices[str(s)]=[dict(root=i,policy=k,rank=r["rank"],edits=r["edits"]) for i,k,r in zip(ids,selected,arms["learned"],strict=True)]
    freeze(OUT/"results.json",dict(**assess(panels),weights=digest(model_path),choices=choices,sealed_sources=0))


def fixture():
    rows=[]
    for i in range(200):
        side=i%2
        x=[1.,float(1-2*side)]+[0.]*12
        rows.append(dict(x=x,arms={k:dict(rank=v) for k,v in zip(FIXED,[4,1+6*side,7-6*side],strict=True)}))
    model=fit(rows)
    assert model["constant"]==NATURAL
    assert [choose(r["x"],model) for r in rows[:2]]==list(DONORS) and choose(None,model)==NATURAL
    tie=dict(weights={k:[.11]+[0.]*13 for k in DONORS})
    assert choose(rows[0]["x"],tie)==DONORS[0]
    tie["weights"]={k:[.1]+[0.]*13 for k in DONORS}
    assert choose(rows[0]["x"],tie)==NATURAL
    item=dict(rank=4,peak=3,paid=True,fielded=True,route=DONORS[0],edits={})
    actual=describe([item,dict(item,edits={"buy":2,"play":1})])
    assert actual["changed"]==1 and actual["roots_by_edited_family"]=={"buy":1,"play":1} and actual["edit_count"]["buy"]==2
    print("Context choice, constant tie, threshold, absent payment and real-edit accounting passed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","fixture"))
    if parser.parse_args().mode=="fit":
        run()
    else:
        fixture()
