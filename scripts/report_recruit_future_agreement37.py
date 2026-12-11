"""Check on recorded independent futures whether a root's apparent best action repeats."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"results/curriculum-37.2/policy-research"
FAMILIES = {"investment-gate": ((1,8),(9,24),(25,48)),
            "shop-target": ((1,12),(13,32),(33,64)),
            "turn-options": ((1,12),(13,36),(37,60))}


def ranks(row, kind):
    future = row["futures"] if kind=="turn-options" else row["future_hashes"]
    if len(set(future))!=3:
        raise ValueError("Expected three separately keyed futures")
    if kind=="investment-gate":
        arms=[row["hold_rank"],row["up_rank"]]
    elif kind=="shop-target":
        arms=[row["chosen_ranks"],row["other_ranks"]]
    else:
        arms=[v for v in row["rank"] if v is not None]
    a=np.array(arms, dtype=float)
    if a.shape[1]!=3 or not np.all((a>=1)&(a<=8)):
        raise ValueError("Incomplete terminal row")
    return a


def analyze(blocks):
    n_starts=sum(map(len,blocks))
    if n_starts==0:
        return None
    scores=[]
    for block,rows in enumerate(blocks):
        others=[a for i,group in enumerate(blocks) if i!=block for a in group]
        if not others:
            return None
        # A fixed option unavailable at a root falls back to the original action (arm zero).
        m=max(len(a) for a in others)
        best=int(np.argmin([np.mean([a[k if k<len(a) else 0].mean() for a in others]) for k in range(m)]))
        total=np.zeros(5)
        for a in rows:
            training=(a.sum(1,keepdims=True)-a)/2
            picks=training.argmin(0)
            future=np.arange(3)
            test=a[picks,future]
            total += [1, np.mean(picks!=0), np.mean(training[0]-training[picks,future]),
                      np.mean(a[0]-test), np.mean(a[best if best<len(a) else 0]-test)]
        scores.append(total)
    scores=np.stack(scores)
    point=scores.sum(0)[1:]/n_starts
    rng=np.random.default_rng(12619920)
    sums=scores[rng.integers(0,len(scores),(10000,len(scores)))].sum(1)
    ok=sums[:,0]>0
    ci=np.quantile(sums[ok,1:]/sums[ok,:1],[.025,.975],axis=0).T
    return dict(roots=n_starts,blocks=len(blocks),estimates=point.tolist(),fixed_block_intervals=ci.tolist())


def report(kind,start,end):
    if (start,end) not in FAMILIES[kind]:
        raise ValueError("Use an entire stage with a single continuation")
    dest=ROOT/(kind+"-v1")
    output={}
    for seed in (19001,29003):
        files=[dest/str(seed)/f"block-{i:03d}.json.gz" for i in range(start,end+1)]
        blocks=[json.loads(gzip.decompress(p.read_bytes()))["rows"] for p in files]
        hashes=[r.get("source_hash",r.get("hash",r.get("root_hash"))) for rows in blocks for r in rows]
        if None in hashes or len(set(hashes))!=len(hashes):
            raise ValueError("Independent root identity missing or repeated")
        strata={"all":lambda r:True}
        if kind=="investment-gate":
            strata.update(paid=lambda r:r["paid"],free=lambda r:not r["paid"])
        if kind=="turn-options":
            strata.update(paid_available=lambda r:r["can_upgrade"] and r["fee"]>0,
                          investment_unavailable=lambda r:not r["can_upgrade"])
        output[str(seed)]={name:analyze([[ranks(r,kind) for r in rows if pred(r)] for rows in blocks])
                           for name,pred in strata.items()}
    data=dict(kind=kind,blocks=[start,end],columns=["fraction_switch","gain_on_two_selection_futures",
            "gain_on_third_future_vs_original","gain_on_third_future_vs_leave_block_out_constant"],
            method="rotate all three holdouts inside root, select minimum mean rank on the other two, ties in original index order; average each root once; bootstrap full acquisition blocks holding out-of-block constant choices fixed",
            scope="exploratory training diagnostic using recorded simulations of a full native root; no additional games, no deployable action, no upgrade preference label, no independent model confirmation",seeds=output)
    path=dest/f"future-agreement-{start:03d}-{end:03d}.json"
    encoded=json.dumps(data,ensure_ascii=False,indent=2)+"\n"
    if path.exists() and path.read_text(encoding="utf-8")!=encoded:
        raise ValueError("Diagnostic result differs from recorded version")
    if not path.exists():
        path.write_bytes(encoded.encode("utf-8"))
    print(kind,start,end,[(s,round(r["all"]["estimates"][2],3),r["all"]["roots"]) for s,r in output.items()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=FAMILIES)
    p.add_argument("start",type=int)
    p.add_argument("end",type=int)
    a=p.parse_args()
    report(a.kind,a.start,a.end)
