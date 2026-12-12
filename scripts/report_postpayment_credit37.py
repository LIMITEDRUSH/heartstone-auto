"""Summarize the prespecified normal-opening grouped policy-gradient measurements."""
from collections import Counter
from pathlib import Path

import numpy as np
from describe_reverse_warbands37 import ROOT, archive, digest, frozen, read

OUT=ROOT/"postpayment-sibling-credit-v1"
BOUNDARIES=[0,1,2,3,4,5,6,7,8,16,23,30,46,126,196,197]


def trace_comparison(ordinary, corrected, weights):
    n = len(ordinary)
    g = ordinary.mean(axis=1)
    h = corrected.mean(axis=1)
    square = lambda x: np.square(x).sum(axis=-1)
    moments = np.column_stack((square(g),square(h),square(ordinary).mean(axis=1)))
    def ratio(w):
        means = w@moments
        baseline = n/(n-1)*(means[:,0]-square(w@g))
        sibling = n/(n-1)*(means[:,1]-square(w@h))
        single = means[:,2]-square(w@g)+baseline/n
        if not (baseline>0).all() or not (single>0).all():
            raise ValueError("Unidentified gradient variance")
        return np.column_stack((sibling/baseline,4*sibling/single))
    estimate = ratio(np.full((1,n),1/n))[0]
    boot = np.concatenate([ratio(w) for w in np.array_split(weights,50)])
    return {name:dict(ratio=float(estimate[j]),ci=np.quantile(boot[:,j],[.025,.975]).tolist())
            for j,name in enumerate(("same_four","four_vs_single_cost"))}


def summarize(seed):
    by_root = []
    gradients, adjusted = [], []
    costs = Counter()
    counts = Counter()
    roots = []
    for i in range(1,17):
        path = OUT/str(seed)/f"block-{i:03}.json"
        idx = read(path)
        if idx["design"]!=digest(OUT/"protocol.json") or idx["i"]!=i or idx["seed"]!=seed:
            raise ValueError("Frozen collection identity mismatch")
        data=archive(Path(idx["path"]),idx["sha256"])
        for j,entry in enumerate(idx["cost"]):
            for k,v in entry.items(): costs[("reference_" if j==0 else "sampled_")+k]+=v
        for ref,*copies in zip(data["reference"],*data["copies"],strict=True):
            if len(copies)!=4 or any(c["native_seed"]!=ref["native_seed"] or c["first_fee"]!=ref["first_fee"] for c in copies):
                raise ValueError("Unmatched fee or random-future group")
            roots.append(ref["native_seed"])
            u=np.array([(4.5-c["placement"]+2.1*(c["placement"]==1))/4 for c in copies])
            scores=np.array([c["score"] for c in copies])
            weighted=np.array([c["v_score"] for c in copies])
            v0=[c["v0"] for c in copies]
            if any(v is None for v in v0):
                if any(v is not None for v in v0) or scores.any() or weighted.any():
                    raise ValueError("Inconsistent pre-action suffix starting point")
                residual=np.zeros(4)
            else:
                if np.ptp(v0)>.0001: raise ValueError("Different critic at first shared suffix decision")
                residual=u-np.array(v0)
            g=u[:,None]*scores-weighted
            adjusted.append(g-scores*((residual.sum()-residual)/3)[:,None])
            gradients.append(g)
            ranks=[c["placement"] for c in copies]
            counts["all"]+=1
            counts["paid"]+=ref["first_fee"] is not None
            counts["paid_and_rank_discordant"]+=bool(ref["first_fee"] and len(set(ranks))>1)
            counts["paid_and_any_first"]+=bool(ref["first_fee"] and min(ranks)==1)
            counts["total_suffix_decisions"]+=sum(c["accepted_suffix_decisions"] for c in copies)
            by_root.append(dict(root=ref["native_seed"],fee=ref["first_fee"],reference_rank=ref["placement"],
                                ranks=ranks, suffix_counts=[c["accepted_suffix_decisions"] for c in copies]))
    if len(set(roots))!=512 or len(roots)!=512: raise ValueError("Missing or duplicate normal roots")
    g,h=np.stack(gradients),np.stack(adjusted)
    n=len(roots)
    weights=np.random.default_rng(134971).multinomial(n,np.full(n,1/n),size=5000)/n
    projections=dict(individual=trace_comparison(g,h,weights),
                     family=trace_comparison(np.add.reduceat(g,BOUNDARIES,axis=-1),np.add.reduceat(h,BOUNDARIES,axis=-1),weights))
    gate=dict(paid=counts["paid"]>=48,discordance=counts["paid_and_rank_discordant"]>=24,
              winners=counts["paid_and_any_first"]>=4)
    for k,p in projections.items():
        gate[k+"_same_cost"] = p["same_four"]["ratio"]<=.9 and p["same_four"]["ci"][1]<1
        gate[k+"_origins"] = p["four_vs_single_cost"]["ratio"]<1
    return dict(counts=counts,costs=costs,projections=projections,gate=gate,rows=by_root),roots


def report():
    results={}
    first=None
    for s in (19001,29003):
        result,roots=summarize(s)
        if first is not None and roots!=first: raise ValueError("Different normal openings across model seeds")
        first=roots
        results[s]=result
    ok=all(all(a["gate"].values()) for a in results.values())
    frozen(OUT/"results.json",dict(design=digest(OUT/"protocol.json"),by_seed=results,qualifies=ok,
        scope="185-source training population, opening-level resampling; both projections are parts of the policy gradient. "
              "No parameter update and no evaluation-set or sealed source use. The four-vs-single cost comparison "
              "uses four actual full executions per opening and directly estimates the marginal one-draw variance."))


if __name__=="__main__":
    report()
