"""Score the last frozen investment gate against the next stage's paired unseen training roots."""
import argparse
from pathlib import Path

import train_investment_gate37 as gate


def metrics(blocks, params):
    np=gate.np
    out={}
    for paid in (True,False):
        samples=[]
        for block in blocks:
            rows=[r for r in block["rows"] if r["paid"]==paid]
            if not rows:
                samples.append(np.zeros(5))
                continue
            chosen=params.decision(np.array([r["feature"] for r in rows]))
            diff=np.array([np.mean(np.asarray(r["hold_rank"])-r["up_rank"]) for r in rows])
            samples.append(np.array([len(rows),chosen.sum(),diff[chosen].sum(),(~chosen).sum(),diff[~chosen].sum()]))
        matrix=np.stack(samples)
        counts=matrix.sum(0)
        def ratios(data):
            n,yes,dy,no,dn=np.moveaxis(data,-1,0)
            with np.errstate(divide="ignore",invalid="ignore"):
                return np.stack([yes/n,dy/yes,dn/no,dy/n],axis=-1)
        estimates=ratios(counts)
        resampled=matrix[np.random.default_rng(1403990000).integers(len(blocks),size=(10000,len(blocks)))].sum(1)
        intervals=[]
        for col in ratios(resampled).T:
            available=col[np.isfinite(col)]
            intervals.append(dict(valid_draws=len(available),bounds=np.quantile(available,[.025,.975]).tolist() if len(available) else None))
        out["paid" if paid else "free"]=dict(roots=int(counts[0]),invest=int(counts[1]),defer=int(counts[3]),
                   estimates=[float(v) if np.isfinite(v) else None for v in estimates],block_intervals=intervals)
    return out


def main(previous,through):
    if (previous,through) not in zip(gate.CHECK,gate.CHECK[1:]):
        raise ValueError("Use exactly one subsequent complete stage")
    result={}
    for s in gate.BASE:
        folder=gate.OUT/str(s)
        params=gate.Gate(gate.read(folder/f"policy-{previous:03d}.json"))
        blocks=[gate.c.read_gz(folder/f"block-{i:03d}.json.gz") for i in range(previous+1,through+1)]
        if any(b["stage_parent"]!=previous for b in blocks):
            raise ValueError("Different continuation policy")
        result[s]=dict(overall=metrics(blocks,params),by_prefix={})
        for style,name in enumerate(("deferred","previous_gate","exploratory")):
            subset=[dict(rows=[r for r in b["rows"] if r["acquisition"]==style]) for b in blocks]
            result[s]["by_prefix"][name]=metrics(subset,params)
    gate.store.freeze(gate.OUT/f"prospective-{previous:03d}-{through:03d}.json",dict(result=result,
        columns=["fraction_invest","H_minus_U_on_invest","H_minus_U_on_defer","policy_gain_over_always_defer_per_enrolled_root"],
        method="new native roots; all three matched future pairs per root; resample entire acquisition blocks, 10000 draws; separate paid and free",
        scope="fixed training source pool under mixed acquisition, not normal-start ranking, not unseen human sources",
        script=gate.train.sha(Path(__file__))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous",type=int)
    parser.add_argument("through",type=int)
    args=parser.parse_args()
    main(args.previous,args.through)
