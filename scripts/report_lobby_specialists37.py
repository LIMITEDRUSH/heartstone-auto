"""Summarize the actual normal training origins and optimizer support in each public lobby group."""
import argparse
from collections import Counter
from pathlib import Path

from describe_reverse_warbands37 import ROOT,archive,digest,frozen,read

OUT=ROOT/"lobby-specialists-v1"


def report(end):
    result,provenance={},{}
    start={32:1,128:33,256:129,512:257}[end]
    for s in (19001,29003):
        for role in ("tribe","coin"):
            label=f"{s}/{role}"
            counts={k:Counter() for k in ("dragon","other","optimizer-0","optimizer-1")}
            ids=set()
            for i in range(start,end+1):
                idx=OUT/str(s)/role/f"update-{i:03}.json"
                receipt=read(idx)
                provenance[f"{label}/{i}"]=digest(idx)
                ref=receipt["trajectory"]
                games=archive(Path(ref["path"]),ref["sha256"])
                if len(games)!=32: raise ValueError("Incomplete training block")
                for g in games:
                    if g["native_seed"] in ids: raise ValueError("Repeated ordinary training root")
                    ids.add(g["native_seed"])
                    group=counts["dragon" if g["dragon"] else "other"]
                    fees=[v for v in g["upgrades"] if v["price"]>0]
                    group.update(origins=1,first=g["placement"]==1,top4=g["placement"]<=4,eighth=g["placement"]==8,
                        rank_sum=g["placement"],paid_games=bool(fees),first_and_paid=bool(fees) and g["placement"]==1,
                        paid_in_specialist_window=any(5<=v["turn"]<=10 for v in fees),
                        decisions_in_specialist_window=g["controlled_actions"])
                for k,metrics in receipt["metrics"]["by_expert"].items():
                    counts["optimizer-"+k].update({f:v for f,v in metrics.items() if f!="peak_grad"})
            if len(ids)!=(end-start+1)*32: raise ValueError("Missing independent origins")
            result[label]={k:dict(v) for k,v in counts.items()}
    frozen(OUT/"coverage"/f"updates-{start:03}-{end:03}.json",dict(updates=[start,end],seeds=result,receipts=provenance,
        design=digest(OUT/"training-inputs.json"),scope="Actual stochastic complete training games with evolving weights. "
        "Public lobby groups partition normal openings in both arms. The optimizer group is the public group only "
        "in TRIBE; in COIN it is the independent policy coin. Sampled decisions from the same first are correlated."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("end",type=int,choices=(32,128,256,512))
    report(cli.parse_args().end)
