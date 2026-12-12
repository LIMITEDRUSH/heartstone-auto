"""Account for real paid roots, repeated continuations and optimizer exposure during training."""
import argparse
from collections import Counter
from pathlib import Path

from describe_reverse_warbands37 import ROOT, archive, digest, frozen, read

OUT=ROOT/"postpayment-ppo-v1"
START={16:1,64:17,160:65}


def report(end):
    result,inputs={},{}
    for s in (19001,29003):
        prefixes={}
        for role in ("public","sibling"):
            group=Counter()
            root_ids=set()
            for i in range(START[end],end+1):
                idx=OUT/str(s)/role/f"update-{i:03}.json"
                receipt=read(idx)
                inputs[f"{s}/{role}/{i}"]=digest(idx)
                if role=="public":
                    prefixes[i]=receipt["prefix_digest"]
                elif receipt["prefix_digest"]!=prefixes[i]:
                    raise ValueError("Training arms used different original paid decisions")
                ref=receipt["trajectory"]
                blocks=archive(Path(ref["path"]),ref["sha256"])
                if len(blocks)!=4 or any(len(b)!=32 for b in blocks):
                    raise ValueError("Incomplete sibling trajectories")
                sampled=0
                for family in zip(*blocks,strict=True):
                    g=family[0]
                    h=g["native_seed"]
                    f=g["first_fee"]
                    if h in root_ids or any((x["native_seed"],x["first_fee"],x["prefix_hash"])!=(h,f,g["prefix_hash"]) for x in family):
                        raise ValueError("Duplicate launch or unmatched prefix")
                    root_ids.add(h)
                    if f and not f["gold_debited"]==f["fee"]>0:
                        raise ValueError("Unverified first payment")
                    ranks=[x["placement"] for x in family]
                    group.update(roots=1,paid_roots=bool(f),differing_paid_ranks=bool(f and len(set(ranks))>1),
                                 paid_roots_with_a_first=bool(f and 1 in ranks))
                    for x in family:
                        rank=x["placement"]
                        sampled+=x["suffix_elective"]
                        group.update(terminal_trajectories=1,rank_sum=rank,first=rank==1,top4=rank<=4,eighth=rank==8,
                                     paid_trajectories_with_a_first=bool(f and rank==1),
                                     positive_upgrades_after_first=sum(u["price"]>0 and u["decision"]>f["at"] for u in x["upgrades"]) if f else 0,
                                     paid_trajectories_with_10_later_choices=bool(f and x["suffix_elective"]>=10))
                metrics=receipt["metrics"]
                if sampled!=metrics["available"] or sum(bool(x["first_fee"]) for x in blocks[0])!=receipt["paid_origins"]:
                    raise ValueError("Optimizer exposure differs from actual trajectory")
                group.update(suffix_elective=sampled,optimizer_draws=metrics["draws"],unique_optimizer_rows=metrics["unique"],
                             optimizer_additional_paid=metrics["paid_after_first"],optimizer_from_firsts=metrics["winner_samples"],
                             physical_steps=receipt["cost"]["physical_steps"],batch_advances=receipt["cost"]["batches"])
            result[f"{s}/{role}"]=dict(group,mean_rank=group["rank_sum"]/group["terminal_trajectories"])
    frozen(OUT/"coverage"/f"updates-{START[end]:03}-{end:03}.json",
           dict(design=digest(OUT/"protocol.json"),series=result,inputs=inputs,
                scope="Training trajectories under changing weights and sampled postpayment decisions. "
                      "Four related futures per independently drawn opening. Extra upgrades use recorded prices; "
                      "first payment uses the native wallet. Greedy normal placement and same-entity deployment "
                      "are evaluated separately after all weights are frozen."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("end",type=int,choices=START)
    report(parser.parse_args().end)
