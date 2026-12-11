"""Evaluate the unassisted suffix-trained policy on the original normal development games."""
from pathlib import Path
from unittest.mock import patch
import argparse

import evaluate_field_mix_validation37 as existing
import evaluate_operating_donor37 as reference
import train_high_tier_suffix37 as training


def candidate(kind,level,s):
    if kind!="high-tier-suffix":
        raise ValueError("Unexpected curriculum family")
    with patch.object(training.base,"OUT",training.OUT):
        return existing.candidate("anchored-recruit",level,s)


def main(level):
    val,mix=reference.val,training.mix
    pre=[candidate("high-tier-suffix",level,s) for s in training.SEEDS]
    if not all(k["paid_games"] and gain>0 for k,gain,*_ in pre) or sum(r[1] for r in pre)/len(pre)<.10:
        raise ValueError("The normal-start developmental gate has not cleared")
    run=val.OUT/f"high-tier-suffix-{level}"
    training.store.freeze(run/"eligibility.json",dict(own_normal_gains=[r[1] for r in pre],
        criterion="both paid, both positive vs own parent, >=.10 average; development reuse only",
        protocol=training.train.sha(training.OUT/"protocol.json"),code=training.train.sha(Path(__file__))))
    with patch.object(val,"candidate",candidate):
        val.main("high-tier-suffix",level)
    if not (run/"results.json").exists():
        return
    control=val.OUT/f"anchored-recruit-{level}"
    fields={}
    for field,start in (("full_bank",0),("source_disjoint",8)):
        def blocks(folder):
            return [training.c.read_gz(folder/f"block-{i:02d}.json.gz") for i in range(start,start+8)]
        tests={}
        for s in training.SEEDS:
            a=blocks(run/f"candidate-{s}")
            refs={"donor":reference.OUT}
            if (control/"results.json").exists():
                refs["same_budget_anchor"]=control/f"candidate-{s}"
            for name,b in refs.items():
                tests.setdefault(name,{})[s]=reference.compare(a,blocks(b),start>0)
        d={}
        for label,parts in tests.items():
            for s,units in parts.items():
                d[f"{s}_vs_{label}"]=reference.interval(units)
            d[f"equal_seeds_vs_{label}"]=reference.interval(mix.np.mean(list(parts.values()),axis=0))
        fields[field]=d
    training.store.freeze(run/"paired-controls.json",dict(fields=fields,
        columns=["rank_gain","first","top4","eighth"],same_budget_available=(control/"results.json").exists()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=training.CHECK)
    main(parser.parse_args().level)
