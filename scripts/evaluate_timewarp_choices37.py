"""Test a learned Timewarp choice policy on the frozen seven-opponent development field."""
import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_operating_donor37 as comparison
import train_timewarp_choices37 as tw


def candidate(kind,level,seed):
    if kind!="timewarp-choice":
        raise ValueError("Unexpected development family")
    stats=tw.mix.read(tw.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
    fitfile=tw.OUT/str(seed)/f"fit-{level:03d}.json"
    fit=tw.mix.read(fitfile)["fit"]
    if fit is None or not stats["learned_candidate"] or not stats["changed_visits"]:
        raise ValueError("The incumbent did not change this seed's ordinary development decisions")
    protocol=tw.mix.read(tw.OUT/"protocol.json")
    tw.base.train.old.expect_sha(tw.base.donor.ANCHOR,protocol["composition"])
    _,_,catalog,_,_=tw.base.train.field.inputs()
    raw=tw.mix.read(tw.c.direct.pilot.DATA/"banks/train.json")
    prior=tw.base.donor.war.Composition(catalog,raw)
    weights=tw.mix.read(tw.base.donor.ANCHOR)["weights"]
    controller=None
    def score(f,ids,logits,lanes):
        nonlocal controller
        if controller is None or (len(lanes)==32 and (f[:,0]==0).all()):
            controller=tw.Rule(prior,weights,fit,32)
        return controller(f,ids,logits,lanes)
    return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],protocol["head"],score,tw.base.train.sha(fitfile)


def main(level):
    val=comparison.val
    rows=[candidate("timewarp-choice",level,s) for s in tw.BASE]
    if not all(m["paid_games"] and gain>0 for m,gain,*_ in rows) or sum(r[1] for r in rows)/len(rows)<.10:
        raise ValueError("The normal-start gate was not reached")
    folder=val.OUT/f"timewarp-choice-{level}"
    val.store.freeze(folder/"eligibility.json",dict(gains=[r[1] for r in rows],
        criterion="both learned, changed ordinary choices, paid, positive vs own parents and >=.10 average",
        training=tw.base.train.sha(tw.OUT/"protocol.json"),evaluator=tw.base.train.sha(Path(val.__file__)),
        driver=tw.base.train.sha(Path(__file__)),role="exposed 40-source development comparison"))
    with patch.object(val,"candidate",candidate):
        val.main("timewarp-choice",level)
    if not (folder/"results.json").exists():
        return
    fields={}
    for label,start in (("full_bank",0),("source_disjoint",8)):
        def blocks(path):
            return [tw.c.read_gz(path/f"block-{i:02d}.json.gz") for i in range(start,start+8)]
        donor=blocks(comparison.OUT)
        units=[comparison.compare(blocks(folder/f"candidate-{s}"),donor,start==8) for s in tw.BASE]
        fields[label]={str(s):comparison.interval(u) for s,u in zip(tw.BASE,units,strict=True)}
        fields[label]["equal_seeds"]=comparison.interval(tw.np.mean(units,axis=0))
    val.store.freeze(folder/"paired-donor.json",dict(fields=fields,columns=["rank_gain","first","top4","eighth"],
        role="Increment over the actual shared initial strategy on identical already exposed 40-source starts."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=tw.CHECK)
    main(parser.parse_args().level)
