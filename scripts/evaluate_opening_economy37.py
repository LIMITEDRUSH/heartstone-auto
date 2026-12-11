"""Test a trained economic policy against both normal parents and the shared donor."""
import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_operating_donor37 as reference
import train_opening_economy37 as experiment


def candidate(kind, level, seed):
    if kind != "opening-economy":
        raise ValueError("Wrong economic candidate")
    x = experiment
    stats = x.mix.read(x.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
    protocol = x.mix.read(x.OUT/"protocol.json")
    source = x.OUT/"training-source-timing.json"
    x.train.old.expect_sha(source,protocol["timing"])
    x.train.old.expect_sha(x.donor.ANCHOR,protocol["composition"])
    path = x.OUT/str(seed)/f"gen-{level:03d}.json"
    params = x.mix.read(path)["params"]
    _,_,catalog,_,_ = x.train.field.inputs()
    prior = x.donor.war.Composition(catalog,x.mix.read(x.c.direct.pilot.DATA/"banks/train.json"))
    rule = x.econ.Economy(prior,x.mix.read(x.donor.ANCHOR)["weights"],
                          x.mix.read(source)["median_first_observed_turn"],params)
    return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],protocol["head"],rule,x.train.sha(path)


def main(level):
    x, val = experiment, reference.val
    rows = [candidate("opening-economy",level,s) for s in x.BASE]
    if not all(m["paid_games"] and g>0 for m,g,*_ in rows) or sum(r[1] for r in rows)/len(rows)<.10:
        raise ValueError("Normal-start economic screen has not cleared")
    folder = val.OUT/f"opening-economy-{level}"
    x.store.freeze(folder/"eligibility.json",dict(gains=[r[1] for r in rows],
        training=x.train.sha(x.OUT/"protocol.json"),driver=x.train.sha(Path(__file__)),
        criterion="both trained, positive vs own original and at least .10 mean rank gain; fixed 40-source development only"))
    with patch.object(val,"candidate",candidate):
        val.main("opening-economy",level)
    if (folder/"results.json").exists():
        fields={}
        for title,start in (("full_bank",0),("source_disjoint",8)):
            def blocks(path):
                return [x.c.read_gz(path/f"block-{i:02d}.json.gz") for i in range(start,start+8)]
            base=blocks(reference.OUT)
            diffs=[reference.compare(blocks(folder/f"candidate-{s}"),base,start>0) for s in x.BASE]
            fields[title]={str(s):reference.interval(d) for s,d in zip(x.BASE,diffs,strict=True)}
            fields[title]["equal_seeds"]=reference.interval(x.np.mean(diffs,axis=0))
        x.store.freeze(folder/"paired-donor.json",dict(fields=fields,columns=["rank_gain","first","top4","eighth"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=experiment.CHECK)
    main(parser.parse_args().level)
