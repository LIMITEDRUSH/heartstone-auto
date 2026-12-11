"""Check learned archetype decisions on the exposed 40 sources with matched economic parents."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_warband_patterns37 as run

metrics=run.previous.metrics
val=metrics.val


def main(level):
    sdata={}
    for s in run.KEYS:
        stats=run.mix.read(run.OUT/"dev"/f"{level}-{s}"/"metrics.json")
        gain=stats["paired"][f"parent-{s}"]["estimate"][0]
        if not (stats["paid_games"] and stats["changes_against_economic_at_same_state"] and gain>0
                and stats["paired"]["economic"]["estimate"][0]>0):
            raise ValueError("Candidate did not pass the two-seed training-library screen")
        sdata[s]=(stats,gain)
    if run.np.mean([g for _,g in sdata.values()])<.10:
        raise ValueError("Mean original-parent gain below the development entry threshold")
    _,_,catalog,_,_=run.study.train.field.inputs()
    raw=run.mix.read(run.c.direct.pilot.DATA/"banks/train.json")
    experts=run.previous.experts(catalog,raw)
    spec=run.mix.read(run.OUT/"protocol.json")
    refs=run.mix.read(run.OUT/"prior-identities.json")
    dest=val.OUT/f"warband-patterns-{level}"
    rows={};priors={};weights={}
    for s,(stats,gain) in sdata.items():
        source=run.OUT/str(s)/"mixture.json"
        run.study.train.old.expect_sha(source,refs[str(s)])
        run.study.train.old.expect_sha(run.study.opening.OUT/str(s)/"gen-024.json",spec["economic"][str(s)])
        gen=run.OUT/str(s)/f"gen-{level:03d}.json"
        priors[s]=refs[str(s)];weights[s]=run.study.train.sha(gen)
        actor=run.pattern.Policy(experts[s],run.pattern.Patterns(run.mix.read(source),catalog),run.mix.read(gen)["params"])
        rows[s]=stats,gain,spec["head"],actor,weights[s]
    for file,digest in [(run.study.donor.ANCHOR,spec["composition"]),
                        (run.study.opening.OUT/"training-source-timing.json",spec["timing"])]:
        run.study.train.old.expect_sha(file,digest)
    val.store.freeze(dest/"eligibility.json",dict(training=run.study.train.sha(run.OUT/"protocol.json"),
        evaluator=run.study.train.sha(Path(__file__)),priors=priors,learned=weights,screen={s:v[1] for s,v in rows.items()}))
    with patch.object(val,"candidate",lambda k,n,s:rows[s]):
        val.main("warband-patterns",level)
    if not (dest/"results.json").exists():
        return
    fields={}
    for label,first in (("full_bank",0),("source_disjoint",8)):
        def blocks(folder):
            return [run.c.read_gz(folder/f"block-{i:02d}.json.gz") for i in range(first,first+8)]
        measured={"economic":{},"donor":{}}
        for s in run.KEYS:
            candidate=blocks(dest/f"candidate-{s}")
            for name,path in (("economic",val.OUT/"opening-economy-24"/f"candidate-{s}"),("donor",metrics.OUT)):
                measured[name][s]=metrics.compare(candidate,blocks(path),first!=0)
        fields[label]={name:{**{s:metrics.interval(v) for s,v in data.items()},
                             "equal_seeds":metrics.interval(run.np.mean(list(data.values()),axis=0))}
                       for name,data in measured.items()}
    val.store.freeze(dest/"paired-controls.json",dict(fields=fields,columns=["rank_gain","first_delta","top4_delta","eighth_delta"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=run.CHECK)
    main(parser.parse_args().level)
