"""Evaluate the learned slot-cycling policy against both parents and its economic starting policy."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_hand_cycle37 as train

val, mix = train.metrics.val, train.mix


def main(level):
    r = train.OUT
    spec=mix.read(r/"protocol.json")
    train.study.train.old.expect_sha(train.study.donor.ANCHOR,spec["composition"])
    train.study.train.old.expect_sha(train.study.opening.OUT/"training-source-timing.json",spec["timing"])
    _,_,cat,_,_=train.study.train.field.inputs()
    experts=train.experts(cat,mix.read(train.c.direct.pilot.DATA/"banks/train.json"))
    roles=train.cycle.CardRoles(cat)
    rows={}
    constructors={}
    for s in train.KEYS:
        train.study.train.old.expect_sha(train.study.opening.OUT/str(s)/"gen-024.json",spec["economic"][str(s)])
        stats=mix.read(r/"dev"/f"{level}-{s}"/"metrics.json")
        own=stats["vs_parent"][f"parent-{s}"]["gain"]
        if (not stats["paid_games"] or not stats["cycle_events"].get("deployment_seen") or own<=0
                or stats["vs_parent"]["economic"]["gain"]<=0):
            raise ValueError("Paid deployment, terminal gain over parent and economic initial required")
        file=r/str(s)/f"fit-{level:03d}.json"
        model=mix.read(file)["model"]
        def create(count,expert=experts[s],model=model):
            return train.cycle.Policy(expert,roles,count,fitted=model)
        constructors[s]=create
        rows[s]=stats,own,spec["head"],create,train.study.train.sha(file)
    if mix.np.mean([v[1] for v in rows.values()])<.10:
        raise ValueError("Insufficient mean gain to enter 40-source development")
    dest=val.OUT/f"hand-cycle-{level}"
    val.store.freeze(dest/"eligibility.json",dict(driver=train.study.train.sha(Path(__file__)),
        training=train.study.train.sha(r/"protocol.json"),gains={s:v[1] for s,v in rows.items()},
        field="Previously exposed 40 development sources, no new human source. Each native game starts with a fresh empty route context."))
    native=val.games.rollout
    def rollout(engine,bank,net,key,count,score=None,**kwargs):
        if score in constructors.values():
            score=score(count)
        return native(engine,bank,net,key,count,score,**kwargs)
    with patch.object(val,"candidate",lambda k,l,s:rows[s]),patch.object(val.games,"rollout",rollout):
        val.main("hand-cycle",level)
    if not (dest/"results.json").exists():
        return
    fields={}
    for name,first in (("full_bank",0),("source_disjoint",8)):
        def blocks(folder):
            return [train.c.read_gz(folder/f"block-{i:02d}.json.gz") for i in range(first,first+8)]
        measured={"economic":[],"donor":[]}
        for seed in train.KEYS:
            test=blocks(dest/f"candidate-{seed}")
            for label,p in (("economic",val.OUT/"opening-economy-24"/f"candidate-{seed}"),("donor",train.metrics.OUT)):
                measured[label].append(train.metrics.compare(test,blocks(p),first!=0))
        fields[name]={label:{**{s:train.metrics.interval(u) for s,u in zip(train.KEYS,arr,strict=True)},
                      "equal_seeds":train.metrics.interval(mix.np.mean(arr,axis=0))} for label,arr in measured.items()}
    val.store.freeze(dest/"paired-controls.json",dict(fields=fields,
        columns=["rank_gain","first_delta","top4_delta","eighth_delta"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=train.CHECK)
    main(parser.parse_args().level)
