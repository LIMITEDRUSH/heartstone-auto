"""Use the frozen 40-source assessment after the new 192-game screening gate."""
import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_operating_validation37 as val
import train_recruit_field_mix37 as mix


def candidate(kind, level, seed):
    if kind=="investment-gate":
        import train_investment_gate37 as invest
        stats=mix.read(invest.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
        parent,digest=mix.c.direct.get_weight("original",seed,mix.train.START)
        w=invest.OUT/str(seed)/f"policy-{level:03d}.json"
        gate=invest.Gate(mix.read(w))
        delegate=invest.controller(gate,32)
        def score(f,cards,logits,lanes):
            nonlocal delegate
            if len(lanes)==32 and (f[:,0]==0).all():
                delegate=invest.controller(gate,32)
            return delegate(f,cards,logits,lanes)
        return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],dict(path=str(parent),sha256=digest),score,mix.train.sha(w)
    if kind!="field-mix":
        raise ValueError("Wrong checkpoint family")
    stats=mix.read(mix.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
    meta=mix.read(mix.OUT/f"weight-{seed}-{level}.json")
    return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],meta,None,None


def main(kind,level):
    rows=[candidate(kind,level,s) for s in mix.SEEDS]
    if not all(r[0]["paid_games"] and r[1]>0 for r in rows) or sum(r[1] for r in rows)/len(rows)<.10:
        raise ValueError("Field-mix transfer screening gate has not cleared")
    dest=val.OUT/f"{kind}-{level}"
    protocol=val.dev.research.OUT/f"{kind}-v1"/"protocol.json"
    val.store.freeze(dest/"eligibility.json",dict(gains=[r[1] for r in rows],criterion="both > 0 with paid and mean >= .10",
                    training=mix.train.sha(protocol),evaluation=mix.train.sha(Path(val.__file__)),
                    driver=mix.train.sha(Path(__file__)),status="development reuse of previously exposed source field"))
    with patch.object(val,"candidate",candidate):
        val.main(kind,level)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int)
    parser.add_argument("--kind",choices=("field-mix","investment-gate"),default="field-mix")
    args=parser.parse_args()
    main(args.kind,args.level)
