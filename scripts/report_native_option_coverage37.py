"""Count attainable firsts and rank variation in the fixed fitting branches of the new round trial."""
import argparse
from pathlib import Path

import train_native_option_values37 as training

t = training.trial
OUT = t.OUT/"fitting-coverage"


def run(level):
    t.store.freeze(OUT/"definition.json",dict(code=t.r.train.sha(Path(__file__)),design=t.r.train.sha(t.OUT/"upper-protocol.json"),
        scope="Descriptive coverage for blocks used for training only. At each fixed milestone compare the five "
              "actual matched outcomes on the same opening under the same later randomized mode schedule. Count first "
              "from the neutral pivot, from any branch and from multiple branches; all five may coincide for unreached "
              "or untouched pivots. Do not use the better branch, its identity or its success to filter training roots. "
              "For firsts after genuine investment count an actual elective positive-fee payment in the visible option "
              "round history; report separately from any first. One matched future is not repeatability or a true value."))
    for seed in t.SEEDS:
        dest=OUT/str(seed)/f"blocks-{level:03}.json"
        if dest.exists():
            continue
        counts=dict(roots=0,eligible=0,first_neutral_pivot=0,first_in_any=0,first_in_multiple=0,first_only_changed_arm=0,
                    paid_first_in_any=0,different_ranks=0,better_than_neutral_available=0)
        total=t.np.zeros(5)
        for i in t.BLOCKS[:level]:
            if i%8==0: continue
            if t.base.paused(): return
            receipt=t.mix.read(t.receipt(seed,i))
            arms=[]
            for a in t.OPTIONS:
                ref=receipt["archives"][str(a)]
                p=Path(ref["path"])
                t.fit.offline.checked(p,ref["sha256"])
                arms.append(t.c.read_gz(p)["rows"])
            for group in zip(*arms,strict=True):
                ranks=t.np.asarray([v["placement"] for v in group])
                won=ranks==1
                pays=[any(u["own_events"][0]>0 for u in g["option_rounds"]) for g in group]
                counts["roots"]+=1
                counts["first_neutral_pivot"]+=int(won[0])
                counts["first_in_any"]+=int(won.any())
                counts["first_in_multiple"]+=int(won.sum()>=2)
                counts["first_only_changed_arm"]+=int(not won[0] and won[1:].any())
                counts["paid_first_in_any"]+=int((won&pays).any())
                counts["different_ranks"]+=int(ranks.min()!=ranks.max())
                counts["better_than_neutral_available"]+=int(ranks.min()<ranks[0])
                total+=ranks
            counts["eligible"]+=receipt["reached"]
        t.store.freeze(dest,dict(seed=seed,level=level,counts=counts,average_ranks=(total/counts["roots"]).tolist()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("level",type=int,choices=training.LEVELS)
    run(cli.parse_args().level)
