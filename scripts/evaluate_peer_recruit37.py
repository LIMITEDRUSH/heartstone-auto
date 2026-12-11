"""Apply the existing normal seven-opponent development field to the peer-trained weights."""
import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_field_mix_validation37 as evaluation
import evaluate_operating_donor37 as comparison
import train_peer_recruit37 as peer


def candidate(kind, level, seed):
    if kind != "peer-recruit":
        raise ValueError("Wrong model family for peer evaluation")
    # Both training conditions use the identical public deployable architecture.
    with patch.object(peer.base, "OUT", peer.OUT):
        return evaluation.candidate("anchored-recruit", level, seed)


def main(level):
    val, mix = evaluation.val, evaluation.mix
    rows = [candidate("peer-recruit",level,s) for s in peer.NAMESPACES]
    if not all(m["paid_games"] and gain>0 for m,gain,*_ in rows) or sum(r[1] for r in rows)/len(rows)<.10:
        raise ValueError("The ordinary normal-start screening gate has not been met")
    dest=val.OUT/f"peer-recruit-{level}"
    val.store.freeze(dest/"eligibility.json",dict(gains=[r[1] for r in rows],
        criterion="both > 0 with paid and mean >= .10",training=mix.train.sha(peer.OUT/"protocol.json"),
        evaluation=mix.train.sha(Path(val.__file__)),driver=mix.train.sha(Path(__file__)),
        architecture_loader=mix.train.sha(Path(evaluation.__file__)),status="development reuse of previously exposed source field"))
    with patch.object(val,"candidate",candidate):
        val.main("peer-recruit",level)
    if not (dest/"results.json").exists():
        return
    control=val.OUT/f"anchored-recruit-{level}"
    paired={}
    for label,start in (("full_bank",0),("source_disjoint",8)):
        def blocks(folder):
            return [mix.c.read_gz(folder/f"block-{b:02d}.json.gz") for b in range(start,start+8)]
        tests={"donor":[], "same_budget_anchor":[]}
        parts={}
        for seed in peer.NAMESPACES:
            x=blocks(dest/f"candidate-{seed}")
            refs={"donor":comparison.OUT}
            if (control/"results.json").exists():
                refs["same_budget_anchor"]=control/f"candidate-{seed}"
            for name,folder in refs.items():
                units=comparison.compare(x,blocks(folder),start!=0)
                tests[name].append(units)
                parts[f"{seed}_vs_{name}"]=comparison.interval(units)
        for name,units in tests.items():
            if units:
                parts[f"two_seeds_vs_{name}"]=comparison.interval(mix.np.mean(units,axis=0))
        paired[label]=parts
    version="paired-controls.json" if (control/"results.json").exists() else "paired-donor-only.json"
    val.store.freeze(dest/version,dict(fields=paired,columns=["rank_gain","first","top4","eighth"],
        same_budget_status="complete" if (control/"results.json").exists() else "not yet evaluated on this field",
        role="Shared starting policy and matched-budget seven-recorded-opponent PPO, using the same 40 development sources and same native lobby streams."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=peer.CHECKPOINTS)
    main(parser.parse_args().level)
