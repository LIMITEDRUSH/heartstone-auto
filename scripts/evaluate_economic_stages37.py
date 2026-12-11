"""Test a frozen multi-turn model on the previously exposed 40 development sources."""
import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_operating_donor37 as reference
import train_economic_stages37 as experiment


def candidate(kind, level, seed):
    x = experiment
    protocol = x.mix.read(x.OUT/"protocol.json")
    model_file = x.OUT/str(seed)/f"fit-{level:03d}.json"
    stats = x.mix.read(x.OUT/"dev"/f"{level}-{seed}"/"metrics.json")
    for path, digest in [(x.donor.ANCHOR,protocol["anchor"]),
                         (x.opening.OUT/"training-source-timing.json",protocol["timing"]),
                         (x.opening.OUT/str(seed)/"gen-008.json",protocol["expert_hashes"][str(seed)])]:
        x.train.old.expect_sha(path,digest)
    _, _, catalog, _, _ = x.train.field.inputs()
    scorer = x.expert(catalog,seed)
    model = x.mix.read(model_file)["stages"]
    # The validation harness reuses its scorer across blocks. Initialize a new
    # policy separately for each lobby's first action in each ordinary block.
    policy = None
    prior_turn = x.np.full(32,-1)
    def score(f,cards,logits,lanes):
        nonlocal policy
        turn = x.np.rint(f[:,0]*20).astype(int)
        if policy is None:
            policy = x.stage.Policy(scorer,model,32)
        reset = lanes[turn < prior_turn[lanes]]
        policy.stage[reset] = -2
        policy.mode[reset] = 0
        for lane in reset:
            policy.history[lane] = []
        prior_turn[lanes] = turn
        return policy(f,cards,logits,lanes)
    return stats,stats["vs_parent"][f"parent-{seed}"]["gain"],protocol["head"],score,x.train.sha(model_file)


def main(level):
    x, val = experiment, reference.val
    rows = [candidate("economic-stages",level,s) for s in x.KEYS]
    gains = [r[1] for r in rows]
    if not all(m["paid_games"] and g>0 and any(any(v[1:]) for v in m["stage_modes"].values())
               for m,g,*_ in rows) or sum(gains)/len(gains)<.10:
        raise ValueError("Both trained stage policies must clear the normal-start screen")
    folder = val.OUT/f"economic-stages-{level}"
    x.store.freeze(folder/"eligibility.json",dict(gains=gains,protocol=x.train.sha(x.OUT/"protocol.json"),
        driver=x.train.sha(Path(__file__)),criterion="Two changed policies with natural paid upgrades, positive own-parent gains and at least .10 equal-seed gain. Exposed 40 only."))
    with patch.object(val,"candidate",candidate):
        val.main("economic-stages",level)
    if (folder/"results.json").exists():
        fields = {}
        for name, start in (("full_bank",0),("source_disjoint",8)):
            def blocks(path):
                return [x.c.read_gz(path/f"block-{i:02d}.json.gz") for i in range(start,start+8)]
            original = blocks(reference.OUT)
            gains = [reference.compare(blocks(folder/f"candidate-{s}"),original,start>0) for s in x.KEYS]
            fields[name] = {str(s):reference.interval(g) for s,g in zip(x.KEYS,gains)}
            fields[name]["equal_seeds"] = reference.interval(x.np.mean(gains,axis=0))
        x.store.freeze(folder/"paired-donor.json",dict(fields=fields,columns=["rank_gain","first","top4","eighth"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=experiment.CHECK)
    main(parser.parse_args().level)
