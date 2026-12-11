"""Evaluate both economic-residual policies and their actual starting policies on 40 development sources."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_economic_residual37 as training

val, mix = training.compare.val, training.mix


def candidate(kind, level, seed):
    if kind != "economic-residual":
        raise ValueError("Unexpected policy family")
    folder = training.OUT / "dev" / f"{level}-{seed}"
    m = mix.read(folder/"metrics.json")
    own = m["vs_parent"][f"parent-{seed}"]["gain"]
    init_gain = mix.read(folder/"starting-policy-and-controls.json")["paired"]["economic_initial"]["estimate"][0]
    head = mix.read(training.OUT/f"weight-{seed}-{level}.json")
    protocol = training.train.sha(training.OUT/"protocol.json")
    if init_gain<=0 or head["required_economic_protocol"]!=protocol or head["seed"]!=seed:
        raise ValueError("Missing incremental gain or changed deployed policy")
    return m,own,head,None,protocol


def main(level):
    rows = {s:candidate("economic-residual",level,s) for s in training.KEYS}
    if not all(v[0]["paid_games"] and v[1]>0 for v in rows.values()) or mix.np.mean([v[1] for v in rows.values()])<.10:
        raise ValueError("Two-seed normal-start screening gate failed")
    folder = val.OUT/f"economic-residual-{level}"
    raw_loader = val.c.load_policy
    _,_,catalog,_,_ = training.train.field.inputs()
    raw = mix.read(training.c.direct.pilot.DATA/"banks/train.json")
    spec = mix.read(training.OUT/"protocol.json")
    training.train.old.expect_sha(training.base.donor.ANCHOR, spec["composition"])
    training.train.old.expect_sha(training.opening.OUT/"training-source-timing.json",spec["timing"])
    fixed_head = spec["head"]
    training.train.old.expect_sha(Path(fixed_head["path"]),fixed_head["sha256"])
    fixed = raw_loader(fixed_head["path"],"cuda").eval().requires_grad_(False)
    resolved = {Path(v[2]["path"]).resolve():s for s,v in rows.items()}
    def load(path, device):
        base = raw_loader(path,device)
        seed = resolved.get(Path(path).resolve())
        if seed is None:
            return base
        training.train.old.expect_sha(training.opening.OUT/str(seed)/"gen-024.json",spec["economic"][str(seed)])
        net = training.build(catalog,raw,seed,fixed)
        net.backbone = base
        return net.eval()
    val.store.freeze(folder/"eligibility.json",dict(gains={s:v[1] for s,v in rows.items()},
        driver=training.train.sha(Path(__file__)),deployed=training.train.sha(training.OUT/"protocol.json"),
        field="Original 40 development sources only. Both actual Gen24 starting policies are already scored on these exact lobbies."))
    with patch.object(val,"candidate",candidate),patch.object(val.c,"load_policy",load):
        val.main("economic-residual",level)
    if not (folder/"results.json").exists():
        return
    fields = {}
    for name,start in (("full_bank",0),("source_disjoint",8)):
        def read_blocks(p):
            return [training.c.read_gz(p/f"block-{i:02d}.json.gz") for i in range(start,start+8)]
        results = {}
        for s in training.KEYS:
            tests = read_blocks(folder/f"candidate-{s}")
            refs = {"economic_initial":val.OUT/"opening-economy-24"/f"candidate-{s}","donor":training.compare.OUT}
            for family in ("peer-recruit","anchored-recruit"):
                path = val.OUT/f"{family}-{level}"
                if (path/"results.json").exists():
                    refs[family] = path/f"candidate-{s}"
            for label,root in refs.items():
                results.setdefault(label,{})[s] = training.compare.compare(tests,read_blocks(root), start!=0)
        fields[name] = {label:{**{s:training.compare.interval(u) for s,u in by_seed.items()},
                         "equal_seeds":training.compare.interval(mix.np.mean(list(by_seed.values()),axis=0))}
                        for label,by_seed in results.items()}
    val.store.freeze(folder/"paired-controls.json",dict(fields=fields,
        columns=["rank_gain","first_delta","top4_delta","eighth_delta"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=training.CHECK)
    main(parser.parse_args().level)
