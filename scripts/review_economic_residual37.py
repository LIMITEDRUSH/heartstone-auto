"""Resolve the registered terminal-reward PPO continuation decision at its locked 400k weights."""
import hashlib

from review_suffix_milestone37 import ROOT,read
from train_public_warband_strength37 import freeze

OUT=ROOT/"economic-residual-v1"


def main():
    if any((OUT/name).exists() for name in ("continue-after-400000.json","retired.json")):
        return
    files=[OUT/"continuation-review-400000.json"]
    normal={}
    for seed in (19001,29003):
        dest=OUT/"dev"/f"400000-{seed}"
        m=dest/"metrics.json";d=dest/"starting-policy-and-controls.json"
        if not d.exists():
            return
        stats=read(m)
        normal[seed]=dict(parent=stats["vs_parent"][f"parent-{seed}"]["gain"],
            economic=read(d)["paired"]["economic_initial"]["estimate"][0],paid=stats["paid_games"])
        files.extend([m,d])
    enter=all(min(a.values())>0 for a in normal.values()) and sum(a["parent"] for a in normal.values())/2>=.10
    delta={}
    if enter:
        controls=ROOT/"validation-development/economic-residual-400000/paired-controls.json"
        if not controls.exists():
            return
        files.append(controls)
        for k,v in read(controls)["fields"].items():
            delta[k]={n:v[n]["equal_seeds"]["estimate"][0] for n in ("economic_initial","anchored-recruit")}
        if set(delta)!={"full_bank","source_disjoint"}:
            raise ValueError("Incomplete matched 40-source comparisons")
    go=enter and all(min(v.values())>0 for v in delta.values()) and max(v["economic_initial"] for v in delta.values())>=.10
    freeze(OUT/("continue-after-400000.json" if go else "retired.json"),dict(continue_training=go,
        frozen_decisions_per_seed=400000,eligible_for_40=enter,normal=normal,field_increment=delta,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    print("economic residual 400k continuation",go,flush=True)


if __name__=="__main__":
    main()
