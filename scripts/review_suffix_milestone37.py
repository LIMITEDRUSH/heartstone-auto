"""Apply the registered 400k resource-allocation rule using complete development receipts."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT=Path(__file__).resolve().parents[1]/"results/curriculum-37.2/policy-research"
OUT=ROOT/"high-tier-suffix-v1"


def read(path):
    return json.loads(path.read_bytes())


def main():
    plan=OUT/"continuation-review-400000.json"
    if not plan.exists() or any((OUT/p).exists() for p in ("retired.json","continue-after-400000.json")):
        return
    paths={s:OUT/"dev"/f"400000-{s}"/"metrics.json" for s in (19001,29003)}
    if not all(p.exists() for p in paths.values()):
        return
    data={s:read(p) for s,p in paths.items()}
    gains=[m["vs_parent"][f"parent-{s}"]["gain"] for s,m in data.items()]
    eligible=min(gains)>0 and sum(gains)/2>=.10 and all(m["paid_games"]>0 for m in data.values())
    evidence={"rule":plan,**{f"normal_{s}":p for s,p in paths.items()}}
    approve=False
    differences={}
    if eligible:
        field=ROOT/"validation-development/high-tier-suffix-400000/paired-controls.json"
        if not field.exists():
            return
        pair=read(field)
        if not pair["same_budget_available"]:
            raise ValueError("Missing equal-budget anchored PPO")
        evidence["paired_controls"]=field
        for k in ("full_bank","source_disjoint"):
            differences[k]={c:pair["fields"][k][f"equal_seeds_vs_{c}"]["estimate"][0] for c in ("donor","same_budget_anchor")}
        approve=all(min(v.values())>0 for v in differences.values()) and max(v["same_budget_anchor"] for v in differences.values())>=.10
    info=dict(decision="continue" if approve else "end recipe; release exclusive optimizer to economic residual",
              target=400000,eligible_for_40=eligible,gains_over_own_parents=gains,development_gains=differences,
              committed_at_decision={s:read(sorted((OUT/str(s)).glob("update-*.json"))[-1])["total"] for s in paths},
              fingerprints={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in evidence.items()})
    dest=OUT/("continue-after-400000.json" if approve else "retired.json")
    # Publish a full JSON document. Multiple supervisor invocations may arrive concurrently.
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",newline="\n",dir=OUT,delete=False) as tmp:
        json.dump(info,tmp,indent=2);tmp.write("\n");tmp.flush();os.fsync(tmp.fileno())
    try:
        try:
            os.link(tmp.name,dest)
        except FileExistsError:
            pass
    finally:
        Path(tmp.name).unlink()
    print(info["decision"],flush=True)


if __name__=="__main__":
    main()
