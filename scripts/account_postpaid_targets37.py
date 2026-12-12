"""Audit physical terminal and donor inference costs from the locked collection receipts."""
from collections import Counter
from describe_reverse_warbands37 import ROOT,digest,frozen,read

OUT=ROOT/"postpaid-target-policy-v1"


def account():
    lock=read(OUT/"data-lock.json")
    if len(lock)!=192 or not (OUT/"results.json").exists():
        raise ValueError("Missing full paired collection or locked-model held report")
    totals={}
    for key,sha in lock.items():
        seed,i=key.split("/")
        path=OUT/seed/f"block-{int(i):03}.json"
        if digest(path)!=sha: raise ValueError("Unknown cost receipt")
        for role,v in read(path)["costs"].items():
            sums=totals.setdefault(f"{seed}/{role}",Counter())
            sums.update({k:v[k] for k in ("origins","physical_steps","batches")})
            sums["donor_rows"]+=sum(v["donor_inference_rows"].values())
    if any(v["origins"]!=3072 for v in totals.values()) or len(totals)!=6:
        raise ValueError("Incomplete real terminations")
    all_cost=sum(totals.values(),Counter())
    frozen(OUT/"costs.json",dict(collection={k:dict(v) for k,v in totals.items()},overall=dict(all_cost),
        data=digest(OUT/"data-lock.json"),held=digest(OUT/"results.json"),
        scope="Full 96 fitting+held blocks per seed, including all three genuine complete continuation policies. "
        "Donor rows count extra network evaluations at actual eligible entity choices in the fixed arms. Held "
        "router placements were read from these completed counterfactuals; they are not additional live lobbies. "
        "The original engineering fixtures and any subsequently gated online evaluation are distinct."))


if __name__=="__main__":
    account()
