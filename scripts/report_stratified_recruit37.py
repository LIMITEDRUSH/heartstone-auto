"""Check actual sampled action coverage and terminal contrasts in the first fixed training window."""
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from train_public_warband_strength37 import BASE, digest, freeze


OUT=BASE/"stratified-recruit-ppo-v1"
COUNT=16


def report(s,role):
    counts=Counter()
    seen=set();input_hashes=[]
    for i in range(1,COUNT+1):
        file=OUT/str(s)/role/f"update-{i:03d}.json"
        meta=json.loads(file.read_bytes());tape=file.with_suffix(".json.gz")
        if digest(tape)!=meta["tape"]:raise ValueError("Changed training panel")
        input_hashes.append(digest(file))
        panel=json.loads(gzip.decompress(tape.read_bytes()))
        groups=defaultdict(list)
        for row in panel["rows"]:groups[row["native"]].append(row)
        if len(groups)!=32 or seen.intersection(groups):raise ValueError("Repeated normal origin")
        seen.update(groups)
        counts.update(roots=len(groups),terminal_paths=meta["terminals"],optimizer_draws=meta["optimizer_draws"],
                      unique_drawn=meta["unique_sampled_decisions"],fractional_labels=meta["fractional_rank_targets"])
        for rows in groups.values():
            parent,=[z for z in rows if z["group"]<0]
            children=sorted((z for z in rows if z["group"]>=0),key=lambda z:z["group"])
            if not children:
                if parent.get("split") or parent["rank"] not in range(1,9):raise ValueError("Missing terminal")
                continue
            if not parent["split"] or len(children)!=3:raise ValueError("Incomplete fork")
            p,q=parent["probs"]
            expected=[p,q,1-p-q] if role=="stratified" else [1/3]*3
            if any(abs(z["mass"]-v)>1e-6 for z,v in zip(children,expected,strict=True)):
                raise ValueError("Wrong conditional mass")
            actions={z["pivot_action"] for z in children}
            counts["forks"]+=1
            counts["both_upgrade_and_refresh_observed"]+={1,3}<=actions
            counts["all_three_economic_classes_observed"]+=({1,3}<=actions and len(actions)==3)
            counts["different_terminal_ranks"]+=len({z["rank"] for z in children})>1
            if role=="stratified":
                pay,redraw,other=children
                if (pay["pivot_action"],redraw["pivot_action"])!=(3,1) or other["pivot_action"] in (1,3):
                    raise ValueError("Invalid conditional action coverage")
                diff=redraw["rank"]-pay["rank"]
                counts["pay_rank_better_than_refresh"]+=diff>0
                counts["pay_rank_equal_to_refresh"]+=diff==0
                counts["pay_rank_worse_than_refresh"]+=diff<0
                counts["sum_refresh_minus_pay_rank"]+=diff
    return dict(counts=dict(counts),updates=input_hashes)


if __name__=="__main__":
    evidence={f"{s}-{role}":report(s,role) for s in (19001,29003) for role in ("iid","stratified")}
    freeze(OUT/"training-coverage-016.json",dict(evidence=evidence,driver=digest(Path(__file__)),
        interpretation="Actual first 16 updating policies in each role and seed, not a frozen-policy comparison. Matched root counts and optimized draws, different state visitation once trained. Equal-weight conditional paired outcome counts are descriptive and never used as hard upgrade labels."))
