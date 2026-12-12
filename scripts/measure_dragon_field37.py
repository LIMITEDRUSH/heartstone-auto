"""Characterize the public lobby-type composition of past normal and curriculum training signals."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from describe_reverse_warbands37 import DATA, ROOT, archive, digest, frozen, read
from measure_previsit_composition37 import DATA as ACTOR_DATA, L

OUT=DATA/"lobby-types"


def normalize(panel):
    return {k:dict(v) for k,v in panel.items()}


def ordinary(s,fit_ids,lock):
    counts={}
    for i in fit_ids:
        receipt=ACTOR_DATA/str(s)/f"data-{i:03}.json"
        if digest(receipt)!=lock[f"{s}-{i}"]: raise ValueError("Changed native trajectory receipt")
        index=read(receipt)
        path=Path(index["files"]["actor"]["path"])
        if digest(path)!=index["files"]["actor"]["sha256"]: raise ValueError("Public observation archive changed")
        with np.load(path) as d:
            f,lanes,a=d["f"],d["lane"],d["action"]
        flag=f[:,L.F["global"][1]-11+2]>0
        starts=np.flatnonzero(np.r_[True,lanes[1:]!=lanes[:-1]])
        if list(lanes[starts])!=list(range(32)) or not np.all(flag==flag[starts][lanes]):
            raise ValueError("Wrong learner lane or variable lobby tribe in one opening")
        paid=(a==L.A_UPGRADE)&(f[:,11]>0)
        for h,(rank,dragon) in enumerate(zip(index["ranks"],flag[starts],strict=True)):
            k=("ordinary" if i<=64 else "sustained")+("/dragon" if dragon else "/other")
            c=counts.setdefault(k,Counter())
            c["origins"]+=1
            c["first"]+=rank==1
            c["top4"]+=rank<=4
            c["rank_sum"]+=rank
            did_pay=bool(paid[lanes==h].any())
            c["paid"]+=did_pay
            c["paid_first"]+=did_pay and rank==1
    return normalize(counts)


def run():
    lock=read(ACTOR_DATA/"data-lock.json")["data"]
    fit_ids=read(ACTOR_DATA/"training-protocol.json")["fit_blocks"]
    frozen(OUT/"scope.json",dict(code=digest(Path(__file__)), native_data=digest(ACTOR_DATA/"data-lock.json"),
        reverse_data=digest(DATA/"data-lock.json"), named_group="Public enabled lobby tribes include DRAGON vs do not. "
        "Chosen after inspecting the historical paired firsts and first three fitting blocks' lobby counts. "
        "Count all fitting opening ranks and actual elective fees separately under ordinary/sustained historical "
        "sampling. Separately classify 48 both-live matched curriculum origins and their eight previously renewed "
        "future placements under one sampled continuer. No new trajectories, no grouping or conditioning of the "
        "formal normal evaluation. Prevalence in winning-selected states is not the prevalence of the tribe in normal games."))
    data_lock=read(DATA/"data-lock.json")["archives"]
    @lru_cache(maxsize=2)
    def saved(s,i):
        receipt=DATA/"captures"/str(s)/f"{i:03}.json"
        if digest(receipt)!=data_lock[f"{s}/{i}"]: raise ValueError("Snapshot source changed")
        ref=read(receipt)["file"]
        return archive(Path(ref["path"]),ref["sha256"])
    groups={}
    for o in read(DATA/"origins.json")["rows"]:
        s,pair=o["generator"],o["pair"]
        i,h,role=pair["i"],pair["h"],pair["winner"]
        g=saved(s,i)[f"{h}/{role}/7"]["seal"]["native"]["game"]
        if g["seed"]!=pair["native"]: raise ValueError("Wrong prior opening")
        key=f"{s}/"+("dragon" if g["lobby_races"]&4 else "other")
        c=groups.setdefault(key,Counter())
        c["origins"]+=1
        outcomes=archive(ROOT/"first-place-prefix-v1"/str(s)/f"futures-{i:03}-{h:02}.json.gz",o["historical"])["results"]
        for name,arm in (("winner",role),("sibling",o["alternate"])):
            ranks=outcomes[arm+"-sample"]
            if len(ranks)!=8: raise ValueError("Missing shared renewed futures")
            c[name+"_renewed_first"]+=ranks.count(1)
            c[name+"_origins_with_new_first"]+=1 in ranks
            c[name+"_renewed_rank_sum"]+=sum(ranks)
    frozen(OUT/"results.json",dict(fitting={str(s):ordinary(s,fit_ids,lock) for s in (19001,29003)},
        selected_curriculum=normalize(groups)))


if __name__=="__main__":
    run()
