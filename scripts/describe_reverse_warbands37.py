"""Measure where stats accumulated on the already saved paired paths into competitive late boards."""
import gzip
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

from check_reflector_origin37 import native

ROOT=Path(__file__).resolve().parents[1]/"results/curriculum-37.2/policy-research"
DATA=ROOT/"reverse-recruit-v1"
OUT=DATA/"warbands"
TURNS=(7,9,11)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen(path,obj):
    obj=json.loads(json.dumps(obj,allow_nan=False))
    if path.exists():
        if read(path)!=obj: raise ValueError(f"Archive changed: {path}")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    tmp.replace(path)


def archive(path,sha):
    b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()!=sha: raise ValueError(f"Hash mismatch: {path}")
    return json.loads(gzip.decompress(b))


def run():
    frozen(OUT/"definition.json",dict(code=digest(Path(__file__)),snapshots=digest(DATA/"data-lock.json"),
        population="All both-live matched historical winner/sibling states in the existing reverse curriculum. "
        "Originally selected on one sampled terminal. Match within native opening, report both generators separately. "
        "Raw own attack plus current health at first recruit observation T7,T9,T11, before that turn's actions. "
        "Attribute body to its current holder's base printed identity, merging normal/golden. This does not identify "
        "the enabler. Cross-reference already exposed eight renewed T11 futures with common sampled continuation. "
        "These are selected training origins, not independent validation or per-action credit.",
        nomination="Exploratory shortlist only. For both generators require the same holder to have positive net "
        "winner-minus-sibling excess GROWTH from T7 to T11 in at least 4 distinct pairs, positive mean across all "
        "pairs, and positive mean renewed placement advantage among the positive-contribution pairs. Report every "
        "holder including counterexamples, number of negative contributions and the influence of the largest pair. "
        "A shortlist cannot authorize a preference label, reward or success conclusion.",new_rollouts=0))
    origins=read(DATA/"origins.json")["rows"]
    locks=read(DATA/"data-lock.json")
    cards=json.loads(native(True).catalog_json())
    index={v["cid"]:v for v in cards}
    labels={v["id"]:v["name_zh"] or v["name"] for v in cards}
    @lru_cache(maxsize=2)
    def starts(s,i):
        receipt=DATA/"captures"/str(s)/f"{i:03}.json"
        if digest(receipt)!=locks["archives"][f"{s}/{i}"]: raise ValueError("Unrecognized boundary manifest")
        ref=read(receipt)["file"]
        return archive(Path(ref["path"]),ref["sha256"])

    summaries,panels={},{}
    for s in (19001,29003):
        roots=[]
        for origin in (v for v in origins if v["generator"]==s):
            pair=origin["pair"]
            i,h,winner=pair["i"],pair["h"],pair["winner"]
            other=origin["alternate"]
            renewed=archive(ROOT/"first-place-prefix-v1"/str(s)/f"futures-{i:03}-{h:02}.json.gz",origin["historical"])
            if renewed["pair"]!=pair: raise ValueError("Different historical opening")
            a,b=[renewed["results"][role+"-sample"] for role in (winner,other)]
            if len(a)!=8 or len(b)!=8: raise ValueError("Incomplete stochastic renewals")
            rows={}
            for role in (winner,other):
                for t in TURNS:
                    snap=starts(s,i)[f"{h}/{role}/{t}"]
                    game=snap["seal"]["native"]["game"]
                    if game["seed"]!=pair["native"] or game["turn"]!=t: raise ValueError("Boundary drift")
                    own=game["players"][0]
                    body=Counter()
                    for unit in own["board"]:
                        card=index[unit["card"]]
                        body[card["normal_id"] or card["id"]]+=unit["atk"]+unit["hp"]
                    rows[role,t]=dict(body=dict(body),total=sum(body.values()),health=own["health"]+own["armor"],
                        tier=own["tier"],hero=index[own["hero"]]["id"])
            ids=set().union(*(v["body"].keys() for v in rows.values()))
            def gap(t,k): return rows[winner,t]["body"].get(k,0)-rows[other,t]["body"].get(k,0)
            gain={k:gap(11,k)-gap(7,k) for k in ids}
            board_gap={str(t):rows[winner,t]["total"]-rows[other,t]["total"] for t in TURNS}
            if sum(gain.values())!=board_gap["11"]-board_gap["7"]: raise ValueError("Unreconciled body decomposition")
            roots.append(dict(native=pair["native"],winner=winner,sibling=other,gain=gain,gap=board_gap,
                renewed=mean(b)-mean(a),renewed_first_winner=a.count(1),renewed_first_sibling=b.count(1),
                boards={f"{role}/{t}":v for (role,t),v in rows.items()}))
        if len({v["native"] for v in roots})!=len(roots): raise ValueError("Repeated opening")
        ids=sorted(set().union(*(r["gain"].keys() for r in roots)))
        holders={}
        for k in ids:
            values=[z["gain"].get(k,0) for z in roots]
            pos=[r for r,v in zip(roots,values,strict=True) if v>0]
            holders[k]=dict(name=labels[k],positive=len(pos),negative=sum(v<0 for v in values),mean_all=mean(values),
                sum_positive=sum(max(v,0) for v in values),largest=max(values),without_largest=(sum(values)-max(values))/(len(values)-1),
                renewed_on_positive=mean(r["renewed"] for r in pos) if pos else None)
        summaries[str(s)]=dict(roots=len(roots),holders=holders,
            growth_gap=dict(mean=mean(sum(r["gain"].values()) for r in roots),median=median(sum(r["gain"].values()) for r in roots)),
            mean_gap_by_turn={str(t):mean(r["gap"][str(t)] for r in roots) for t in TURNS})
        panels[str(s)]=roots
    shortlist=[]
    for k in sorted(set.intersection(*(set(s["holders"]) for s in summaries.values()))):
        if all(x["positive"]>=4 and x["mean_all"]>0 and x["renewed_on_positive"]>0
               for x in (s["holders"][k] for s in summaries.values())):
            shortlist.append(k)
    frozen(OUT/"results.json",dict(summary=summaries,shortlist=shortlist,by_root=panels))


if __name__=="__main__":
    run()
