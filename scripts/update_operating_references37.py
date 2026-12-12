"""Aggregate every completed eight-block ordinary reference panel at the December 11 cutoff."""
import collections
import gzip
import json
from pathlib import Path

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze

PANELS=("goal-conditioned-recruit-v1","native-action-returns-v1","recruit-intent-decoder-v1",
        "shop-carry-iteration-v1","golden-investment-order-v1","legacy-operation-transfer-v1")
ACTORS=("economic-19001","economic-29003","parent-19001","parent-29003")
OUT=BASE/"economic-reference-panels-v2"


def main():
    OUT.mkdir(exist_ok=True)
    manifest={};blocks=[];totals={k:collections.Counter() for k in ACTORS};seen=set()
    for name in PANELS:
        path=BASE/name/"normal"
        labels={a:a if name==PANELS[0] else "-".join(reversed(a.split("-"))) for a in ACTORS}
        keys=sorted(p.name for p in (path/labels[ACTORS[0]]).glob("*.json.gz"))
        if len(keys)!=8:raise ValueError("Incomplete fixed panel")
        manifest[name]={}
        for key in keys:
            block={};draws={};ids=None
            for a,folder in labels.items():
                p=path/folder/key;rows=json.loads(gzip.decompress(p.read_bytes()))
                native=[r["native_seed"] for r in rows]
                if len(set(native))!=32 or (ids is not None and ids!=native):raise ValueError("Unpaired native game")
                ids=native
                manifest[name][f"{folder}/{key}"]=digest(p)
                ranks=np.array([q["placement"] for q in rows])
                block[a]=np.column_stack((-ranks,ranks==1,ranks<=4,ranks==8))
                for row in rows:
                    paid=[u for u in row["upgrades"] if u["price"]>0]
                    after=row["actions"][paid[0]["decision"]+1:] if paid else []
                    updates=dict(games=1,rank_sum=row["placement"],first=int(row["placement"]==1),
                         top4=int(row["placement"]<=4),eighth=int(row["placement"]==8),paid_games=bool(paid),
                         payments=len(paid),free=len(row["upgrades"])-len(paid),
                         paid_later_buy_and_play=any(8<=x<16 for x in after) and any(46<=x<196 for x in after),
                         later_end_t_plus_2=bool(paid and any(e["turn"]>=paid[0]["turn"]+2 for e in row["end_turn"])),
                         legal_paid_elsewhere=row["paid_declined"])
                    totals[a].update(updates)
                    if not row["sources"]:raise ValueError("Missing source association")
                    for turn,seat,source in row["sources"]:
                        if draws.setdefault((row["native_seed"],turn,seat),source)!=source:raise ValueError("Source pairing differs")
            if seen.intersection(ids):raise ValueError("Origin duplicated across panels")
            seen.update(ids);blocks.append((name,block))
    freeze(OUT/"inputs.json",dict(driver=digest(Path(__file__)),panels=manifest,
        scope="Every completed 256-start ordinary training-field evaluation with both original parents and unmodified Gen24 economic actors deposited under normal at this cutoff; six disjoint panels. Existing 192-origin reused selection field, different sizes or modified field/action policies excluded. Descriptive fixed-bank paired intervals on already exposed development data, not an independent success test."))
    rng=np.random.default_rng(391417);summary={};per={}
    for name,block in blocks:
        ix=rng.integers(32,size=(10000,32))
        pairs={f"{a}_vs_{b}":block[a]-block[b] for a in ACTORS[:2] for b in ACTORS[2:]}
        pairs["equal_seeds"]=(pairs["economic-19001_vs_parent-19001"]+pairs["economic-29003_vs_parent-29003"])/2
        for k,x in pairs.items():
            if k not in summary:summary[k]=[np.zeros(4),np.zeros((10000,4))]
            summary[k][0]+=x.mean(0);summary[k][1]+=x[ix].mean(1)
        per.setdefault(name,[]).append(pairs["equal_seeds"].mean(0))
    estimates={k:dict(point=(v[0]/len(blocks)).tolist(),
        interval=(np.quantile(v[1]/len(blocks),[.025,.975],axis=0).T).tolist()) for k,v in summary.items()}
    freeze(OUT/"results.json",dict(inputs=digest(OUT/"inputs.json"),unique_origins=len(seen),
        columns=["rank_gain","first_fraction","top4_fraction","eighth_fraction"],
        cohort_equal_seed_mean={k:np.mean(v,0).tolist() for k,v in per.items()},
        absolute={k:dict(**v,mean_rank=v["rank_sum"]/v["games"]) for k,v in totals.items()},paired=estimates))
    print(len(seen),estimates["equal_seeds"],flush=True)


if __name__=="__main__":main()
