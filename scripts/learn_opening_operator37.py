"""Fit seed-specific public opening strategy selection to matched observed complete policy returns."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from curriculum37_rules import full_rules
from train_public_warband_strength37 import BASE, digest, freeze

OUT=BASE/"opening-operator-library-v1"
BLOCKS=tuple(1_442_000_000+64*i for i in range(6))
# Most recent completed, source-logged treatment from each prespecified mechanism.
EXPERTS={
    "economic":"recorded-close-v1/matched-field/original/economic-{s}",
    "stages":"economic-stages-v1/dev/60-{s}",
    "hand":"hand-cycle-v1/dev/36-{s}",
    "effects":"effect-guided-operations-v1/dev/{s}-context",
    "standings":"public-standing-ppo-v1/dev-032/{s}-standings",
    "memory":"round-memory-ppo-v1/dev-096/{s}-recurrent",
}
PARENT="recorded-close-v1/matched-field/original/parent-{s}"
FOLDS=tuple(range(6))
ROLE_NAMES=list(EXPERTS)


def context(engine,key):
    env=engine.BatchEnv(32,seed=key,controlled=tuple(range(8)),config=full_rules(),threads=1)
    obs=env.observe();rows=[]
    for i in range(32):
        slot=i*8
        if not obs["ready"][slot] or not obs["features"][slot,1]:raise ValueError("Not the opening learner decision")
        race=np.rint(obs["features"][slot,42:53]).astype(int)
        ids=obs["cards"][slot,44:60]
        offered=ids[obs["action_mask"][slot,30:46]]
        # The separate restore capsule checks only the public information already serialized by observe().
        g=json.loads(env.save(i))["game"]
        if int(race@(1<<np.arange(11)))!=g["lobby_races"] or offered.tolist()!=[
                1+h for h in g["players"][0]["pending"][-1]["HeroSelect"]["options"]]:
            raise ValueError("Opening context is not the legal public menu")
        rows.append(dict(native=g["seed"],tribes=race.tolist(),menu=sorted(offered.tolist())))
    return rows


def lookup(seed,contexts,manifest):
    rank=[];paid=[];source_rows=0
    for i,key in enumerate(BLOCKS):
        draws={};block=[];operations=[];identical={}
        for k,path in {**EXPERTS,"parent":PARENT}.items():
            rel=f"{path.format(s=seed)}/{key}.json.gz";src=BASE/rel
            if digest(src)!=manifest[rel]:raise ValueError("Unregistered roster tape")
            rows=json.loads(gzip.decompress(src.read_bytes()))
            if [g["native_seed"] for g in rows]!=[v["native"] for v in contexts[i]]:raise ValueError("Origin order changed")
            op=[]
            for g in rows:
                if not g["sources"] or g["placement"] not in range(1,9):raise ValueError("Incomplete sourced game")
                for t,seat,source in g["sources"]:
                    h=(g["native_seed"],t,seat)
                    if draws.setdefault(h,source)!=source:raise ValueError("Compared incomparable source draws")
                    source_rows+=1
                signature=(g["native_seed"],tuple(g["actions"]))
                if identical.setdefault(signature,g["placement"])!=g["placement"]:raise ValueError("Identical routes disagreed")
                payment=next((u for u in g["upgrades"] if u["price"]>0),None)
                later=g["actions"][payment["decision"]+1:] if payment else []
                op.append(any(8<=a<16 for a in later) and any(46<=a<196 for a in later))
            block.append([g["placement"] for g in rows]);operations.append(op)
        rank.append(np.array(block).T);paid.append(np.array(operations).T)
    return np.concatenate(rank),np.concatenate(paid),source_rows


def design(train,test):
    heroes=sorted({h for row in train for h in row["menu"]})
    def encode(items):
        return np.array([g["tribes"]+[int(h in g["menu"]) for h in heroes] for g in items],float)
    return encode(train),encode(test),heroes


def fit(train,test,y):
    x,z,vocab=design(train,test)
    center=x.mean(0);x-=center;z-=center
    target=y-y[:,:1];intercept=target.mean(0)
    w=np.linalg.solve(x.T@x+16*np.eye(x.shape[1]),x.T@(target-intercept))
    predictions=z@w+intercept
    return predictions.argmax(1),int(intercept.argmax()),dict(
        vocabulary=vocab,center=center.tolist(),weights=w.tolist(),intercept=intercept.tolist())


def score(rank):
    return dict(mean=float(rank.mean()),first=int((rank==1).sum()),top4=int((rank<=4).sum()),eighth=int((rank==8).sum()))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    manifest={f"{path.format(s=s)}/{key}.json.gz":digest(BASE/path.format(s=s)/f"{key}.json.gz")
              for s in (19001,29003) for path in (*EXPERTS.values(),PARENT) for key in BLOCKS}
    freeze(OUT/"protocol.json",dict(driver=digest(Path(__file__)),keys=BLOCKS,experts=EXPERTS,parent=PARENT,
        inputs=manifest,fit="Previously exposed 192 training-library normal roots. Group the six matched blocks into six leave-one-entire-block-out folds. Fit each seed separately. Choose the entire remaining frozen operating policy once at hero select. Ridge penalty 16 on public lobby race bits and unordered offered hero identities only, centered within fit; training-only vocabulary. Predict each policy's terminal utility difference against own Gen24, -rank+2.1*first. Control is the constant highest average utility arm fit on exactly the same five blocks. Ties use the first declared policy. No changes to hero or paid upgrade rules. Parent is an evaluation comparator, not a selectable policy.",
        gate="Both seed routers strictly beat their own constant, economic and original parent on held-fold mean rank; each has >=1 first and no fewer than constant, >=16 actual paid-and-operated games and >=16 different choices from constant. Mean own-parent gain >=.10. In each seed the complete observed library must also have enough distinct first-place roots to allow at least two percentage points above parent in these exposed starts. This oracle support count is an optimistic descriptive upper bound for selecting one fixed route and cannot be deployed. If gate passes, lock two all-fit selectors and compare on entirely new normal games before any 40-source evaluation. If it fails, do not use the selected policy or optimize on these outcomes. Crossfits reuse this heavily exposed development field; no independent inference from their differences."))
    if mode=="register":return
    site=Path.home()/".local/share/heartstone-37.2/.venv/Lib/site-packages"
    sys.path.insert(0,str(site))
    import taverngym as engine
    if engine.build_info()["source_hash"]!="6c2afe6701810e7c":raise ValueError("Wrong native opening generator")
    opens=[context(engine,key) for key in BLOCKS];items=sum(opens,[])
    if len({r["native"] for r in items})!=192:raise ValueError("Repeated opening")
    freeze(OUT/"public-openings.json",items)
    results={};all_utilities={};accepted=[];gains=[]
    for s in (19001,29003):
        ranks,paid,source_rows=lookup(s,opens,manifest)
        utility=-ranks[:,:-1]+2.1*(ranks[:,:-1]==1)
        choices=np.empty(192,int);controls=np.empty(192,int);folds=[]
        for fold in FOLDS:
            test=np.arange(192)//32==fold;ix=np.flatnonzero(test);tr=np.flatnonzero(~test)
            choices[ix],controls[ix],_=fit([items[j] for j in tr],[items[j] for j in ix],utility[tr])
            folds.append(dict(block=BLOCKS[fold],constant=ROLE_NAMES[controls[ix[0]]],chosen=choices[ix].tolist()))
        rows=np.arange(192);rank=ranks[rows,choices];fixed=ranks[rows,controls]
        delta=fixed-rank;gain=float((ranks[:,-1]-rank).mean());gains.append(gain)
        oracle=(ranks[:,:-1]==1).any(1)
        paid_crown=((ranks[:,:-1]==1)&paid[:,:-1]).any(1)
        net_paid=int(paid[rows,choices].sum())
        headroom=oracle.mean()-(ranks[:,-1]==1).mean()
        accepted.append(bool(delta.mean()>0 and gain>0 and (ranks[:,0]-rank).mean()>0 and
            (rank==1).sum()>=max(1,(fixed==1).sum()) and net_paid>=16 and (choices!=controls).sum()>=16 and headroom>=.02))
        results[s]=dict(folds=folds,origins=len(ranks),checked_source_events=source_rows,
            per_policy={k:score(ranks[:,j]) for j,k in enumerate([*EXPERTS,"parent"])},router=score(rank),
            constant=score(fixed),different_choices=int((choices!=controls).sum()),paid_and_operated=net_paid,
            gain_vs_constant=float(delta.mean()),gain_vs_economic=float((ranks[:,0]-rank).mean()),gain_vs_parent=gain,
            oracle_distinct_firsts=int(oracle.sum()),oracle_paid_operated_firsts=int(paid_crown.sum()),
            oracle_first_headroom=float(headroom),oracle_top4=int((ranks[:,:-1]<=4).any(1).sum()),
            choices={k:int((choices==i).sum()) for i,k in enumerate(EXPERTS)},passes=accepted[-1])
        all_utilities[s]=utility
    passed=bool(all(accepted) and np.mean(gains)>=.10)
    freeze(OUT/"results.json",dict(by_seed=results,qualifies=passed))
    if passed:freeze(OUT/"locked.json",{s:fit(items,items[:1],u)[2] for s,u in all_utilities.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("register","run"))
    main(parser.parse_args().mode)
