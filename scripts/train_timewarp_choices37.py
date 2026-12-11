"""Fit the first purchase in each Timewarp visit using all legal choices and paired native terminals."""
from pathlib import Path
import time
from unittest.mock import patch

import train_anchored_recruit37 as base
import train_investment_gate37 as gate

np,torch,c,L,mix,store=base.np,base.torch,base.c,gate.L,base.mix,base.store
OUT=mix.research.OUT/"timewarp-choice-v1"
BASE={19001:981_000_000,29003:991_000_000}
CHECK=(12,36,96)
GAMES,FUTURES=16,2


def menu(f,ids,logits,prior):
    actions=np.flatnonzero(np.isfinite(logits))
    if not len(actions) or np.any((actions<L.A_CHOOSE)|(actions>=L.A_PLAY)):
        raise ValueError("Non-choice action in an open Timewarp menu")
    slots=actions-L.A_CHOOSE
    items=f[slice(*L.F["choice"])].reshape(-1,L.ITEM_F)[slots]
    keys=ids[slice(*L.C["choice"])][slots]
    board=ids[slice(*L.C["board"])]
    if not items[:,0].all():
        raise ValueError("Legal Timewarp option missing from public candidates")
    minions=items[:,1]
    cost=items[:,2]*5
    stage=round(f[0]*20)==9
    body=np.log1p(np.maximum(0,10*items[:,10:12]))
    mates=prior.pair[prior.compact[keys,None],prior.compact[board][None,:]].max(1)
    donor=logits[actions].argmax()
    y=np.column_stack((minions,keys==0,cost,body,items[:,13],prior.growth[keys],prior.frequency[keys],mates,
                       np.clip((logits[actions]-logits[actions].max()),-6,0),cost*f[41],
                       minions*(board!=0).mean(),minions*f[10],cost*(f[5]+.5*f[6]),cost*stage,
                       (keys==0)*stage,minions*stage))
    return actions,keys,np.clip(y,-8,8),int(donor)


def scores(record,model):
    x=np.asarray(record["x"])
    return x @ np.asarray(model["numeric"]) + np.array([model["cards"].get(str(k),0.) for k in record["cards"]])


def pick(record,model):
    initial=record["donor"]
    if model is None:
        return initial
    value=scores(record,model)
    best=int(value.argmax())
    return best if value[best]-value[initial]>.08 else initial


class Rule:
    def __init__(self,prior,weights,fit,n):
        self.prior,self.weights,self.fit=prior,weights,fit
        self.seen=np.full(n,-1)
        self.calls=np.zeros(n,int)
        self.changed=np.zeros(n,int)

    def decide(self,f,ids,logits,lanes,*,details=False):
        out=self.prior.project(f,ids,logits,np.broadcast_to(self.weights,(len(f),len(self.weights))))
        turns=np.rint(20*f[:,0]).astype(int)
        take=(f[:,L.F["pending"][0]+8]>0)&np.isin(turns,[6,9])&(self.seen[lanes]!=turns)
        records={}
        for j in np.flatnonzero(take):
            lane=lanes[j]
            self.seen[lane]=turns[j]
            a,keys,x,donor=menu(f[j],ids[j],out[j],self.prior)
            row=dict(actions=a.tolist(),cards=keys.tolist(),x=x.tolist(),donor=donor)
            selected=pick(row,self.fit)
            self.calls[lane]+=1
            if selected!=donor:
                self.changed[lane]+=1
                out[j,a[selected]]=out[j].max()+1
            if details:
                records[j]=row
        return out,records

    def __call__(self,f,ids,logits,lanes):
        return self.decide(f,ids,logits,lanes)[0]


def capture(engine,bank,net,rule,key,n):
    env=gate.fnd.env_at(engine,n,key)
    seats=c.MappedSeats(env,bank,list(range(n)),[key]*n)
    filt=c.action_filter(net,env.n_slots)
    turns=np.random.default_rng(key).permutation([6,9]*(n//2))
    roots=[]
    live=np.ones(n,bool)
    for _ in range(4000):
        obs,own,act=c.observation(env,seats,live)
        if len(own):
            f,lanes=obs["features"][own],own//8
            _,z=c.policy_scores(net,obs,own,filt)
            logits,menus=rule.decide(f,obs["cards"][own],z,lanes,details=True)
            chosen=logits.argmax(1)
            for j,row in menus.items():
                lane=int(lanes[j])
                turn=round(20*float(f[j,0]))
                if turn==turns[lane]:
                    if len(row["actions"])>=2:
                        seal=c.seal_lane(env,lane,filt,seats)
                        roots.append((seal,dict(**row,turn=turn,lane=lane,native=seal["native"]["game"]["seed"],
                                                root=c.lane_hash(seal))))
                    live[lane]=False
            idx=live[lanes]
            act[own[idx]]=chosen[idx]
            filt.record(own[idx],chosen[idx])
        if live.any():
            c.step(env,live,act,obs)
        if not live.any():
            break
    if live.any() or len({r["native"] for _,r in roots})!=len(roots):
        raise ValueError("Incomplete or duplicated first-visit root")
    return roots


def contrasts(engine,bank,net,prior,weights,fit,key,roots):
    if not roots:
        return []
    specs=[(i,k,action) for i,(_,r) in enumerate(roots) for k in range(FUTURES) for action in r["actions"]]
    n=len(specs)
    env=gate.fnd.env_at(engine,n,key+1000)
    futures=[gate.fnd.keyed("timewarp-choice-future",key,roots[i][1]["lane"],k) for i,k,_ in specs]
    seats=c.MappedSeats(env,bank,[roots[i][0]["logical_hall"] for i,_,_ in specs],futures)
    filt=c.action_filter(net,env.n_slots)
    hashes={}
    for lane,(i,k,_) in enumerate(specs):
        seal=roots[i][0]
        game={**seal["native"]["game"],"rng":{"s":[gate.fnd.keyed("timewarp-choice-native",futures[lane],j) for j in range(4)]}}
        fork={**seal,"native":{**seal["native"],"game":game},"sampler_seed":futures[lane]}
        digest=gate.fnd.fork.install(env,lane,fork,seats,filt)
        if hashes.setdefault((i,k),digest)!=digest:
            raise ValueError("Menu choices received different starting states or futures")
    if len(set(hashes.values()))!=len(roots)*FUTURES:
        raise ValueError("Reused root/future")
    rule=Rule(prior,weights,fit,n)
    live,first=np.ones(n,bool),np.ones(n,bool)
    ranks=np.zeros(n,int)
    for _ in range(4000):
        obs,own,act=c.observation(env,seats,live)
        if len(own):
            f,lanes=obs["features"][own],own//8
            mask,logits=c.policy_scores(net,obs,own,filt)
            out,menus=rule.decide(f,obs["cards"][own],logits,lanes,details=bool(first[lanes].any()))
            chosen=out.argmax(1)
            for j in np.flatnonzero(first[lanes]):
                lane=lanes[j]
                i,k,a=specs[lane]
                r=roots[i][1]
                if (j not in menus or any(menus[j][w]!=r[w] for w in ("actions","cards","donor","x"))
                        or not mask[j,a]):
                    raise ValueError("Restored public Timewarp menu or action support changed")
                chosen[j]=a
            first[lanes]=False
            act[own]=chosen
            filt.record(own,chosen)
        finished,info=c.step(env,live,act,obs)
        ranks[finished]=info["placement"][finished*8]
        if not live.any():
            break
    if live.any() or first.any() or np.any(ranks<1):
        raise ValueError("Incomplete Timewarp suffixes")
    result=[dict(**r,ranks=[[] for a in r["actions"]],futures=[hashes[i,k] for k in range(FUTURES)]) for i,(_,r) in enumerate(roots)]
    for (i,k,a),rank in zip(specs,ranks,strict=True):
        result[i]["ranks"][result[i]["actions"].index(a)].append(int(rank))
    return result


def fit_model(blocks,previous):
    train=[r for b in blocks if b["block"]%5 for r in b["rows"]]
    held=[r for b in blocks if not b["block"]%5 for r in b["rows"]]
    keys=sorted({k for r in train for k in r["cards"]})
    lookup={k:i for i,k in enumerate(keys)}
    width=len(train[0]["x"][0])
    design,targets=[],[]
    for row in train:
        n=len(row["cards"])
        indicator=np.zeros((n,len(keys)))
        indicator[np.arange(n),[lookup[k] for k in row["cards"]]]=1
        x=np.column_stack([row["x"],indicator])
        y=-np.asarray(row["ranks"]).mean(1)
        design.append((x-x.mean(0))/np.sqrt(n))
        targets.append((y-y.mean())/np.sqrt(n))
    x,y=np.concatenate(design),np.concatenate(targets)
    regularizer=np.diag(np.r_[np.full(width,8.),np.full(len(keys),3.)])
    w=np.linalg.solve(x.T@x+regularizer,x.T@y)
    candidate=dict(numeric=w[:width].tolist(),cards={str(k):float(v) for k,v in zip(keys,w[width:],strict=True)})
    gain=[]
    switches=0
    for r in held:
        a,b=pick(r,previous),pick(r,candidate)
        switches+=int(a!=b)
        marks=np.mean(r["ranks"],axis=1)
        gain.append(marks[a]-marks[b])
    passed=switches>=6 and np.mean(gain)>0
    return dict(fit=candidate if passed else previous,proposed=candidate,retained_new=bool(passed),
                train_roots=len(train),held_roots=len(held),held_switches=switches,held_gain=float(np.mean(gain)))


def evaluate(engine,bank,net,prior,weights,fit,s,b):
    dest=OUT/"dev"/f"{b}-{s}"
    if (dest/"metrics.json").exists():
        return True
    rows=[]
    for key in mix.DEV_BLOCKS:
        if (mix.research.RUN/"pause.requested").exists():
            return False
        f=dest/f"{key}.json.gz"
        if not f.exists():
            if fit is None:
                rr=c.read_gz(base.donor.INITIAL/f"{key}.json.gz")
                for r in rr:
                    r["changed_visits"]=0
            else:
                rule=Rule(prior,weights,fit,32)
                *_,rr=mix.games.rollout(engine,bank,net,key,32,rule,trace=True)
                for r,changed in zip(rr,rule.changed,strict=True):
                    r["changed_visits"]=int(changed)
            c.gzip_write(f,rr)
        rows.extend(c.read_gz(f))
    metrics=base.dev.score(rows)
    metrics.update(learned_candidate=fit is not None,changed_visits=sum(r["changed_visits"] for r in rows),vs_parent={})
    for other,path in [(f"parent-{j}",mix.OUT/"dev"/f"parent-{j}") for j in BASE]+[("donor",base.donor.INITIAL)]:
        rs=sum((c.read_gz(path/f"{k}.json.gz") for k in mix.DEV_BLOCKS),[])
        if [r["native_seed"] for r in rs]!=[r["native_seed"] for r in rows]:
            raise ValueError("Mismatched development games")
        d=np.asarray([v["placement"]-u["placement"] for v,u in zip(rs,rows,strict=True)])
        interval=np.quantile(np.random.default_rng(9821201).choice(d,(10000,len(d))).mean(1),[.025,.975])
        metrics["vs_parent"][other]=dict(gain=float(d.mean()),fixed_bank_95=interval.tolist())
    store.freeze(dest/"metrics.json",metrics)
    return True


def main(smoke):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.23)
        engine,bank,catalog,parents,ref=base.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=mix.fields(bank,raw)
        prior=base.donor.war.Composition(catalog,raw)
        head=mix.read(base.donor.HEAD)
        base.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda")
        weights=mix.read(base.donor.ANCHOR)["weights"]
        def block(key,field,fit,n):
            roots=capture(engine,field,net,Rule(prior,weights,fit,n),key,n)
            return contrasts(engine,field,net,prior,weights,fit,key,roots)
        store.freeze(OUT/"protocol.json",dict(seeds=BASE,check=CHECK,cohort=GAMES,futures=FUTURES,head=head,
            composition=base.train.sha(base.donor.ANCHOR),native=engine.build_info()["source_hash"],
            sources=ref["replay_banks"]["warmstart"],groups=groups,parents={s:h for s,(_,h) in parents.items()},
            code={p.name:base.train.sha(p) for p in [Path(__file__),Path(base.donor.war.__file__),Path(mix.games.__file__)]},
            policy="At the first legal choice of the public Timewarp visit on T6 and T9 only, score each visible option including leave. All later choices within a visit and all ordinary recruitment including paid investment use the unmodified composed donor. No simulation during deployment.",
            acquire="Assign half of each independent hall cohort to T6 and half T9, enroll all first visit menus with >=2 legal options, keep missed targets. Enumerate every actual legal first choice across two fresh matched futures and finish all games under the incumbent, including the next visit.",
            learning="Fit equal-root centered terminal rank contrasts over ALL legal alternatives by ridge, numeric penalty 8 and shared card-ID penalty 3. Use prior donor at decision unless predicted improvement exceeds .08. Within each fixed-incumbent stage train on blocks not divisible by five. Keep new policy only on positive held-root return over previous policy and >=6 changed held-root decisions. Retain every proposed fit and all outcomes.",
            development="192 normal seven-seat recorded games, both genuinely changed policies with paid upgrades and own-parent rank improvement, mean >=.10 before 40-source development. Compare identical common donor, both original parents and raw rank. No isolated menu performance determines promotion."))
        if smoke:
            key=977_000_000
            rows=block(key,bank,None,4)
            if {r["turn"] for r in rows}!={6,9} or not all(len(v)==FUTURES for r in rows for v in r["ranks"]):
                raise ValueError("Native fixture did not cover both visits with complete paired options")
            store.freeze(OUT/"native-smoke.json",dict(source="engineering; all legal first choices",rows=rows))
            return
        for b in range(1,CHECK[-1]+1):
            prev=max((j for j in CHECK if j<b),default=0)
            for s in BASE:
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                d=OUT/str(s)
                old=mix.read(d/f"fit-{prev:03d}.json")["fit"] if prev else None
                f=d/f"block-{b:03d}.json.gz"
                if not f.exists():
                    key=BASE[s]+10000*b
                    idx=0 if b%2 else 1+(b//2-1)%6
                    tic=time.monotonic()
                    rows=block(key,pools[idx][0],old,GAMES)
                    total=sum(len(r["actions"])*FUTURES for r in rows)
                    c.gzip_write(f,dict(block=b,field=idx,key=key,missed=GAMES-len(rows),terminals=total,
                                        previous=prev,rows=rows,seconds=time.monotonic()-tic))
                    print(s,b,"menus",len(rows),"complete terminal branches",total,flush=True)
                if b in CHECK:
                    fit=d/f"fit-{b:03d}.json"
                    if not fit.exists():
                        store.freeze(fit,fit_model([c.read_gz(d/f"block-{i:03d}.json.gz") for i in range(prev+1,b+1)],old))
                    if not evaluate(engine,bank,net,prior,weights,mix.read(fit)["fit"],s,b):
                        return
        store.freeze(OUT/"completed.json",dict(seeds=BASE,blocks=CHECK[-1]))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
