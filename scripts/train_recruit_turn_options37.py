"""Fit a public-state policy for joint investment and full-turn recruitment options."""
from pathlib import Path
import time

import train_investment_gate37 as inv
import train_warband_value37 as expert
from diagnose_operating_components37 import ExistingSupport

np,torch,dev,c,L,store=inv.np,inv.torch,inv.dev,inv.c,inv.L,inv.store
OUT=dev.research.OUT/"turn-options-v1"
DESIGN=inv.read(OUT/"design.json")
SEEDS={int(s):n for s,n in DESIGN["seeds"].items()}
CHECK=tuple(DESIGN["milestones"])
DEV=tuple(1_363_000_000+64*i for i in range(6))
N,K=16,3


def feature_rows(f,cards,prior):
    ids=lambda zone:cards[:,slice(*L.C[zone])]
    b,h,s=(ids(z) for z in ("board","hand","shop"))
    shop=f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
    offered=shop[:,:,1]>0
    mates=prior.pair[prior.compact[s][:,:,None],prior.compact[b][:,None,:]].max(axis=2)
    present=b!=0
    count=np.maximum(1,present.sum(1))
    additional=np.column_stack([(prior.growth[b]*present).sum(1)/count,(prior.frequency[b]*present).sum(1)/count,
        np.where(offered,prior.frequency[s],-2).max(1),np.where(offered,mates,0).max(1),
        (prior.growth[h]*(h!=0)).sum(1)/L.N_HAND])
    return np.column_stack((inv.features(f,cards),additional))


def estimated(params,x):
    if not len(x):
        return np.empty(0)
    z=np.column_stack((np.ones(len(x)),np.clip((x-np.asarray(params["mean"]))/params["scale"],-4,4)))
    est=z@params["weights"]
    se=np.sqrt(np.maximum(0,np.sum((z@params["cov"])*z,axis=1)))
    return est-.5*se


def option_fit(rows,option):
    samples=[dict(feature=r["feature"],hold_rank=r["rank"][0],up_rank=r["rank"][option])
             for r in rows if r["rank"][option] is not None]
    return inv.fit(samples) if len(samples)>=8 else None


def fit(blocks):
    all_rows=sum((b["rows"] for b in blocks),[])
    models=[]
    for option in (1,2,3):
        held_gain=[]
        for fold in range(3):
            fit_rows=sum((b["rows"] for i,b in enumerate(blocks) if i%3!=fold),[])
            test_rows=[r for i,b in enumerate(blocks) if i%3==fold for r in b["rows"] if r["rank"][option] is not None]
            predictor=option_fit(fit_rows,option)
            if predictor is None or not test_rows:
                continue
            use=estimated(predictor,np.array([r["feature"] for r in test_rows]))>.10
            for r,keep in zip(test_rows,use,strict=True):
                if keep:
                    held_gain.append(float(np.mean(np.array(r["rank"][0])-r["rank"][option])))
        full=option_fit(all_rows,option)
        avg=float(np.mean(held_gain)) if held_gain else None
        models.append(dict(enabled=bool(full is not None and len(held_gain)>=24 and avg>0),fit=full,
                           out_of_fold_proposed=len(held_gain),out_of_fold_mean_gain=avg))
    return dict(models=models,roots=len(all_rows))


def choose(x,can_upgrade,policy):
    scores=np.full((len(x),4),-np.inf)
    scores[:,0]=.10
    if policy is not None:
        for option,item in enumerate(policy["models"],1):
            if item["enabled"]:
                scores[:,option]=estimated(item["fit"],x)
        scores[~can_upgrade,2:]=-np.inf
    return scores.argmax(1)


def ordinary(f):
    return (f[:,0]>0)&(f[:,L.F["pending"][0]]>0)


class Controller:
    def __init__(self,n,models,policy,exploration=None,rng=None,keep=False):
        self.backbone,self.weights,self.prior=models
        self.policy=policy
        self.chosen_turn=np.full(n,-1)
        self.option=np.zeros(n,np.int8)
        self.exploration=exploration
        self.rng=rng
        self.history=[[] for _ in range(n)] if keep else None

    def __call__(self,f,cards,parent_scores,lanes,forced=None):
        turn=np.rint(f[:,0]*20).astype(int)
        active=self.chosen_turn[lanes]==turn
        if np.any(np.isfinite(parent_scores[:,L.A_UPGRADE])&(np.isfinite(parent_scores).sum(1)==1)):
            raise ValueError("A unique legal upgrade cannot be credited as discretionary")
        fresh=ordinary(f)&~active
        options=np.where(active,self.option[lanes],0)
        if fresh.any():
            legal_up=np.isfinite(parent_scores[fresh,L.A_UPGRADE])
            pick=choose(feature_rows(f[fresh],cards[fresh],self.prior),legal_up,self.policy)
            if self.exploration is not None:
                styles=self.exploration[lanes[fresh]]
                random_ops=self.rng.integers(0,2,len(pick))
                random_pay=(self.rng.random(len(pick))<.40)&legal_up
                pick=np.where(styles==0,0,np.where(styles==2,random_ops+2*random_pay,pick))
            if forced is not None:
                if np.any((forced>=0)&~fresh):
                    raise ValueError("Selected root does not begin an ordinary recruit")
                given=forced[fresh]
                pick=np.where(given>=0,given,pick)
            if np.any((pick>=2)&~legal_up):
                raise ValueError("Policy selected an unaffordable investment")
            self.chosen_turn[lanes[fresh]]=turn[fresh]
            self.option[lanes[fresh]]=pick
            options[fresh]=pick
            if self.history is not None:
                for j,k in enumerate(np.flatnonzero(fresh)):
                    self.history[lanes[k]].append(dict(turn=int(turn[k]),option=int(pick[j]),can_upgrade=bool(legal_up[j]),
                        fee=int(round(10*float(f[k,11]))),gold=int(round(10*float(f[k,7]))),tier=int(round(6*float(f[k,10])))))
        elif forced is not None and np.any(forced>=0):
            raise ValueError("Missing root opportunity")
        alt=options%2==1
        scores=parent_scores.copy()
        if alt.any():
            mask=np.isfinite(scores[alt])
            obs=dict(features=f[alt],cards=cards[alt],action_mask=mask)
            _,other=c.policy_scores(self.backbone,obs,np.arange(int(alt.sum())),ExistingSupport())
            scores[alt]=self.prior.project(obs["features"],obs["cards"],other,
                     np.broadcast_to(self.weights,(len(other),len(self.weights))))
        return inv.select(scores,fresh&(options>=2))


def capture(engine,bank,parent,models,policy,key):
    env=inv.fnd.env_at(engine,N,key)
    seats=c.MappedSeats(env,bank,list(range(N)),[key]*N)
    filt=c.action_filter(parent,env.n_slots)
    rng=np.random.default_rng(key)
    targets=rng.permutation(np.tile([2,3,4,5,6,7,8,10],2))
    styles=rng.permutation(np.arange(N)%3)
    router=Controller(N,models,policy,styles,rng)
    live=np.ones(N,bool)
    roots=[]
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            f,cards,lanes=obs["features"][own],obs["cards"][own],own//8
            _,scores=c.policy_scores(parent,obs,own,filt)
            turns=np.rint(20*f[:,0]).astype(int)
            take=ordinary(f)&(turns==targets[lanes])
            stop=take|(turns>targets[lanes])
            for j in np.flatnonzero(take):
                lane=int(lanes[j])
                state=c.seal_lane(env,lane,filt,seats)
                roots.append((state,dict(lane=lane,turn=int(turns[j]),tier=int(round(6*float(f[j,10]))),
                        seed=state["native"]["game"]["seed"],source_hash=c.lane_hash(state),style=int(styles[lane]),
                        can_upgrade=bool(np.isfinite(scores[j,L.A_UPGRADE])),fee=int(round(10*float(f[j,11]))),
                        feature=feature_rows(f[j:j+1],cards[j:j+1],models[2])[0].tolist())))
            live[lanes[stop]]=False
            if (~stop).any():
                ids=own[~stop]
                acts[ids]=router(f[~stop],cards[~stop],scores[~stop],lanes[~stop]).argmax(1)
                filt.record(ids,acts[ids])
        if not live.any():
            break
        c.step(env,live,acts,obs)
    if not roots or len({r["seed"] for _,r in roots})!=len(roots):
        raise ValueError("Missing or repeated option training root")
    return roots


def continue_roots(engine,bank,parent,models,policy,key,roots):
    specs=[(i,k,opt) for i,(_,r) in enumerate(roots) for k in range(K) for opt in range(4 if r["can_upgrade"] else 2)]
    n=len(specs)
    env=inv.fnd.env_at(engine,n,key+1000)
    keys=[inv.fnd.keyed("turn-options-future",key,roots[i][1]["lane"],k) for i,k,_ in specs]
    seats=c.MappedSeats(env,bank,[roots[i][0]["logical_hall"] for i,_,_ in specs],keys)
    filt=c.action_filter(parent,env.n_slots)
    hashes={}
    for lane,((i,k,opt),future) in enumerate(zip(specs,keys,strict=True)):
        base=roots[i][0]
        native=dict(base["native"])
        native["game"]={**native["game"],"rng":{"s":[inv.fnd.keyed("turn-options-native",future,j) for j in range(4)]}}
        seal={**base,"native":native,"sampler_seed":future}
        digest=inv.fnd.fork.install(env,lane,seal,seats,filt)
        if hashes.setdefault((i,k),digest)!=digest:
            raise ValueError("Option arms disagree on root/future")
    router=Controller(n,models,policy)
    live=np.ones(n,bool)
    first=np.ones(n,bool)
    future_option=np.asarray([opt for _,_,opt in specs])
    ranks=np.zeros(n,int)
    prefixes=[[] for _ in specs]
    root_turn=np.array([roots[i][1]["turn"] for i,_,_ in specs])
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            f,cards,lanes=obs["features"][own],obs["cards"][own],own//8
            _,scores=c.policy_scores(parent,obs,own,filt)
            enrolled=first[lanes]
            if enrolled.any():
                originals=np.array([roots[specs[i][0]][1]["feature"] for i in lanes[enrolled]])
                if not np.array_equal(feature_rows(f[enrolled],cards[enrolled],models[2]),originals):
                    raise ValueError("Turn option's public root changed")
            forced=np.where(enrolled,future_option[lanes],-1)
            a=router(f,cards,scores,lanes,forced).argmax(1)
            for j in np.flatnonzero(np.rint(20*f[:,0]).astype(int)==root_turn[lanes]):
                prefixes[lanes[j]].append(int(a[j]))
            if not np.array_equal(a[enrolled]==L.A_UPGRADE,forced[enrolled]>=2):
                raise ValueError("Wrong investment actually executed")
            first[lanes]=False
            acts[own]=a
            filt.record(own,a)
        finished,info=c.step(env,live,acts,obs)
        ranks[finished]=info["placement"][finished*8]
        if not live.any():
            break
    if first.any() or not ((ranks>=1)&(ranks<=8)).all():
        raise ValueError("Incomplete turn option terminal")
    output=[dict(**r,rank=[[],[],[],[]] if r["can_upgrade"] else [[],[],None,None],prefix=[[],[],[],[]],
                 futures=[hashes[i,k] for k in range(K)]) for i,(_,r) in enumerate(roots)]
    for (i,k,opt),rank,prefix in zip(specs,ranks,prefixes,strict=True):
        output[i]["rank"][opt].append(int(rank))
        output[i]["prefix"][opt].append(prefix)
    for row in output:
        for base in ([0,2] if row["can_upgrade"] else [0]):
            for k in range(K):
                if row["prefix"][base][k]==row["prefix"][base+1][k] and row["rank"][base][k]!=row["rank"][base+1][k]:
                    raise ValueError("Unchanged complete recruit actions gave different matched-future terminals")
    return output,n


def evaluate(engine,bank,parent,models,policy,s,tag):
    path=OUT/"dev"/f"{tag}-{s}"
    if (path/"metrics.json").exists():
        return True
    rows=[]
    for key in DEV:
        if (dev.research.RUN/"pause.requested").exists():
            return False
        p=path/f"{key}.json.gz"
        if not p.exists():
            router=Controller(32,models,policy,keep=True) if policy is not None else None
            _,_,v=inv.games.rollout(engine,bank,parent,key,32,router,trace=True)
            if router is not None:
                for row,choices in zip(v,router.history,strict=True):
                    row["turn_options"]=choices
            c.gzip_write(p,v)
        rows.extend(c.read_gz(p))
    stats=dev.score(rows)
    if policy is not None:
        stats["vs_parent"]={}
        for other in SEEDS:
            baseline=sum((c.read_gz(OUT/"dev"/f"parent-{other}"/f"{k}.json.gz") for k in DEV),[])
            if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in baseline]:
                raise ValueError("Unpaired option development games")
            d=np.array([b["placement"]-a["placement"] for a,b in zip(rows,baseline,strict=True)])
            ci=np.quantile(np.random.default_rng(1363600000).choice(d,(10000,len(d))).mean(1),[.025,.975])
            stats["vs_parent"][f"parent-{other}"]=dict(gain=float(d.mean()),fixed_bank_95=ci.tolist())
    store.freeze(path/"metrics.json",stats)
    print(s,tag,"development",stats["rank"],"paid",stats["paid_games"],flush=True)
    return True


def main():
    if not (expert.OUT/"completed.json").exists():
        raise ValueError("Both preselected generation 48 experts must be signed first")
    with dev.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=inv.train.field.inputs()
        raw=inv.read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=inv.fields.fields(bank,raw)
        prior=expert.Composition(catalog,raw)
        weights={s:inv.read(dev.OUT.parent/f"weight-{s}-50000.json") for s in SEEDS}
        ep={s:expert.OUT/str(s)/"gen-048.json" for s in SEEDS}
        modules=[Path(__file__),Path(inv.__file__),Path(expert.__file__),Path(inv.games.__file__)]
        store.freeze(OUT/"protocol.json",dict(design_sha=inv.train.sha(OUT/"design.json"),modules={p.name:inv.train.sha(p) for p in modules},
              bank=ref["replay_banks"]["warmstart"],native=engine.build_info()["source_hash"],source_groups=groups,
              weights=weights,parents={s:h for s,(_,h) in parents.items()},composition={s:inv.train.sha(p) for s,p in ep.items()}))
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.30)
        nets={}
        for s,(p,digest) in parents.items():
            w=weights[s]
            inv.train.old.expect_sha(Path(w["path"]),w["sha256"])
            nets[s]=c.load_policy(p,"cuda"),(c.load_policy(w["path"],"cuda"),np.asarray(inv.read(ep[s])["weights"]),prior)
            if not evaluate(engine,bank,*nets[s],None,s,"parent"):
                return
        for block in range(1,CHECK[-1]+1):
            previous=max((g for g in CHECK if g<block),default=0)
            for s,(parent,models) in nets.items():
                if (dev.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder=OUT/str(s)
                prior_policy=inv.read(folder/f"policy-{previous:03d}.json") if previous else None
                dest=folder/f"block-{block:03d}.json.gz"
                if not dest.exists():
                    key=SEEDS[s]+block*10000
                    idx=0 if block%2 else 1+(block//2-1)%6
                    pool=pools[idx][0]
                    tic=time.monotonic()
                    roots=capture(engine,pool,parent,models,prior_policy,key)
                    rows,n=continue_roots(engine,pool,parent,models,prior_policy,key,roots)
                    c.gzip_write(dest,dict(block=block,start=key,previous=previous,field=idx,candidates=N,
                       missed=N-len(roots),terminals=n,seconds=time.monotonic()-tic,rows=rows))
                    print(s,block,"roots",len(rows),"terminals",n,flush=True)
                if block in CHECK:
                    receipt=folder/f"policy-{block:03d}.json"
                    if not receipt.exists():
                        store.freeze(receipt,fit([c.read_gz(folder/f"block-{j:03d}.json.gz") for j in range(previous+1,block+1)]))
                    if not evaluate(engine,bank,parent,models,inv.read(receipt),s,block):
                        return
        store.freeze(OUT/"completed.json",dict(blocks=CHECK[-1],seeds=list(SEEDS)))


if __name__=="__main__":
    main()
