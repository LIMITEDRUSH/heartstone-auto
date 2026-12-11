"""Fit public entity values from paired native terminal outcomes at real buy decisions."""
from pathlib import Path
import time

import train_investment_gate37 as inv
import train_warband_value37 as war

np,torch,dev,c,L,store=inv.np,inv.torch,inv.dev,inv.c,inv.L,inv.store
OUT=dev.research.OUT/"shop-target-v1"
BASE={19001:1_301_000_000,29003:1_311_000_000}
N,K=20,3
CHECK=(12,32,64)
read=inv.read


class Offers:
    def __init__(self,model,prior):
        self.prior=prior
        emb=model.card
        with torch.no_grad():
            public=(emb.weight+emb.printed@emb.projection).detach().cpu().numpy()
        projection=np.random.default_rng(13001000).normal(size=(public.shape[1],16))/np.sqrt(public.shape[1])
        self.card=public@projection
        self.card/=np.maximum(self.card.std(axis=0),.001)
        self.card=np.clip(self.card,-4,4)

    def encode(self,f,ids,logits):
        n=len(f)
        shop=f[:,slice(*L.F["shop"])].reshape(n,L.N_SHOP,L.ITEM_F)
        board=f[:,slice(*L.F["board"])].reshape(n,L.N_BOARD,L.MINION_F)
        cid=ids[:,slice(*L.C["shop"])]
        owned=np.concatenate([ids[:,slice(*L.C[z])] for z in ("board","hand")],axis=1)
        dup=((self.prior.normal[cid][:,:,None]==self.prior.normal[owned][:,None,:])&(owned[:,None,:]!=0)).sum(2)
        mates=self.prior.pair[self.prior.compact[cid][:,:,None],self.prior.compact[ids[:,slice(*L.C["board"])]][:,None,:]].max(2)
        buy=logits[:,L.A_BUY:L.A_SELL]
        relative=np.where(np.isfinite(buy),buy,-1.e6)
        relative=np.clip(relative-relative.max(1,keepdims=True),-5,0)
        item=np.clip(shop,-5,5).astype(np.float64)
        features=np.concatenate([item,self.card[cid],self.prior.frequency[cid][:,:,None],
            self.prior.growth[cid][:,:,None],np.minimum(2,dup)[:,:,None],mates[:,:,None],relative[:,:,None]],axis=2)
        # Value interactions distinguish buying the same card on an empty, full, early or late board.
        eco=np.stack([f[:,0],f[:,10],board[:,:,0].mean(1),f[:,7]],axis=1)
        target=np.stack([shop[:,:,1],shop[:,:,2],shop[:,:,13],np.log1p(np.maximum(0,10*(shop[:,:,10]+shop[:,:,11]))),
                         self.prior.growth[cid],mates,dup>=2],axis=2)
        interactions=(target[:,:,:,None]*eco[:,None,None,:]).reshape(n,L.N_SHOP,-1)
        return np.concatenate([features,interactions],axis=2)


def ridge(rows):
    x=np.array([r["other_features"] for r in rows])-np.array([r["chosen_features"] for r in rows])
    y=np.array([np.mean(np.array(r["chosen_ranks"])-r["other_ranks"]) for r in rows])
    scale=np.maximum(.15,np.sqrt((x*x).mean(0)))
    z=np.clip(x/scale,-5,5)
    invmat=np.linalg.inv(z.T@z+np.eye(z.shape[1])*.25*len(rows))
    w=invmat@z.T@y
    err=y-z@w
    cov=invmat@((z.T*err**2)@z)@invmat
    return dict(scale=scale.tolist(),w=w.tolist(),cov=cov.tolist())


class TargetRule:
    def __init__(self,params,encoder):
        self.encoder=encoder
        self.active=params is not None and params["enabled"]
        self.params={k:np.array(v) for k,v in params["fit"].items()} if params else None

    def __call__(self,f,ids,scores,lanes):
        if not self.active:
            return scores
        a=scores.argmax(1)
        available=np.isfinite(scores[:,L.A_BUY:L.A_SELL])
        use=(a>=L.A_BUY)&(a<L.A_SELL)&(available.sum(1)>=2)
        if not use.any():
            return scores
        ix=np.flatnonzero(use)
        encoded=self.encoder.encode(f[ix],ids[ix],scores[ix])
        chosen=encoded[np.arange(len(ix)),a[ix]-L.A_BUY]
        diff=encoded-chosen[:,None,:]
        benefits=lower(self.params,diff)
        benefits[~available[ix]]=-np.inf
        slot=benefits.argmax(1)
        alter=benefits[np.arange(len(ix)),slot]>.10
        result=scores.copy()
        result[ix[alter],L.A_BUY+slot[alter]]=scores[ix[alter]].max(1)+1
        if not np.array_equal((result.argmax(1)>=L.A_BUY)&(result.argmax(1)<L.A_SELL),(a>=L.A_BUY)&(a<L.A_SELL)):
            raise ValueError("Target choice changed when to buy")
        return result


def lower(params,diff):
    z=np.clip(diff/params["scale"],-5,5)
    return z@params["w"]-.5*np.sqrt(np.maximum(0,np.sum((z@params["cov"])*z,axis=-1)))


def estimate(blocks):
    held=[]
    for fold in range(3):
        tr=sum((b["rows"] for i,b in enumerate(blocks) if i%3!=fold),[])
        test=sum((b["rows"] for i,b in enumerate(blocks) if i%3==fold),[])
        params=ridge(tr)
        diff=np.array([r["other_features"] for r in test])-np.array([r["chosen_features"] for r in test])
        selected=lower(params,diff)>.10
        held.extend(float(np.mean(np.array(r["chosen_ranks"])-r["other_ranks"])) for r,on in zip(test,selected,strict=True) if on)
    mean=float(np.mean(held)) if held else None
    all_rows=sum((b["rows"] for b in blocks),[])
    return dict(fit=ridge(all_rows),roots=len(all_rows),enabled=bool(len(held)>=24 and mean>0),
                out_of_fold_proposed=len(held),out_of_fold_mean=mean)


def capture(engine,bank,model,rule,key):
    env=inv.fnd.env_at(engine,N,key)
    seats=c.MappedSeats(env,bank,list(range(N)),[key]*N)
    filt=c.action_filter(model,env.n_slots)
    rng=np.random.default_rng(key)
    targets=rng.permutation(np.tile([2,4,6,8,10],4))
    live=np.ones(N,bool)
    roots=[]
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            f,ids,lanes=obs["features"][own],obs["cards"][own],own//8
            _,scores=c.policy_scores(model,obs,own,filt)
            a=rule(f,ids,scores,lanes).argmax(1)
            buy=(a>=L.A_BUY)&(a<L.A_SELL)
            valid=np.isfinite(scores[:,L.A_BUY:L.A_SELL])
            turns=np.rint(f[:,0]*20).astype(int)
            take=buy&(valid.sum(1)>=2)&(turns>=targets[lanes])&(turns<=targets[lanes]+2)
            stop=take|(turns>targets[lanes]+2)
            for j in np.flatnonzero(take):
                lane=int(lanes[j]); chosen=int(a[j])-L.A_BUY
                options=np.flatnonzero(valid[j])
                other=int(rng.choice(options[options!=chosen]))
                vector=rule.encoder.encode(f[j:j+1],ids[j:j+1],scores[j:j+1])[0]
                state=c.seal_lane(env,lane,filt,seats)
                shop=ids[j,slice(*L.C["shop"])]
                offers=f[j,slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
                roots.append((state,dict(hash=c.lane_hash(state),seed=state["native"]["game"]["seed"],lane=lane,
                       target_turn=int(targets[lane]),turn=int(turns[j]),tier=int(round(6*float(f[j,10]))),
                       available=options.tolist(),offer_ids=shop[options].tolist(),prices=np.rint(5*offers[options,2]).astype(int).tolist(),
                       chosen=chosen,other=other,chosen_features=vector[chosen].tolist(),other_features=vector[other].tolist())))
            live[lanes[stop]]=False
            acts[own[~stop]]=a[~stop]
            filt.record(own[~stop],a[~stop])
        if not live.any():break
        c.step(env,live,acts,obs)
    else:raise RuntimeError("Shop root capture watchdog")
    if not roots or len({r["seed"] for _,r in roots})!=len(roots):
        raise ValueError("Missing independent purchase roots")
    return roots


def compare(engine,bank,model,rule,roots,key):
    specs=[(i,k,o) for i in range(len(roots)) for k in range(K) for o in (0,1)]
    size=len(specs)
    env=inv.fnd.env_at(engine,size,key+1000)
    keys=[inv.fnd.keyed("shop-target-future",key,roots[i][1]["lane"],k) for i,k,_ in specs]
    seats=c.MappedSeats(env,bank,[roots[i][0]["logical_hall"] for i,_,_ in specs],keys)
    filt=c.action_filter(model,env.n_slots)
    hashes={}
    for lane,((i,k,_),future) in enumerate(zip(specs,keys,strict=True)):
        old=roots[i][0]
        native=dict(old["native"])
        native["game"]={**native["game"],"rng":{"s":[inv.fnd.keyed("shop-target-native",future,j) for j in range(4)]}}
        digest=inv.fnd.fork.install(env,lane,{**old,"native":native,"sampler_seed":future},seats,filt)
        if hashes.setdefault((i,k),digest)!=digest:
            raise ValueError("Purchase alternatives use different futures")
    fresh=np.ones(size,bool);live=np.ones(size,bool);ranks=np.zeros(size,int)
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            f,ids,lanes=obs["features"][own],obs["cards"][own],own//8
            mask,scores=c.policy_scores(model,obs,own,filt)
            a=rule(f,ids,scores,lanes).argmax(1)
            at_root=fresh[lanes]
            if at_root.any():
                encoded=rule.encoder.encode(f[at_root],ids[at_root],scores[at_root])
                for k,j in enumerate(np.flatnonzero(at_root)):
                    i,_,o=specs[lanes[j]]
                    r=roots[i][1]
                    slot=r["other" if o else "chosen"]
                    if (a[j]!=L.A_BUY+r["chosen"] or not mask[j,L.A_BUY+slot] or
                        not np.allclose(encoded[k,slot],r["other_features" if o else "chosen_features"],rtol=0,atol=1.e-6)):
                        raise ValueError("Restored offer, support or chosen target changed")
                    a[j]=L.A_BUY+slot
            fresh[lanes]=False
            acts[own]=a
            filt.record(own,a)
        done,info=c.step(env,live,acts,obs)
        ranks[done]=info["placement"][done*8]
        if not live.any():break
    if fresh.any() or not ((ranks>=1)&(ranks<=8)).all():raise ValueError("Incomplete shop pair")
    matrix=ranks.reshape(len(roots),K,2)
    return [{**r,"future_hashes":[hashes[i,k] for k in range(K)],"chosen_ranks":matrix[i,:,0].tolist(),
            "other_ranks":matrix[i,:,1].tolist()} for i,(_,r) in enumerate(roots)]


def evaluate(engine,bank,model,rule,seed,step):
    path=OUT/"dev"/f"{step}-{seed}"
    if (path/"metrics.json").exists():return True
    rows=[]
    for key in inv.fields.DEV_BLOCKS:
        if (dev.research.RUN/"pause.requested").exists():return False
        file=path/f"{key}.json.gz"
        if not file.exists():
            _,_,data=inv.games.rollout(engine,bank,model,key,32,rule,trace=True)
            c.gzip_write(file,data)
        rows.extend(c.read_gz(file))
    stats=dev.score(rows)
    stats["vs_parent"]={}
    for tag in [f"parent-{s}" for s in BASE]+[f"initial-{seed}"]:
        control=sum((c.read_gz(inv.fields.OUT/"dev"/tag/f"{k}.json.gz") for k in inv.fields.DEV_BLOCKS),[])
        if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in control]:raise ValueError("Mismatched baseline")
        if not rule.active and tag.startswith("initial") and any(a["actions"]!=b["actions"] or a["placement"]!=b["placement"]
              for a,b in zip(rows,control,strict=True)):raise ValueError("Disabled target head changed a policy decision")
        d=np.array([b["placement"]-a["placement"] for a,b in zip(rows,control,strict=True)])
        ci=np.quantile(np.random.default_rng(1442200000).choice(d,(10000,len(d))).mean(1),[.025,.975])
        stats["vs_parent"][tag]=dict(gain=float(d.mean()),fixed_bank_95=ci.tolist())
    store.freeze(path/"metrics.json",stats)
    print(seed,step,"development",stats["rank"],stats["paid_games"],flush=True)
    return True


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with dev.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=inv.train.field.inputs()
        raw=read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=inv.fields.fields(bank,raw)
        priors=war.Composition(catalog,raw)
        heads={s:read(dev.OUT.parent/f"weight-{s}-50000.json") for s in BASE}
        store.freeze(OUT/"protocol.json",dict(seeds=BASE,heads=heads,bank=ref["replay_banks"]["warmstart"],groups=groups,
             code={p.name:inv.train.sha(p) for p in [Path(__file__),Path(war.__file__),Path(inv.games.__file__)]},
             native=engine.build_info()["source_hash"],checkpoints=CHECK,root_candidates=N,futures=K,
             eligibility="natural buy decision with at least two native/effective buy targets; choose other uniformly from remaining legal offers independently of rank",
             intervention="only selected shop entity differs; common subsequent policy through terminal; at deployment other action types and decision to buy remain with frozen 50k backbone",
             estimator="pairwise ridge on antisymmetric target feature differences; regularization 0.25*n, margin .10+.50*estimated SE; out-of-fold >=24 proposed switches and positive mean gain required",
             data="new source-linked train lobbies with exact offer costs, frozen public card embedding projection, own board/hand and train-only composition statistics; no chosen instance numeric semantics",
             development="reuse field-mix 192 ordinary development games and both original parents and 50k baselines; both naturally paid, both positive versus parents, equal mean >=.10 to use exposed 40 sources"))
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.24)
        models={}
        for s,h in heads.items():
            inv.train.old.expect_sha(Path(h["path"]),h["sha256"])
            m=c.load_policy(h["path"],"cuda")
            models[s]=m,Offers(m,priors)
        for b in range(1,CHECK[-1]+1):
            old=max((n for n in CHECK if n<b),default=0)
            for s,(model,encoder) in models.items():
                if (dev.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():return
                folder=OUT/str(s);file=folder/f"block-{b:03d}.json.gz"
                rule=TargetRule(read(folder/f"policy-{old:03d}.json") if old else None,encoder)
                if not file.exists():
                    key=BASE[s]+b*10000
                    idx=0 if b%2 else 1+(b//2-1)%6
                    pool=pools[idx][0]
                    tic=time.monotonic()
                    roots=capture(engine,pool,model,rule,key)
                    rows=compare(engine,pool,model,rule,roots,key)
                    c.gzip_write(file,dict(start=key,field=idx,candidates=N,missed=N-len(roots),previous=old,
                         rows=rows,terminals=len(rows)*K*2,seconds=time.monotonic()-tic))
                    print(s,b,"paired buy roots",len(rows),flush=True)
                if b in CHECK:
                    w=folder/f"policy-{b:03d}.json"
                    if not w.exists():store.freeze(w,estimate([c.read_gz(folder/f"block-{i:03d}.json.gz") for i in range(old+1,b+1)]))
                    if not evaluate(engine,bank,model,TargetRule(read(w),encoder),s,b):return
        store.freeze(OUT/"completed.json",dict(seeds=list(BASE),data_blocks=CHECK[-1]))


if __name__=="__main__":
    main()
