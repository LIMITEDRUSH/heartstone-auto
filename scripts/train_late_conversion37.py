"""Train complete late-game continuations from naturally reached six-, four- and two-player fields."""
from pathlib import Path
import time

import train_full_board37 as donor
import train_turn_credit37 as credit

np,torch,dev,c,train,store=credit.np,credit.torch,credit.dev,credit.c,credit.train,credit.store
L,mix,inv=credit.L,donor.mix,credit.inv
OUT=mix.research.OUT/"late-conversion-v1"
RUN=mix.research.RUN.parent/"late-conversion-v1"
BASE={19001:1_171_000_000,29003:1_181_000_000}
FIT_SEEDS={19001:63211,29003:63241}
CHECK=(12,36,96)
TARGETS=(2,)*32+(4,)*16+(6,)*16
REWARD=np.array([1.60,.72,.43,.14,-.14,-.43,-.72,-1.],dtype=np.float32)
TEMP=.48


class LatePolicy(credit.actor.RecruitPolicy):
    def inputs(self,f,cards,logits):
        base,rows,actions,x=super().inputs(f,cards,logits)
        # All three are visible in the recruit UI: field size, own life, own tavern tier.
        risk=np.column_stack([f[:,3],f[:,3]*(f[:,5]+f[:,6]/2),f[:,3]*f[:,10]])
        return base,rows,actions,np.concatenate([x,risk[rows]],axis=1).astype(np.float32)

    def score(self,f,cards,logits):
        scores,inputs=super().score(f,cards,logits)
        early=f[:,3]>.751
        scores[early]=inputs[0][early]
        return scores,inputs


def new_actor(s):
    torch.manual_seed(FIT_SEEDS[s])
    net=credit.actor.Actor()
    width=net.layer[0].in_features
    net.layer[0]=torch.nn.Linear(width+3,48)
    return net


def capture(engine,bank,model,rule,key,targets):
    n=len(targets)
    env=inv.fnd.env_at(engine,n,key)
    seats=c.MappedSeats(env,bank,list(range(n)),[key]*n)
    filt=c.action_filter(model,env.n_slots)
    live=np.ones(n,bool)
    roots=[]
    for _ in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        if len(own):
            f,lanes=obs["features"][own],own//8
            size=np.rint(f[:,3]*8).astype(int)
            enroll=(f[:,0]>0)&(f[:,L.F["pending"][0]]>0)&(size<=targets[lanes])
            for j in np.flatnonzero(enroll):
                lane=int(lanes[j])
                seal=c.seal_lane(env,lane,filt,seats)
                actual=sum(bool(p["alive"]) for p in seal["native"]["game"]["players"])
                if actual!=size[j] or actual<2:
                    raise ValueError("Visible and native living roster differ at training root")
                roots.append((seal,dict(lane=lane,target=int(targets[lane]),alive=actual,
                             turn=int(round(20*float(f[j,0]))),tier=int(round(6*float(f[j,10]))),
                             native=seal["native"]["game"]["seed"],root=c.lane_hash(seal))))
            live[lanes[enroll]]=False
            idx=own[~enroll]
            if len(idx):
                _,logits=c.policy_scores(model,obs,idx,filt)
                actions[idx]=rule(obs["features"][idx],obs["cards"][idx],logits,idx//8).argmax(1)
                filt.record(idx,actions[idx])
        if live.any():
            c.step(env,live,actions,obs)
        if not live.any():
            break
    if live.any() or len({r["native"] for _,r in roots})!=len(roots):
        raise ValueError("Incomplete or duplicated natural cold prefix")
    return roots


def collect(engine,bank,model,rule,key,roots):
    if not roots:
        return [],[]
    n=len(roots)*4
    env=inv.fnd.env_at(engine,n,key+1000)
    keys=[inv.fnd.keyed("late-conversion-future",key,r["lane"]) for _,r in roots]
    groups=np.repeat(np.arange(len(roots)),4)
    seats=c.MappedSeats(env,bank,[roots[i][0]["logical_hall"] for i in groups],[keys[i] for i in groups])
    filt=c.action_filter(model,env.n_slots)
    rows=[]
    for i,(root,r) in enumerate(roots):
        future=keys[i]
        native={**root["native"],"game":{**root["native"]["game"],"rng":{"s":[inv.fnd.keyed("late-conversion-native",future,j) for j in range(4)]}}}
        fork={**root,"native":native,"sampler_seed":future}
        checks={inv.fnd.fork.install(env,i*4+j,fork,seats,filt) for j in range(4)}
        if len(checks)!=1:
            raise ValueError("Suffix replicas did not share their pre-action state and future")
        rows.append(dict(**r,future=future,restored=checks.pop()))
    live=np.ones(n,bool)
    ranks=np.zeros(n,int)
    paid=np.zeros(n,int)
    count=np.zeros(n,int)
    steps=[]
    streams=[np.random.default_rng(np.random.SeedSequence([key,int(i)])) for i in range(n)]
    for _ in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        if len(own):
            lanes,f=own//8,obs["features"][own]
            if np.any(f[:,3]>.751):
                raise ValueError("Living roster grew above the eligible suffix")
            _,logits=c.policy_scores(model,obs,own,filt)
            scores,(base,ix,ids,x)=rule.score(f,obs["cards"][own],logits)
            a=scores.argmax(1)
            for j in np.flatnonzero(lanes%4!=0):
                lane=int(lanes[j])
                support=ix==j
                legal=ids[support]
                if len(legal)==1:
                    continue
                z=scores[j,legal].astype(np.float64)/TEMP
                prob=np.exp(z-z.max())
                prob/=prob.sum()
                pick=int(streams[lane].choice(len(legal),p=prob))
                a[j]=legal[pick]
                steps.append((lane,x[support],base[j,legal].copy(),float(np.log(prob[pick])),pick))
            if not np.isfinite(logits[np.arange(len(a)),a]).all():
                raise ValueError("Late policy left the native action support")
            paid[lanes]+=(a==L.A_UPGRADE)&(f[:,11]>0)
            count[lanes]+=1
            actions[own]=a
            filt.record(own,a)
        stopped,info=c.step(env,live,actions,obs)
        ranks[stopped]=info["placement"][stopped*8]
        if not live.any():
            break
    if live.any() or np.any(ranks<1) or np.any(ranks>np.array([rows[i]["alive"] for i in groups])) or np.any(count==0):
        raise ValueError("Missing suffix terminal, or finalist placed below an already eliminated seat")
    for i,r in enumerate(rows):
        sl=slice(i*4,i*4+4)
        r.update(ranks=ranks[sl].tolist(),new_paid=paid[sl].tolist(),decisions=count[sl].tolist())
    return steps,rows


def learn(model,opt,steps,rows):
    marks=np.array([r["ranks"] for r in rows],int)
    if not steps:
        return dict(sampled=0,updates=0,terminals=marks.size,first=int((marks==1).sum()))
    utility=REWARD[marks-1]
    adv=(utility-(utility.sum(1,keepdims=True)-utility)/3).reshape(-1)
    log=[]
    for epoch in range(2):
        opt.zero_grad()
        worst=0.
        for start in range(0,len(steps),192):
            subset=steps[start:start+192]
            lanes,x,base,old,chosen=zip(*subset,strict=True)
            pad=torch.nn.utils.rnn.pad_sequence
            xs=pad([torch.from_numpy(v) for v in x],batch_first=True)
            bs=pad([torch.from_numpy(v) for v in base],batch_first=True,padding_value=-torch.inf)
            lp=torch.log_softmax((bs+model(xs))/TEMP,dim=1)[torch.arange(len(chosen)),torch.tensor(chosen)]
            delta=lp-torch.tensor(old,dtype=torch.float32)
            worst=max(worst,delta.detach().abs().max().item())
            ratio=delta.exp()
            weight=torch.from_numpy(adv[np.asarray(lanes)])
            loss=-torch.minimum(ratio*weight,ratio.clamp(.85,1.15)*weight).sum()/(3*len(rows))
            loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.).item()
        if not np.isfinite([norm,worst]).all() or (epoch==0 and worst>3e-4):
            raise ValueError("Nonfinite or irreproducible suffix gradient")
        opt.step()
        log.append(dict(grad_norm=norm,max_log_ratio=worst))
    return dict(sampled=len(steps),updates=2,terminals=marks.size,first=int((marks==1).sum()),
                first_greedy=int((marks[:,0]==1).sum()),first_sampled=int((marks[:,1:]==1).sum()),
                top2=int((marks<=2).sum()),raw_mean=float(marks.mean()),optimizer=log)


def evaluate(engine,bank,model,rule,s,b):
    dest=OUT/"dev"/f"{b}-{s}"
    if (dest/"metrics.json").exists():
        return True
    rows=[]
    for key in mix.DEV_BLOCKS:
        if (mix.research.RUN/"pause.requested").exists():
            return False
        f=dest/f"{key}.json.gz"
        if not f.exists():
            _,_,games=mix.games.rollout(engine,bank,model,key,32,rule,trace=True)
            c.gzip_write(f,games)
        rows.extend(c.read_gz(f))
    stats=dev.score(rows)
    stats["vs_parent"]={}
    comparisons=[(f"parent-{j}",mix.OUT/"dev"/f"parent-{j}") for j in BASE]+[("donor",donor.INITIAL)]
    for name,d in comparisons:
        rr=sum((c.read_gz(d/f"{key}.json.gz") for key in mix.DEV_BLOCKS),[])
        if [x["native_seed"] for x in rows]!=[x["native_seed"] for x in rr]:
            raise ValueError("Unpaired ordinary development starts")
        diff=np.array([a["placement"]-z["placement"] for a,z in zip(rr,rows,strict=True)])
        ci=np.quantile(np.random.default_rng(11711111).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
        stats["vs_parent"][name]=dict(gain=float(diff.mean()),fixed_bank_95=ci.tolist())
    store.freeze(dest/"metrics.json",stats)
    print(s,b,"normal starts",stats["rank"],"first",stats["first"],"paid",stats["paid_games"],flush=True)
    return True


def main(smoke=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.22)
        engine,bank,catalog,parents,ref=train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=mix.fields(bank,raw)
        prior=donor.war.Composition(catalog,raw)
        head=mix.read(donor.HEAD)
        train.old.expect_sha(Path(head["path"]),head["sha256"])
        frozen=c.load_policy(head["path"],"cuda")
        anchor=mix.read(donor.ANCHOR)["weights"]
        modules=[Path(__file__),Path(credit.actor.__file__),Path(donor.war.__file__),Path(mix.games.__file__)]
        store.freeze(OUT/"protocol.json",dict(training_seeds=FIT_SEEDS,native_namespaces=BASE,targets=TARGETS,
             rules=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],groups=groups,head=head,
             composition=train.sha(donor.ANCHOR),parents={s:h for s,(_,h) in parents.items()},checkpoints=CHECK,
             files={p.name:train.sha(p) for p in modules},temperature=TEMP,reward=REWARD.tolist(),
             cold_prefix="64 independent cold starts: preassign 32/16/16 to first ordinary decision with <=2/4/6 alive. Misses retained, no success-conditioned filtering. One unique root per hall.",
             update="from each actual reached state pair one greedy and three stochastic entire suffixes to terminal on identical future. Official first-place-premium reward, leave-one-out sibling baseline. Two .15 clipped passes, Adam .002, gradient norm 1, independent training randomness.",
             deployment="the shared frozen generation-48 donor makes the same decisions before six alive; afterwards a public neural residual can adjust all legal decisions, including investment; no forced upgrade.",
             evaluation="192 ordinary full starts vs shared donor and both frozen parents. Report top1/4/8 and raw ranks. Both paid and positive vs own parents with pooled >=.10 for 40-source development. No sealed exposure."))
        identity=train.sha(OUT/"protocol.json")
        branches={}
        for s in BASE:
            net=new_actor(s)
            rule=LatePolicy(prior,anchor,net)
            branches[s]=(rule,torch.optim.Adam(net.parameters(),lr=.002))
        if smoke:
            s=19001
            rule,opt=branches[s]
            key=1_192_110_000
            roots=capture(engine,bank,frozen,rule,key,np.array([2,4,6,6]*4))
            steps,rows=collect(engine,bank,frozen,rule,key,roots)
            if not rows or not steps:
                raise ValueError("Late native fixture did not reach training states")
            evidence=learn(rule.actor,opt,steps,rows)
            c.orjson.dumps(evidence)
            store.freeze(OUT/"native-smoke.json",dict(candidates=16,roots=len(rows),metrics=evidence,rows=rows))
            print("Verified native late suffixes",len(rows),evidence["terminals"],flush=True)
            return
        for b in range(1,CHECK[-1]+1):
            for s,(rule,opt) in branches.items():
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                file=OUT/str(s)/f"block-{b:03d}.json.gz"
                ck=RUN/str(s)/f"block-{b:03d}.pt"
                if file.exists():
                    row=c.read_gz(file)
                    train.old.expect_sha(ck,row["sha256"])
                    if row["protocol"]!=identity:
                        raise ValueError("Late checkpoint protocol changed")
                    blob=torch.load(ck,weights_only=True,map_location="cpu")
                    rule.actor.load_state_dict(blob["actor"])
                    opt.load_state_dict(blob["optimizer"])
                else:
                    tic=time.monotonic()
                    key=BASE[s]+10000*b
                    field=0 if b%2 else 1+(b//2-1)%6
                    targets=np.random.default_rng(key).permutation(TARGETS)
                    roots=capture(engine,pools[field][0],frozen,rule,key,targets)
                    steps,rows=collect(engine,pools[field][0],frozen,rule,key,roots)
                    stats=learn(rule.actor,opt,steps,rows)
                    store.durable(ck,lambda f:torch.save(dict(actor=rule.actor.state_dict(),optimizer=opt.state_dict()),f))
                    c.gzip_write(file,dict(seed=s,key=key,block=b,targets=targets.tolist(),rows=rows,metrics=stats,
                              field=field,protocol=identity,sha256=train.sha(ck),seconds=time.monotonic()-tic))
                    print(s,b,"natural roots",len(roots),"first places",stats["first"],"terminals",stats["terminals"],flush=True)
                if b in CHECK and not evaluate(engine,bank,frozen,rule,s,b):
                    return
        store.freeze(OUT/"completed.json",dict(blocks=CHECK[-1],seeds=FIT_SEEDS))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args().smoke)
