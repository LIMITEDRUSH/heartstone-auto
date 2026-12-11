"""Fitted policy iteration for a visible, once-per-recruit investment decision."""
from pathlib import Path
import time

import operating_rollout37 as games
import train_recruit_field_mix37 as fields

dev,c,np,L=games.dev,games.c,games.np,games.L
torch,store,train=dev.torch,dev.store,dev.research.train
fnd=dev.exam.fnd
OUT=dev.research.OUT/"investment-gate-v1"
BASE={19001:1_381_000_000,29003:1_391_000_000}
CHECK=(8,24,48)
N,FUT=24,3
DEV=tuple(1_403_000_000+64*i for i in range(6))
NAMES=("turn","tier","cost","reserve","hp","fill","body","weakest","hand_count","offer_body",
       "offer_tier","pair_or_triple_offer","can_buy_after","cash","reserve_fill","cost_hp","tier_turn",
       "strength_per_turn","reserve_tier","fill_turn","body_gain_available")
read=train.base.read


def features(f,cards):
    n=len(f)
    def zone(k,w): return f[:,slice(*L.F[k])].reshape(n,-1,w)
    board,shop,hand=zone("board",L.MINION_F),zone("shop",L.ITEM_F),zone("hand",L.ITEM_F)
    ids=lambda name:cards[:,slice(*L.C[name])]
    bought=shop[:,:,1]>0
    body=10*(board[:,:,1]+board[:,:,2])
    total=np.log1p(np.maximum(body.sum(1),0))/5
    smallest=np.where(board[:,:,0]>0,body,np.inf).min(1)
    weakest=np.log1p(np.where(np.isfinite(smallest),np.maximum(smallest,0),0))/4
    strength=np.where(bought,10*(shop[:,:,10]+shop[:,:,11]),0).max(1)
    offer=np.log1p(np.maximum(0,strength))/4
    offers=ids("shop")
    owned=np.concatenate((ids("board"),ids("hand")),axis=1)
    dup=(offers[:,:,None]==owned[:,None,:]).sum(2)
    turn,tier,cost,cash=f[:,0],f[:,10],f[:,11],f[:,7]
    reserve=cash-cost
    hp=f[:,5]+f[:,6]/2
    fill=board[:,:,0].mean(1)
    return np.column_stack([turn,tier,cost,reserve,hp,fill,total,weakest,hand[:,:,0].mean(1),offer,
               np.where(bought,shop[:,:,13],0).max(1),((dup>=2)&bought).any(1),
               (bought&(shop[:,:,2]*5<=reserve[:,None]*10+.001)).any(1),cash,reserve*fill,cost*hp,tier*turn,
               total/(.25+turn),reserve*tier,fill*turn,offer-weakest]).astype(np.float64)


def fit(rows):
    x=np.asarray([r["feature"] for r in rows])
    y=np.array([np.mean(np.array(r["hold_rank"])-r["up_rank"]) for r in rows])
    mean=x.mean(0)
    scale=np.maximum(x.std(0),.1)
    z=np.column_stack((np.ones(len(x)),np.clip((x-mean)/scale,-4,4)))
    ridge=np.eye(z.shape[1])*(len(rows)*.10)
    ridge[0,0]=1
    inv=np.linalg.inv(z.T@z+ridge)
    w=inv@z.T@y
    err=y-z@w
    sandwich=inv@((z.T*(err**2))@z)@inv
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist(),cov=sandwich.tolist(),
                training_roots=len(rows),mean_training_gain=float(y.mean()),within_root=FUT)


class Gate:
    def __init__(self,params):
        self.params={k:np.array(params[k]) for k in ("mean","scale","weights","cov")} if params else None

    def decision(self,x):
        if self.params is None:
            return np.zeros(len(x),bool)
        m=self.params
        z=np.column_stack((np.ones(len(x)),np.clip((x-m["mean"])/m["scale"],-4,4)))
        mean=z@m["weights"]
        se=np.sqrt(np.maximum(0,np.sum((z@m["cov"])*z,axis=1)))
        return mean>.10+.50*se


def select(logits,up):
    # Native support always contains an ordinary alternative at the enrolled decisions.
    unmasked=np.isfinite(logits)
    allowed=unmasked[:,L.A_UPGRADE]
    if np.any(up&~allowed):
        raise ValueError("An investment was proposed outside native support")
    out=logits.copy()
    lo=np.where(unmasked,out,np.inf).min(1)
    out[allowed&~up,L.A_UPGRADE]=lo[allowed&~up]-1.
    out[up,L.A_UPGRADE]=out.max(1)[up]+1.
    return out


def opportunity(logits,f,lanes,seen):
    turns=np.rint(f[:,0]*20).astype(int)
    has=np.isfinite(logits)
    return turns,(has[:,L.A_UPGRADE]&(has.sum(1)>1)&(seen[lanes]!=turns))


def controller(gate,count):
    seen=np.full(count,-1)
    def apply(f,cards,scores,lanes):
        turns,open_=opportunity(scores,f,lanes,seen)
        if np.any(np.isfinite(scores[:,L.A_UPGRADE])&(np.isfinite(scores).sum(1)==1)):
            raise ValueError("Only legal action is upgrade; cannot credit autonomous investment")
        up=np.zeros(len(lanes),bool)
        up[open_]=gate.decision(features(f[open_],cards[open_])) if open_.any() else False
        seen[lanes[open_]]=turns[open_]
        return select(scores,up)
    return apply


def capture(engine,bank,model,gate,key):
    env=fnd.env_at(engine,N,key)
    seats=c.MappedSeats(env,bank,list(range(N)),[key]*N)
    filt=c.action_filter(model,env.n_slots)
    live=np.ones(N,bool)
    rng=np.random.default_rng(key)
    requested=rng.permutation(np.tile([2,3,4,5,6,7,8,10],3))
    acquisition=rng.permutation(np.tile([0,1,2],N//3))
    seen=np.full(N,-1)
    roots=[]
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            f,cards=obs["features"][own],obs["cards"][own]
            lanes=own//8
            _,scores=c.policy_scores(model,obs,own,filt)
            turns,open_=opportunity(scores,f,lanes,seen)
            target=open_&(turns>=requested[lanes])&(turns<=requested[lanes]+2)
            stop=target|(turns>requested[lanes]+2)
            for j in np.flatnonzero(target):
                lane=int(lanes[j])
                seal=c.seal_lane(env,lane,filt,seats)
                roots.append((seal,dict(lane=lane,native_seed=seal["native"]["game"]["seed"],turn=int(turns[j]),
                        target=int(requested[lane]),acquisition=int(acquisition[lane]),root_hash=c.lane_hash(seal),
                        feature=features(f[j:j+1],cards[j:j+1])[0].tolist(),paid=bool(f[j,11]>0),
                        fee=int(round(float(f[j,11])*10)))))
            live[lanes[stop]]=False
            up=np.zeros(len(own),bool)
            valid=open_&~stop
            if valid.any():
                paid=gate.decision(features(f[valid],cards[valid]))
                style=acquisition[lanes[valid]]
                # Acquisition explores earlier levels; its actions do not count as autonomous evaluation.
                up[valid]=np.where(style==2,rng.random(len(style))<.40,np.where(style==1,paid,False))
            seen[lanes[open_]]=turns[open_]
            act=select(scores,up).argmax(1)
            acts[own[~stop]]=act[~stop]
            filt.record(own[~stop],act[~stop])
        if not live.any():
            break
        c.step(env,live,acts,obs)
    else:
        raise RuntimeError("Gate capture watchdog")
    if not roots or len({r["native_seed"] for _,r in roots})!=len(roots):
        raise ValueError("Missing or duplicate training roots")
    return roots


def contrasts(engine,bank,model,gate,roots,key):
    configs=[(i,k,up) for i in range(len(roots)) for k in range(FUT) for up in (False,True)]
    n=len(configs)
    env=fnd.env_at(engine,n,key+1000)
    seals=[]
    for i,k,up in configs:
        original,row=roots[i]
        future=fnd.keyed("investment-gate-v1",key,row["lane"],k)
        native=dict(original["native"])
        native["game"]={**native["game"],"rng":{"s":[fnd.keyed("gate-native",future,j) for j in range(4)]}}
        seals.append({**original,"native":native,"sampler_seed":future})
    seats=c.MappedSeats(env,bank,[s["logical_hall"] for s in seals],[s["sampler_seed"] for s in seals])
    filt=c.action_filter(model,env.n_slots)
    restored=[]
    for lane,seal in enumerate(seals):
        restored.append(fnd.fork.install(env,lane,seal,seats,filt))
    hashes=np.array(restored).reshape(len(roots),FUT,2)
    if np.any(hashes[:,:,0]!=hashes[:,:,1]) or any(len(set(h[:,0]))!=FUT for h in hashes):
        raise ValueError("Native states or keyed futures do not pair correctly")
    seen=np.full(n,-1)
    first=np.ones(n,bool)
    force=np.array([u for _,_,u in configs])
    ranks=np.zeros(n,int)
    live=np.ones(n,bool)
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            f,cards,lanes=obs["features"][own],obs["cards"][own],own//8
            _,scores=c.policy_scores(model,obs,own,filt)
            turns,open_=opportunity(scores,f,lanes,seen)
            root=first[lanes]
            if np.any(root&~open_):
                raise ValueError("Fork lost the investment opportunity")
            if root.any():
                expected=np.asarray([roots[configs[lane][0]][1]["feature"] for lane in lanes[root]])
                if not np.array_equal(features(f[root],cards[root]),expected):
                    raise ValueError("Visible fork features differ from capture")
            up=np.zeros(len(own),bool)
            later=open_&~root
            if later.any():
                up[later]=gate.decision(features(f[later],cards[later]))
            up[root]=force[lanes[root]]
            act=select(scores,up).argmax(1)
            if not np.array_equal(act[root]==L.A_UPGRADE,up[root]):
                raise ValueError("Forced training contrast was not executed")
            seen[lanes[open_]]=turns[open_]
            first[lanes]=False
            acts[own]=act
            filt.record(own,act)
        done,info=c.step(env,live,acts,obs)
        ranks[done]=info["placement"][done*8]
        if not live.any():
            break
    if first.any() or not ((ranks>=1)&(ranks<=8)).all():
        raise ValueError("Incomplete paired gate terminals")
    ranks=ranks.reshape(len(roots),FUT,2)
    return [{**r,"future_hashes":h[:,0].tolist(),"hold_rank":v[:,0].tolist(),"up_rank":v[:,1].tolist()}
            for (_,r),v,h in zip(roots,ranks,hashes,strict=True)]


def evaluate(engine,bank,model,s,tag,gate):
    path=OUT/"dev"/f"{tag}-{s}"
    if (path/"metrics.json").exists():
        return True
    rows=[]
    for key in DEV:
        if (dev.research.RUN/"pause.requested").exists():
            return False
        block=path/f"{key}.json.gz"
        if not block.exists():
            _,_,data=games.rollout(engine,bank,model,key,32,controller(gate,32) if gate else None,trace=True)
            c.gzip_write(block,data)
        rows.extend(c.read_gz(block))
    stats=dev.score(rows)
    if gate:
        stats["vs_parent"]={}
        for other in BASE:
            controls=sum((c.read_gz(OUT/"dev"/f"parent-{other}"/f"{k}.json.gz") for k in DEV),[])
            if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in controls]:
                raise ValueError("Investment gate development pairing changed")
            delta=np.array([b["placement"]-a["placement"] for a,b in zip(rows,controls,strict=True)])
            ci=np.quantile(np.random.default_rng(1403600000).choice(delta,(10000,len(rows))).mean(1),[.025,.975])
            stats["vs_parent"][f"parent-{other}"]=dict(gain=float(delta.mean()),fixed_bank_95=ci.tolist())
    store.freeze(path/"metrics.json",stats)
    print(s,tag,"rank",stats["rank"],"paid games",stats["paid_games"],flush=True)
    return True


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with dev.research.run_lock(OUT):
        engine,bank,_,parents,ref=train.field.inputs()
        pools,groups=fields.fields(bank,read(c.direct.pilot.DATA/"banks/train.json"))
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.28)
        store.freeze(OUT/"protocol.json",dict(script=train.sha(Path(__file__)),rollout=train.sha(Path(games.__file__)),
             field_program=train.sha(Path(fields.__file__)),parents={s:h for s,(_,h) in parents.items()},
             full=ref["replay_banks"]["warmstart"],groups=groups,acquisition_turns=[2,3,4,5,6,7,8,10],
             acquisitions=["defer","last stage learned gate","0.40 exploratory upgrades at eligible turns"],
             field="seven seats, full train bank in odd blocks and rotating six disjoint training groups in even blocks",
             target="equally weighted root mean rank of defer minus rank of upgrade now; three paired fresh futures; same frozen subsequent gate and original parent operations",
             control="first affordable effective upgrade per recruit; defer through this recruit or upgrade once; next turn same learned gate; first stage continuation always defers; fees may be zero",
             optimizer="ridge on standardized visible features, lambda 0.10*n; fit current stage roots only, robust root covariance; invest for estimated gain > .10 + .50*estimated SE",
             seeds=BASE,blocks=CHECK,root_candidates_per_block=N,features=NAMES,dev_starts=DEV,
             screen="both seeds naturally paid and positive gain vs own frozen parent; mean gain at least .10 on 192 fresh ordinary training-field games"))
        models={s:c.load_policy(p,"cuda") for s,(p,_) in parents.items()}
        for s,model in models.items():
            if not evaluate(engine,bank,model,s,"parent",None):
                return
        for count in range(1,CHECK[-1]+1):
            previous=max((g for g in CHECK if g<count),default=0)
            for s in BASE:
                if (dev.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder=OUT/str(s)
                gate=Gate(read(folder/f"policy-{previous:03d}.json") if previous else None)
                dest=folder/f"block-{count:03d}.json.gz"
                if not dest.exists():
                    key=BASE[s]+10000*count
                    idx=0 if count%2 else 1+(count//2-1)%6
                    pool=pools[idx][0]
                    tic=time.monotonic()
                    roots=capture(engine,pool,models[s],gate,key)
                    records=contrasts(engine,pool,models[s],gate,roots,key)
                    c.gzip_write(dest,dict(key=key,stage_parent=previous,field=idx,candidates=N,rows=records,
                                           unfilled=N-len(records),terminals=2*FUT*len(records),seconds=time.monotonic()-tic))
                    print(s,count,"paired roots",len(records),flush=True)
                if count in CHECK:
                    wpath=folder/f"policy-{count:03d}.json"
                    if not wpath.exists():
                        all_rows=sum((c.read_gz(folder/f"block-{j:03d}.json.gz")["rows"] for j in range(previous+1,count+1)),[])
                        store.freeze(wpath,fit(all_rows))
                    if not evaluate(engine,bank,models[s],s,count,Gate(read(wpath))):
                        return
        store.freeze(OUT/"completed.json",dict(blocks_per_seed=CHECK[-1],seeds=list(BASE)))


if __name__=="__main__":
    main()
