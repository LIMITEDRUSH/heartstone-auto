"""On-policy PPO with native matched-root leave-one-out terminal credit."""
from dataclasses import asdict, replace
from pathlib import Path
import sys
import time
from unittest.mock import patch

import evaluate_operating_policy37 as dev

research, c, np, torch, store = dev.research, dev.c, dev.np, dev.torch, dev.store
train, fnd = research.train, dev.exam.fnd
ppo = train.ppo
OUT = research.OUT/"grouped-recruit-v1"
RUN = research.RUN.parent/"grouped-recruit-v1"
START = {19001:1_471_000_000,29003:1_481_000_000}
MILESTONES=(50_000,150_000,400_000)
TURNS=(0,0,0,4,4,4,7,7,7,9,9,9)
COPIES=4
read=train.base.read


def capture(engine,bank,model,start):
    n=len(TURNS)
    env=fnd.env_at(engine,n,start)
    seats=c.MappedSeats(env,bank,list(range(n)),[start]*n)
    filt=c.action_filter(model,env.n_slots)
    live=np.ones(n,bool)
    target=np.random.default_rng(start).permutation(TURNS)
    states={}
    first={}
    actual={}
    for tick in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        moving=[]
        for slot in own:
            lane=int(slot//8)
            turn=int(round(float(obs["features"][slot,0])*20))
            if lane not in first:
                first[lane]=c.seal_lane(env,lane,filt,seats)
            if turn>=target[lane]:
                states[lane]=c.seal_lane(env,lane,filt,seats)
                actual[lane]=turn
                live[lane]=False
            else:
                moving.append(slot)
        if moving:
            idx=np.array(moving)
            _,scores=c.policy_scores(model,obs,idx,filt)
            actions[idx]=scores.argmax(1)
            filt.record(idx,actions[idx])
        if live.any():
            done,_=c.step(env,live,actions,obs)
            for lane in done:
                states[lane]=first[lane]
                actual[lane]=0
        if not live.any():
            if len(states)!=n or len({s["native"]["game"]["seed"] for s in states.values()})!=n:
                raise ValueError("Missing or repeated native root")
            return states,target.tolist(),actual
    raise RuntimeError("Root capture failed")


def collect(engine,bank,model,cfg,start):
    states,targets,actual=capture(engine,bank,model,start)
    local=replace(cfg,seed=start,n_games=len(TURNS)*COPIES,decisions_per_iter=sys.maxsize)
    device=torch.device("cuda")
    col=train.base.season_collector(local,device)
    env=col.env=train.base.TerminalLedger(col.env,local)
    groups=np.repeat(np.arange(len(TURNS)),COPIES)
    seats=col.library_seats=c.MappedSeats(env,bank,groups.tolist(),[start]*len(groups))
    col.filter=c.action_filter(model,env.n_slots)
    for lane,group in enumerate(groups):
        fnd.fork.install(env,lane,states[group],seats,col.filter)
    col.obs=env.observe()
    initial=col.obs
    episodes,_=col.collect(model)
    ledger=env.completed
    if (len(episodes)!=len(groups) or len(ledger)!=len(episodes) or any(col.open) or env.active.any()
            or col.rejected or col.dropped or col.n_forced or col.n_actions!=sum(len(t) for t,_ in episodes)
            or {lane for lane,_,_ in ledger}!=set(range(len(groups)))):
        raise ValueError("Unfinished or forced grouped trajectory")
    ranks=np.zeros(len(groups),np.int64)
    for (steps,r),(lane,rank,reward) in zip(episodes,ledger,strict=True):
        if (r!=rank or not np.isclose(ppo.linear_reward(r),reward) or not np.isclose(steps[-1][6],reward)
                or any(t[6] for t in steps[:-1]) or any(t[7] for t in steps)
                or not np.array_equal(steps[0][0],ppo.store_features(initial["features"][8*lane]))
                or not np.array_equal(steps[0][1],initial["cards"][8*lane])):
            raise ValueError("Root observations, decision ownership or terminal ranks changed")
        ranks[lane]=r
    matrix=ranks.reshape(len(TURNS),COPIES)
    # The other three trajectories give a baseline independent of this rollout's sampled actions.
    utility=1.-2.*(matrix-1)/7.
    adv=utility-(utility.sum(axis=1,keepdims=True)-utility)/(COPIES-1)
    if not np.allclose(adv.sum(axis=1),0):
        raise ValueError("Sibling credit failed to center within root")
    credits=np.concatenate([np.full(len(t),adv.flat[lane],np.float32)
                            for (t,_),(lane,_,_) in zip(episodes,ledger,strict=True)])
    receipt=dict(start=start,requested=targets,actual=[actual[i] for i in range(len(TURNS))],
                 ids=[states[i]["native"]["game"]["seed"] for i in range(len(TURNS))],
                 placements=matrix.tolist(),nonconstant_groups=int((np.ptp(matrix,axis=1)>0).sum()),
                 upgrade_by_sibling=[dict(lane=lane,paid=int(sum(t[3]==3 and t[0][11]>0 for t in steps)))
                      for (steps,_),(lane,_,_) in zip(episodes,ledger,strict=True)])
    return episodes,credits,receipt


def update(engine,bank,model,opt,cfg,key,quota):
    train.old.stage1.set_seed(key)
    model.eval()
    episodes, credits, cohorts=[],[],[]
    size=0
    while size<quota:
        start=key+len(cohorts)*100
        if start+len(TURNS)>=key+10000:
            raise ValueError("Rollout namespace exhausted")
        ep,credit,receipt=collect(engine,bank,model,cfg,start)
        episodes.extend(ep)
        credits.append(credit)
        size+=len(credit)
        cohorts.append(receipt)
    batch=ppo.build_batch(episodes,1.,1.)
    batch["adv"]=np.concatenate(credits)
    if not (batch["train_pi"].all() and batch["mask"][np.arange(size),batch["act"]].all()
            and np.allclose(batch["ret"],1.-2.*batch["place"]/7.,atol=1e-5)):
        raise ValueError("Grouped return targets or masks are inconsistent")
    take=np.random.default_rng(key).choice(size,quota,replace=False)
    sample={k:v[take] for k,v in batch.items()}
    del episodes,batch
    orders=[]
    randperm=torch.randperm
    def remember(*args,**kwargs):
        order=randperm(*args,**kwargs)
        orders.append(order.cpu().numpy())
        return order
    model.train()
    with patch.object(torch,"randperm",remember):
        metrics=ppo.ppo_update(model,opt,sample,cfg,torch.device("cuda"))
    used=int(metrics["updates"])*cfg.minibatch
    if len(orders)!=1 or not 0<used<=quota or metrics["skipped"] or not np.isfinite(list(metrics.values())).all():
        raise ValueError("Incomplete grouped PPO update")
    chosen=orders[0][:used]
    actions=sample["act"][chosen]
    costs=sample["feats"][chosen,11]
    paid=(actions==3)&(costs>0)
    return dict(used=used,paid=int(paid.sum()),free=int(((actions==3)&(costs==0)).sum()),
                paid_adv_positive=int((paid&(sample["adv"][chosen]>0)).sum()),
                paid_adv_negative=int((paid&(sample["adv"][chosen]<0)).sum()),
                tier3_plus=int((sample["feats"][chosen,10]>=.49).sum()),collected=size,cohorts=cohorts,ppo=metrics)


def run():
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with research.run_lock(RUN), research.run_lock(store.PARENT/"supervisor"):
        engine,bank,_,_,ref=train.field.inputs()
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.65)
        heads={s:read(dev.OUT.parent/f"weight-{s}-50000.json") for s in START}
        configs={s:replace(research.configuration(s),lr=.00010,lr_final=.00010,gamma=1.,lam=1.) for s in START}
        store.freeze(OUT/"protocol.json",dict(seeds=START,turns=TURNS,copies=COPIES,checkpoints=MILESTONES,parents=heads,
            sources={p.name:train.sha(p) for p in [Path(__file__),Path(ppo.__file__),Path(fnd.fork.__file__),Path(train.base.__file__)]},
            native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],configs={s:asdict(v) for s,v in configs.items()},
            root="current greedy deployment on fresh full-field games; take first learner decision of assigned turn; early death reverts to initial root",
            actor="four independent categorical trajectories from an identical restored native root and keyed opponent future; actor advantage raw terminal utility minus mean of the other three",
            critic="raw Monte Carlo final placement utility; learner sees its ordinary deployment observation only",
            gate="both seeds on the same normal-start development milestone have natural paid and positive mean rank gain over their own original parent"))
        identity=train.sha(OUT/"protocol.json")
        branches={}
        for s in START:
            head=heads[s]
            train.old.expect_sha(Path(head["path"]),head["sha256"])
            net=c.load_policy(head["path"],"cuda")
            opt=train.old.adamw(net,configs[s])
            path=RUN/str(s)/"progress.json"
            meta=read(path) if path.exists() else dict(used=0,iteration=0)
            if meta["used"]:
                if meta["identity"]!=identity:
                    raise ValueError("Grouped resume identity changed")
                train.old.expect_sha(Path(meta["resume"]),meta["sha"])
                saved=torch.load(meta["resume"],weights_only=True,map_location="cpu",mmap=True)
                if (saved["iteration"],saved["used"])!=(meta["iteration"],meta["used"]):
                    raise ValueError("Grouped resume counters disagree")
                net.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
            branches[s]=(net,opt,meta)
        while not (research.RUN/"pause.requested").exists():
            pending=[s for s in START if branches[s][2]["used"]<MILESTONES[-1]]
            if not pending:
                store.save_json(OUT/"completed.json",dict(seeds=list(START),added_per_seed=MILESTONES[-1]))
                return
            s=min(pending,key=lambda k:branches[k][2]["used"])
            net,opt,meta=branches[s]
            i=meta["iteration"]+1
            key=START[s]+(i-1)*10000
            tic=time.monotonic()
            quota=min(train.QUOTA,next(n for n in MILESTONES if n>meta["used"])-meta["used"])
            row=update(engine,bank,net,opt,configs[s],key,quota)
            used=meta["used"]+row["used"]
            if any(meta["used"]<n<used for n in MILESTONES):
                raise ValueError("Update skipped a milestone")
            dest=RUN/str(s)/f"resume-{i%2}.pt"
            store.durable(dest,lambda f:torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),used=used,iteration=i),f))
            row.update(seconds=time.monotonic()-tic,seed=s,iteration=i,cumulative=used)
            store.save_json(OUT/str(s)/f"update-{i:04d}.json",row)
            if used in MILESTONES:
                w=RUN/str(s)/f"policy-{used}.pt"
                store.durable(w,lambda f:torch.save(train.old.stage1.policy_blob(net,train.START+50_000+used),f))
                store.freeze(OUT/f"weight-{s}-{used}.json",dict(path=str(w),sha256=train.sha(w)))
            meta.update(used=used,iteration=i,identity=identity,sha=train.sha(dest),resume=str(dest),next_seed=key+10000)
            store.save_json(RUN/str(s)/"progress.json",meta)
            print(s,used,"paid",row["paid"],"positive/negative",row["paid_adv_positive"],row["paid_adv_negative"],flush=True)


if __name__=="__main__":
    run()
