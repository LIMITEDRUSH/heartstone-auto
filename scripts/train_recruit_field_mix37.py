"""Train natural recruitment on a mixture of full-rules opponent fields and audit transfer."""
from collections import Counter
from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import sys
import time
from unittest.mock import patch

import operating_rollout37 as games

dev,c,np=games.dev,games.c,games.np
research,torch,store=dev.research,dev.torch,dev.store
train=research.train
OUT=research.OUT/"field-mix-v1"
RUN=research.RUN.parent/"field-mix-v1"
SEEDS={19001:1_421_000_000,29003:1_431_000_000}
CHECKPOINTS=(100_000,300_000,600_000)
DEV_BLOCKS=tuple(1_442_000_000+i*64 for i in range(6))
read=train.base.read


class FieldSeats(c.RecordedSeats):
    def __init__(self,env,n,bank,source_order,key):
        super().__init__(env,tuple(range(1,1+n)),bank,key)
        self.order=source_order
        self.seen=Counter()

    def draw(self,game,episode,seat,turn,label,count):
        index=super().draw(game,episode,seat,turn,label,count)
        if label=="board":
            t=turn if turn in self.bank else min(self.turns,key=lambda k:(abs(k-turn),-k))
            self.seen[self.order[t][index]]+=1
        return index


def fields(bank,raw):
    sources=sorted(raw["source_games"],key=lambda g:hashlib.sha256(("field-mix-v1/"+g).encode()).digest())
    groups=[sources[i::6] for i in range(6)]
    members={}
    for row in raw["rows"]:
        members.setdefault(row["turn"],[]).append(row)
    if set(members)!=set(bank):
        raise ValueError("Training source mapping incomplete")
    result=[]
    for include in [sources]+groups:
        use=set(include)
        pool,order={},{}
        for turn,rows in members.items():
            pairs=[(entry,row["game"]) for row,entry in zip(rows,bank[turn],strict=True) if row["game"] in use]
            if pairs:
                pool[turn],order[turn]=map(list,zip(*pairs))
        result.append((pool,order))
    return result,groups


def cohort(model,cfg,n,field,key):
    local=replace(cfg,seed=key,n_games=32,snapshot_seats=tuple(range(1,n+1)),decisions_per_iter=sys.maxsize)
    col=train.base.season_collector(local,torch.device("cuda"))
    env=col.env=train.base.TerminalLedger(col.env,local)
    if tuple(env.controlled)!=(0,*local.snapshot_seats) or not np.array_equal(
            np.flatnonzero(col.learner),np.arange(0,env.n_slots,1+n)):
        raise ValueError("Unexpected training roster")
    seats=col.library_seats=FieldSeats(env,n,*field,key)
    col.filter=c.action_filter(model,env.n_slots)
    col.obs=env.observe()
    eps,_=col.collect(model)
    if (len(eps)!=local.n_games or len(env.completed)!=len(eps) or col.rejected or col.n_forced or col.dropped
            or any(col.open) or env.active.any() or not seats.seen
            or col.n_actions!=sum(len(steps) for steps,_ in eps)):
        raise ValueError("Failed cold-start episode accounting")
    for (steps,rank),(_,other,reward) in zip(eps,env.completed,strict=True):
        if (rank!=other or not np.isclose(train.ppo.linear_reward(rank),reward) or not np.isclose(steps[-1][6],reward)
                or any(t[6] for t in steps[:-1]) or any(t[7] for t in steps)):
            raise ValueError("Unexpected terminal target or forced action")
    return eps,dict(seed=key,replay_seats=n,source_draws=dict(seats.seen),
                    placement_hist=np.bincount([r for _,r in eps],minlength=9)[1:].tolist())


def update(net,opt,cfg,pools,key,iteration,quota):
    train.old.stage1.set_seed(key)
    net.eval()
    sampled,logs=[],[]
    for arm,n in enumerate((1,7)):
        eps=[]
        count=0
        b=0
        # Both rosters see the full training bank and each disjoint source group in successive updates.
        field=0 if iteration%2==1 else 1+(iteration//2-1)%6
        while count<quota//2:
            start=key+arm*4000+b*64
            if b*64>=3900:
                raise ValueError("Cohort exceeded reserved seed window")
            e,r=cohort(net,cfg,n,pools[field],start)
            r["source_field"]=field
            eps.extend(e)
            count+=sum(len(t) for t,_ in e)
            logs.append(r)
            b+=1
        batch=train.ppo.build_batch(eps,cfg.gamma,cfg.lam)
        take=np.random.default_rng(key+arm).choice(count,quota//2,replace=False)
        sampled.append({k:v[take] for k,v in batch.items()})
        del eps,batch
    batch={k:np.concatenate([p[k] for p in sampled]) for k in sampled[0]}
    del sampled
    if not batch["train_pi"].all() or not batch["mask"][np.arange(quota),batch["act"]].all():
        raise ValueError("Invalid on-policy sample")
    perms=[]
    randperm=torch.randperm
    def track(*args,**kwargs):
        out=randperm(*args,**kwargs)
        perms.append(out.cpu().numpy())
        return out
    net.train()
    with patch.object(torch,"randperm",track):
        metrics=train.ppo.ppo_update(net,opt,batch,cfg,torch.device("cuda"))
    used=int(metrics["updates"])*cfg.minibatch
    if len(perms)!=1 or not 0<used<=quota or metrics["skipped"] or not np.isfinite(list(metrics.values())).all():
        raise ValueError("Incomplete field mix optimization")
    inds=perms[0][:used]
    exposure={}
    for arm,n in enumerate((1,7)):
        idx=inds[(inds//(quota//2))==arm]
        actions,feats=batch["act"][idx],batch["feats"][idx]
        paid=(actions==3)&(feats[:,11]>0)
        buys=(actions>=games.L.A_BUY)&(actions<games.L.A_SELL)
        shop=feats[buys,slice(*games.L.F["shop"])].reshape((-1,games.L.N_SHOP,games.L.ITEM_F))
        offers=shop[np.arange(len(shop)),actions[buys]-games.L.A_BUY]
        exposure[n]=dict(used=len(idx),paid=int(paid.sum()),free=int(((actions==3)&(feats[:,11]==0)).sum()),
                         late_decisions=int((feats[:,0]>.549).sum()),tier3_plus=int((feats[:,10]>=.49).sum()),
                         tier3_plus_minions_bought=int(((offers[:,1]>0)&(offers[:,13]>=.49)).sum()))
    return dict(used=used,cohorts=logs,exposure=exposure,ppo=metrics)


def evaluate(engine,bank,s,tag,model):
    path=OUT/"dev"/f"{tag}-{s}"
    if (path/"metrics.json").exists():
        return True
    data=[]
    for key in DEV_BLOCKS:
        if (research.RUN/"pause.requested").exists():
            return False
        p=path/f"{key}.json.gz"
        if not p.exists():
            _,_,rows=games.rollout(engine,bank,model,key,32,trace=True)
            c.gzip_write(p,rows)
        data.extend(c.read_gz(p))
    stats=dev.score(data)
    if tag!="parent":
        stats["vs_parent"]={}
        for parent in SEEDS:
            controls=sum((c.read_gz(OUT/"dev"/f"parent-{parent}"/f"{b}.json.gz") for b in DEV_BLOCKS),[])
            if [r["native_seed"] for r in data]!=[r["native_seed"] for r in controls]:
                raise ValueError("Unpaired field mix development audit")
            delta=np.array([b["placement"]-a["placement"] for a,b in zip(data,controls,strict=True)])
            ci=np.quantile(np.random.default_rng(1442200000).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
            stats["vs_parent"][f"parent-{parent}"]=dict(gain=float(delta.mean()),fixed_bank_95=ci.tolist())
    store.freeze(path/"metrics.json",stats)
    print(tag,s,"normal starts",stats["rank"],stats["paid_games"],flush=True)
    return True


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    with research.run_lock(RUN),research.run_lock(store.PARENT/"supervisor"):
        engine,bank,_,originals,ref=train.field.inputs()
        pools,groups=fields(bank,read(c.direct.pilot.DATA/"banks/train.json"))
        heads={s:read(dev.OUT.parent/f"weight-{s}-50000.json") for s in SEEDS}
        cfgs={s:research.configuration(s) for s in SEEDS}
        store.freeze(OUT/"protocol.json",dict(code=train.sha(Path(__file__)),rollout=train.sha(Path(games.__file__)),bank=ref["replay_banks"]["warmstart"],
            seeds=SEEDS,initial=heads,parents={s:v[1] for s,v in originals.items()},configs={s:asdict(v) for s,v in cfgs.items()},
            source_groups=groups,rosters=[1,7],effective_decisions_per_update=[5000,5000],native=engine.build_info()["source_hash"],
            training="alternate whole bank and six disjoint source groups; one learning seat, ordinary native scripted seats fill remaining opponent slots; paid is always autonomous; raw terminal placement",
            checkpoints=CHECKPOINTS,development_starts=DEV_BLOCKS,assessment="192 new ordinary seven-recorded full-field games per frozen policy; no evaluation opponents weakened",
            screen="both seeds paid and improve on own parent, equal mean gain at least 0.10 before 40-source development",
            continuation="review at 100k and 300k; stop early if neither transferable ranking nor additional late/high-tier learning opportunities justify scaling"))
        identity=train.sha(OUT/"protocol.json")
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.65)
        for s,(p,_) in originals.items():
            if not (OUT/"dev"/f"parent-{s}"/"metrics.json").exists():
                if not evaluate(engine,bank,s,"parent",c.load_policy(p,"cuda")):
                    return
        branches={}
        for s in SEEDS:
            h=heads[s]
            train.old.expect_sha(Path(h["path"]),h["sha256"])
            net=c.load_policy(h["path"],"cuda")
            if not evaluate(engine,bank,s,"initial",net):
                return
            opt=train.old.adamw(net,cfgs[s])
            p=RUN/str(s)/"progress.json"
            state=read(p) if p.exists() else dict(used=0,iteration=0)
            if state["used"]:
                if state["identity"]!=identity:
                    raise ValueError("Field-mix protocol changed")
                train.old.expect_sha(Path(state["resume"]),state["sha"])
                blob=torch.load(state["resume"],weights_only=True,map_location="cpu",mmap=True)
                if (blob["iteration"],blob["used"])!=(state["iteration"],state["used"]):
                    raise ValueError("Field-mix checkpoint mismatch")
                net.load_state_dict(blob["model"])
                opt.load_state_dict(blob["optimizer"])
            branches[s]=net,opt,state
        while not (research.RUN/"pause.requested").exists() and not (OUT/"retired.json").exists():
            for s,(net,opt,state) in branches.items():
                if state["used"] in CHECKPOINTS and not evaluate(engine,bank,s,state["used"],net.eval()):
                    return
            remaining=[s for s in SEEDS if branches[s][2]["used"]<CHECKPOINTS[-1]]
            if not remaining:
                store.freeze(OUT/"completed.json",dict(effective=CHECKPOINTS[-1],seeds=list(SEEDS)))
                return
            s=min(remaining,key=lambda k:branches[k][2]["used"])
            net,opt,state=branches[s]
            i=state["iteration"]+1
            key=SEEDS[s]+(i-1)*10000
            quota=min(train.QUOTA,next(n for n in CHECKPOINTS if n>state["used"])-state["used"])
            before=time.monotonic()
            row=update(net,opt,cfgs[s],pools,key,i,quota)
            used=state["used"]+row["used"]
            dest=RUN/str(s)/f"resume-{i%2}.pt"
            store.durable(dest,lambda f:torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),used=used,iteration=i),f))
            if used in CHECKPOINTS:
                policy=RUN/str(s)/f"policy-{used}.pt"
                store.durable(policy,lambda f:torch.save(train.old.stage1.policy_blob(net,train.START+50000+used),f))
                store.freeze(OUT/f"weight-{s}-{used}.json",dict(path=str(policy),sha256=train.sha(policy)))
            row.update(seed=s,iteration=i,total=used,seconds=time.monotonic()-before)
            store.save_json(OUT/str(s)/f"update-{i:04d}.json",row)
            state.update(identity=identity,used=used,iteration=i,next_seed=key+10000,resume=str(dest),sha=train.sha(dest))
            store.save_json(RUN/str(s)/"progress.json",state)
            print(s,used,row["exposure"],flush=True)


if __name__=="__main__":
    main()
