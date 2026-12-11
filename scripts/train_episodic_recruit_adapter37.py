"""Antithetic parameter-space training of a public-observation recruit adapter on raw end ranks."""
import json
import math
import os
from pathlib import Path
import sys

import evaluate_operating_policy37 as dev

np, torch, exam, c, store = dev.np, dev.torch, dev.exam, dev.c, dev.store
L = exam.L
OUT=dev.research.OUT/"episodic-adapter-v1"
DIRECTIONS, REPEATS, GENERATIONS, DIM = 8, 8, 16, 26
SIGMA, LR = .7, .18
SEEDS = {19001:1530000000,29003:1540000000}
PAUSE = dev.research.RUN/"pause.requested"


def project(features, cards, logits, weights):
    """Apply one learned linear score adjustment per legal action, before greedy decoding."""
    if weights.shape!=(len(features),DIM):
        raise ValueError("Wrong adapter batch")
    def zone(name,width):
        return features[:,slice(*L.F[name])].reshape(len(features),-1,width)
    board=zone("board",L.MINION_F)
    shop=zone("shop",L.ITEM_F)
    hand=zone("hand",L.ITEM_F)
    gold,tier,price=features[:,7],features[:,10],features[:,11]
    filled=board[:,:,0].mean(1)
    context=np.stack([np.ones(len(features)),features[:,0]*2-1,tier*2-1,(gold-price),
                      features[:,5]+features[:,6]*.5-.6,filled-.5,price],axis=1)
    delta=np.zeros_like(logits)
    delta[:,L.A_UPGRADE]=np.sum(weights[:,:7]*context,axis=1)
    smaller=np.stack([np.ones(len(features)),tier,filled,gold],axis=1)
    delta[:,L.A_REFRESH]=np.sum(weights[:,7:11]*smaller,axis=1)
    delta[:,L.A_END]=np.sum(weights[:,11:15]*smaller,axis=1)
    def bodies(rows,offset):
        return np.log1p(np.maximum(0,rows[:,:,offset+1]+rows[:,:,offset+2]))
    sd=slice(L.A_BUY,L.A_SELL)
    owned=cards[:,slice(*L.C["board"])]
    hand_ids=cards[:,slice(*L.C["hand"])]
    offers=cards[:,slice(*L.C["shop"])]
    matching=(offers[:,:,None]==np.concatenate((owned,hand_ids),axis=1)[:,None,:]).sum(-1)
    delta[:,sd]=(weights[:,15,None]+weights[:,16,None]*shop[:,:,1]+weights[:,17,None]*bodies(shop,9)
                 + weights[:,18,None]*shop[:,:,13]+weights[:,19,None]*(matching>=2))
    delta[:,L.A_SELL:L.A_ACTIVATE]=(weights[:,20,None]+weights[:,21,None]*filled[:,None]
                                     +weights[:,22,None]*bodies(board,0))
    deploy=(weights[:,23,None]+weights[:,24,None]*hand[:,:,1]+weights[:,25,None]*bodies(hand,9))
    delta[:,L.A_PLAY:L.A_MAGNETIZE]=np.repeat(deploy,L.N_POS,axis=1)
    result=logits+delta
    if not np.array_equal(np.isfinite(result),np.isfinite(logits)):
        raise ValueError("Visible residual changed native/effective support")
    return result


def rollout(engine,bank,model,start,parameters,keep=False):
    count=len(parameters)
    env=exam.fnd.env_at(engine,count,start)
    seats=c.MappedSeats(env,bank,list(range(count)),[start]*count)
    filt=c.action_filter(model,env.n_slots)
    live=np.ones(count,bool)
    ranks=np.zeros(count,np.int64)
    paid=np.zeros(count,np.int64)
    free=np.zeros(count,np.int64)
    rows=[dict(native_seed=c.orjson.loads(env.save(i))["game"]["seed"],actions=[],upgrades=[],end_turn=[]) for i in range(count)] if keep else []
    for tick in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        if len(own):
            lanes=own//8
            masks,scores=c.policy_scores(model,obs,own,filt)
            f=obs["features"][own]
            scores=project(f,obs["cards"][own],scores,parameters[lanes])
            a=scores.argmax(1)
            if not masks[np.arange(len(a)),a].all():
                raise ValueError("Invalid adapter choice")
            actions[own]=a
            filt.record(own,a)
            paid[lanes]+=(a==3)&(f[:,11]>0)
            free[lanes]+=(a==3)&(f[:,11]==0)
            if keep:
                for j,lane in enumerate(lanes):
                    row=rows[lane]
                    turn=int(round(float(f[j,0])*20))
                    if a[j]==3:
                        row["upgrades"].append(dict(decision=len(row["actions"]),turn=turn,price=int(round(float(f[j,11])*10))))
                    if a[j]==0:
                        row["end_turn"].append(dict(turn=turn,tier=int(round(float(f[j,10])*6))))
                    row["actions"].append(int(a[j]))
        done,info=c.step(env,live,actions,obs)
        for lane in done:
            ranks[lane]=int(info["placement"][lane*8])
            if keep:
                rows[lane]["placement"]=int(ranks[lane])
        if not live.any():
            if not ((ranks>=1)&(ranks<=8)).all():
                raise ValueError("Incomplete native terminals")
            return ranks,paid,free,rows
    raise RuntimeError("Incomplete generation")


def fit(engine,bank,models,seed,g):
    path=OUT/str(seed)
    prev=dev.research.train.base.read(path/f"gen-{g-1:03d}.json") if g>1 else None
    w=np.asarray(prev["weights"] if prev else np.zeros(DIM))
    m=np.asarray(prev["m"] if prev else np.zeros(DIM))
    v=np.asarray(prev["v"] if prev else np.zeros(DIM))
    key=SEEDS[seed]+10000*g
    rng=np.random.default_rng(key)
    noise=rng.normal(size=(DIRECTIONS,DIM))
    dirs=np.repeat(noise,REPEATS,axis=0)
    ranks1,paid1,_,_=rollout(engine,bank,models[seed],key,w+SIGMA*dirs)
    ranks2,paid2,_,_=rollout(engine,bank,models[seed],key,w-SIGMA*dirs)
    diff=(ranks2-ranks1).reshape(DIRECTIONS,REPEATS).mean(1)
    grad=(diff[:,None]*noise).mean(0)/(2*SIGMA)
    m=.9*m+.1*grad
    v=.99*v+.01*grad**2
    step=LR*(m/(1-.9**g))/(np.sqrt(v/(1-.99**g))+1e-8)
    w=w+step
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite adapter")
    row=dict(seed=seed,generation=g,start=key,weights=w.tolist(),m=m.tolist(),v=v.tolist(),
             direction_rank_difference=diff.tolist(),positive_ranks=ranks1.tolist(),negative_ranks=ranks2.tolist(),
             paired_paid=[int(paid1.sum()),int(paid2.sum())],gradient_norm=float(np.linalg.norm(grad)))
    store.freeze(path/f"gen-{g:03d}.json",row)
    print(f"{seed} generation {g}: {len(ranks1)} new paired lobbies, rank change by direction {diff.tolist()}",flush=True)


def evaluate(engine,bank,model,seed,g):
    path=OUT/str(seed)
    w=np.asarray(dev.research.train.base.read(path/f"gen-{g:03d}.json")["weights"] if g else np.zeros(DIM))
    rows=[]
    for b in dev.BLOCKS:
        if PAUSE.exists():
            return
        dest=path/f"dev-{g:03d}-{b}.json.gz"
        if not dest.exists():
            _,_,_,records=rollout(engine,bank,model,b,np.tile(w,(32,1)),True)
            c.gzip_write(dest,records)
        rows.extend(c.read_gz(dest))
    metrics=dev.score(rows)
    metrics["vs_parent"]={}
    for label in [f"parent-{s}" for s in SEEDS]+[f"50000-{seed}"]:
        ref=sum([c.read_gz(dev.OUT/label/f"{b}.json.gz") for b in dev.BLOCKS],[])
        if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in ref]:
            raise ValueError("Mismatched adapter development window")
        if not g and label.startswith("50000") and any(r["actions"]!=a["actions"] or r["placement"]!=a["placement"]
                                                      for r,a in zip(rows,ref,strict=True)):
            raise ValueError("Zero residual changed closed-loop policy")
        delta=np.array([a["placement"]-r["placement"] for r,a in zip(rows,ref,strict=True)])
        ci=np.quantile(np.random.default_rng(1591000000).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
        metrics["vs_parent"][label]=dict(gain=float(delta.mean()),fixed_bank_95=ci.tolist())
    store.freeze(path/f"evaluation-{g:03d}.json",metrics)
    print(f"{seed} generation {g} development: {metrics}",flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with dev.research.run_lock(OUT):
        engine,bank,_,_,ref=dev.research.train.field.inputs()
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.25)
        sources={s:dev.research.train.base.read(dev.OUT.parent/f"weight-{s}-50000.json") for s in SEEDS}
        store.freeze(OUT/"protocol.json",dict(source_sha=dev.research.train.sha(Path(__file__)),sources=sources,
                     seeds=SEEDS,noise_sigma=SIGMA,lr=LR,adam_betas=[.9,.99],directions=DIRECTIONS,repeats=REPEATS,
                     generations=GENERATIONS,checkpoints=[0,8,16],train_bank=ref["replay_banks"]["warmstart"],
                     inputs="visible own stats, action/entity features, and the frozen deployable 50k policy",
                     reward="native terminal rank difference within an antithetic common-lobby pair",dev_blocks=dev.BLOCKS,
                     dev_gate="both training seeds have natural paid and positive mean gain vs own parent at the same checkpoint"))
        models={}
        for s,meta in sources.items():
            dev.research.train.old.expect_sha(Path(meta["path"]),meta["sha256"])
            models[s]=c.load_policy(meta["path"],"cuda")
        for g in range(GENERATIONS+1):
            for s in SEEDS:
                if PAUSE.exists():
                    return
                root=OUT/str(s)
                if g and not (root/f"gen-{g:03d}.json").exists():
                    fit(engine,bank,models,s,g)
                if g in (0,8,16) and not (root/f"evaluation-{g:03d}.json").exists():
                    evaluate(engine,bank,models[s],s,g)
        store.save_json(OUT/"completed.json",dict(generations=GENERATIONS,seeds=list(SEEDS)))


if __name__=="__main__":
    main()
