"""Compare public and training-only central value baselines at the same pre-action native states."""
import argparse
from pathlib import Path

import qualify_public_standings37 as public
import continue_public_standing_ppo37 as recover

d,r,c,mix,np,L,store=public.data,public.r,public.c,public.mix,public.np,public.L,public.store
OUT=mix.research.OUT/"central-critic-qualification-v1"
TURNS=public.TURNS
SHAPE=(7,7,L.MINION_F)


def summary(boards,live,next_mask,own_body):
    # One row per other seat. Aggregate only living seats. Ghost has no named
    # live row; retain a zero next row and a separate missing flag in that case.
    body=np.maximum(boards[:,:,1],0).sum(1)+np.maximum(boards[:,:,2],0).sum(1)
    power=np.log1p(10*body)/7
    cnt=boards[:,:,0].sum(1)/7
    alive=power[live]
    if not len(alive):raise ValueError("Expected a live opponent")
    next_power=power[next_mask];next_fill=cnt[next_mask]
    return [float(x) for x in (alive.min(),alive.mean(),np.median(alive),alive.max(),alive.std(),
        np.mean(alive>own_body),np.mean(cnt[live]),np.mean(cnt[live]>0),bool(len(next_power)),
        next_power[0] if len(next_power) else 0.,next_fill[0] if len(next_fill) else 0.)]


def fields(observation,index):
    f=observation["features"][index]
    own,standing=public.features(f)
    opponents=f[slice(*L.F["opp"])].reshape(7,9)
    live=(opponents[:,0]>0)&(opponents[:,1]>0)
    upcoming=live&(opponents[:,8]>0)
    visible=f[slice(*L.F["opp_board"])].reshape(SHAPE)
    current=observation["features"][index+1:index+8,slice(*L.F["board"])].reshape(SHAPE)
    return own+standing+summary(visible,live,upcoming,own[9]),summary(current,live,upcoming,own[9])


def first_sample(meta):
    file=Path(meta["arrays"])
    r.train.old.expect_sha(file,meta["sha256"])
    with np.load(file) as a:
        tag=a["tag"];side=a["side"];act=a["act"]
        # Heroselect and target prompts excluded exactly as they are for the projected action-family scores.
        f=a["f"];ok=(side==0)&np.isin(tag[:,1],TURNS)&(f[:,1]==0)&(f[:,L.F["pending"][0]]>0)
        selected={}
        for j in np.flatnonzero(ok):
            i,t,k=map(int,tag[j]);selected.setdefault((i,t),j)
        chosen=np.array(list(selected.values()),dtype=int)
        z=a["reference"][chosen].astype(float)
        p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        aa=act[chosen].astype(int);at=p[np.arange(len(aa)),aa]
        weight=1-2*at+(p*p).sum(1)
        return {(int(i),int(k)):(int(t),int(a),float(w)) for (i,t,k),a,w in zip(tag[chosen],aa,weight,strict=True)}


def replay(engine,field,s,block):
    receipt=d.OUT/str(s)/f"block-{block:03d}.json"
    meta=mix.read(receipt);tape=receipt.with_suffix(".json.gz")
    r.train.old.expect_sha(tape,meta["tapes_sha256"])
    rows=c.read_gz(tape)["games"][0];key=meta["key"];n=len(rows)
    env=engine.BatchEnv(n,seed=key,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=1)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    native=[c.orjson.loads(env.save(i))["game"]["seed"] for i in range(n)]
    if native!=[q["native_seed"] for q in rows]:raise ValueError("Different replay root")
    requested=first_sample(meta)
    live=np.ones(n,bool);steps=np.zeros(n,int);last=np.zeros(n,int);records=[[] for _ in rows]
    with recover.deferred_opponent_discover():
        for _ in range(4000):
            obs,own,moves=c.observation(env,seats,live)
            for j in own:
                i=int(j)//8;k=steps[i];a=rows[i]["actions"][k];f=obs["features"][j]
                last[i]=int(round(20*f[0]))
                if (i,k) in requested:
                    t,old,w=requested.pop((i,k))
                    if t!=last[i] or a!=old:raise ValueError("Current action or turn shifted")
                    common,extra=fields(obs,j)
                    if block==0 and i==0:
                        # Independently verify the exact physical current boards read
                        # from the seven other seats before submitting this action.
                        game=c.orjson.loads(env.save(i))["game"]
                        for seat in range(1,8):
                            board=game["players"][seat]["board"]
                            seen=obs["features"][j+seat,slice(*L.F["board"])].reshape(7,L.MINION_F)
                            if len(board)!=int(seen[:,0].sum()) or any(
                                round(10*seen[h,1])!=m["atk"] or round(10*seen[h,2])!=m["hp"] for h,m in enumerate(board)):
                                raise ValueError("Other-seat current view and actual stored board differ")
                    records[i].append(dict(turn=t,index=int(k),public=common,private=extra,score_norm2=w))
                steps[i]+=1;moves[j]=a
            done,info=c.step(env,live,moves,obs)
            if any(int(info["placement"][8*i])!=rows[i]["placement"] or steps[i]!=len(rows[i]["actions"])
                   or seats.exposures[i]!=rows[i]["sources"] for i in done):
                raise ValueError("Archived actions, placements or source draws differ")
            if not live.any():break
    if live.any() or requested:raise ValueError("Incomplete replay or missing selected pre-action state")
    return [dict(root=h,rank=g["placement"],last=int(t),states=x) for h,g,t,x in zip(native,rows,last,records,strict=True)]


def matrices(blocks,privileged):
    x=[];y=[];weight=[];cluster=[]
    for row in blocks:
        for g in row:
            u=-g["rank"]+2.1*(g["rank"]==1)
            for v in g["states"]:
                z=np.array(v["public"]+(v["private"] if privileged else [0.]*len(v["private"])))
                x.append(np.kron(np.equal(TURNS,v["turn"]),np.r_[1.,z,z*z]))
                y.append([u,g["rank"],float(g["last"]<v["turn"]+2 and g["rank"]!=1)])
                weight.append(v["score_norm2"]);cluster.append(g["root"])
    return np.asarray(x),np.asarray(y),np.asarray(weight),np.asarray(cluster,dtype=np.uint64)


def fit(blocks,private):
    x,y,_,_=matrices(blocks,private)
    return np.linalg.solve(x.T@x+2*np.eye(x.shape[1]),x.T@y).tolist()


def evaluate(blocks,models):
    values=[]
    for role in ("public","central"):
        x,y,w,h=matrices(blocks,role=="central")
        pred=np.clip(x@np.array(models[role]),[-8,1,0],[1.1,8,1])
        err=(pred-y)**2;met=np.column_stack((w*err[:,0],err))
        values.append(np.array([met[h==root].mean(0) for root in np.unique(h)]))
    a,b=values;idx=np.random.default_rng(378621).integers(len(a),size=(8000,len(a)))
    reduce=1-b.mean(0)/a.mean(0)
    ci=np.quantile(1-b[idx].mean(1)/a[idx].mean(1),[.025,.975],axis=0).T
    return dict(assigned=sum(map(len,blocks)),represented=len(a),states=len(h),public=a.mean(0).tolist(),
                central=b.mean(0).tolist(),relative_reduction=reduce.tolist(),interval=ci.tolist(),
                qualifies=bool(reduce[0]>=.03 and ci[0,0]>0 and reduce[2]>0 and reduce[3]>=0))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,_,_,ref=r.train.field.inputs()
        fs,_=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))
        parts=mix.read(mix.research.OUT/"outcome-batch-support-v1/protocol.json")["parts"]
        store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),common=r.train.sha(Path(public.__file__)),
            bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],parts=parts,
            predecessor=r.train.sha(public.OUT/"qualified.json"),input_traces=r.train.sha(d.OUT/"data-protocol.json"),
            question="Can a centralized training-only baseline remove otherwise unpredictable terminal return variation in the actual 37.2 opponent sampler? The former standings study compared visible player/leaderboard summaries and used the forecast in the actor. Here the actor is not changed and the stronger public comparator includes last known opponent warbands.",
            features="Same current own & standings and legal observer-view warbands in both arms. Central alone reads seven opponents' own contemporaneous board snapshots, reduced to living and announced-next warband strength/size. No RNG, future combat, terminal result, source id, alternate action, deck or seed in regressors. Capture immediately before the actual accepted learning action after opponent preparation. Privileged tensors only in the offline critic archive. Any later PPO comparator must export identical public-only actor signatures.",
            labels="Within each side-0 original normal game, first sampled nonsingleton nonprompt action on each of turns 6,8,10,12. Reproduce complete source draws, native actions and final rank. Freeze opponent-only fields before action. Cases without a qualifying observation remain in the assigned denominator. Rank, -rank+2.1*first and elimination before T+2 are separate regression targets. Identical turn-specific linear+square ridge (penalty 2). Verify archived probability of accepted action through native trace alignment.",
            primary="Held root-equal squared terminal-utility residual weighted by exact squared score norm in flat action-logit coordinates (1-2p(a)+sum p^2). This is a one-decision second-moment proxy for policy-gradient noise, not the variance of a full-network episodic update, and not improved rank. Report unweighted utility MSE, raw-rank MSE, and T+2 Brier. Use the archived field-balanced 24/24 complete blocks per training seed. Lock both regressions before evaluating held data. Paired bootstrap over independent roots conditional on the source library.",
            gate="Both seeds >=3% primary reduction with positive paired 95% lower bound, lower raw-rank MSE and non-worsening T+2 Brier. Authorizes testing asymmetric critic PPO on natural games only. No privileged policy input or changing deployment evaluation."))
        if mode=="register":return
        for i in range(48):
            for s in d.SEEDS:
                if (mix.research.RUN/"pause.requested").exists():return
                dest=OUT/str(s)/f"block-{i:03d}.json.gz"
                if not dest.exists():
                    rows=replay(engine,fs[0 if i%2==0 else 1+(i//2)%6],s,i)
                    c.gzip_write(dest,rows);print(s,i,sum(len(q["states"]) for q in rows),flush=True)
            if mode=="engineering":return
        models={};held_blocks={}
        for s in d.SEEDS:
            fit_blocks,held=[[c.read_gz(OUT/str(s)/f"block-{i:03d}.json.gz") for i in part] for part in parts]
            roots=[q["root"] for block in fit_blocks+held for q in block]
            if len(set(roots))!=1536 or len(roots)!=1536:raise ValueError("Duplicated or missing native origin")
            models[s]={role:fit(fit_blocks,role=="central") for role in ("public","central")}
            held_blocks[s]=held
        store.freeze(OUT/"locked.json",models)
        res={s:evaluate(held_blocks[s],models[s]) for s in d.SEEDS}
        store.freeze(OUT/"results.json",dict(columns=["score_weighted_utility","utility_mse","rank_mse","two_turn_brier"],
                                             by_seed=res,qualifies=all(q["qualifies"] for q in res.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("register","engineering","run"))
    main(p.parse_args().mode)
