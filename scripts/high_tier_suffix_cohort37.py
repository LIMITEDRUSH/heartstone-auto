"""Acquire live early-investment states and train only their autonomous native suffixes."""
from collections import Counter
from dataclasses import replace
import sys

import opening_economy37 as econ
import train_anchored_recruit37 as base

np,torch,mix,c,train=base.np,base.torch,base.mix,base.c,base.train
fnd=mix.dev.exam.fnd


def tally_sources(seats,order,counter):
    draw=seats.draw
    def tracked(lane,episode,seat,turn,label,count):
        i=draw(lane,episode,seat,turn,label,count)
        if label=="board":
            t=turn if turn in order else min(order,key=lambda k:(abs(k-turn),-k))
            counter[order[t][i]]+=1
        return i
    seats.draw=tracked


def capture(engine,field,guide,score,key,n):
    if n%4:
        raise ValueError("Unbalanced handoff cohort")
    key=fnd.keyed("high-tier-training-prefix",key)
    env=fnd.env_at(engine,n,key)
    seats=c.MappedSeats(env,field[0],list(range(n)),[key]*n)
    prefix_sources=Counter()
    tally_sources(seats,field[1],prefix_sources)
    filt=c.action_filter(guide,env.n_slots)
    cutoff=np.random.default_rng(key).permutation([3,5,7,7]*(n//4))
    roots={};fallback={};controlled=np.zeros(n,int);paid=np.zeros(n,int)
    prefix_tiers=np.zeros(n,int)
    live=np.ones(n,bool)
    for _ in range(2000):
        obs,own,act=c.observation(env,seats,live)
        if len(own):
            f=obs["features"][own];ids=obs["cards"][own]
            lanes=own//8
            mask,logits=c.policy_scores(guide,obs,own,filt)
            chosen=score(f,ids,logits,lanes).argmax(1)
            t=np.rint(20*f[:,0]).astype(int)
            for j,lane in enumerate(lanes):
                lane=int(lane)
                if lane not in fallback or t[j]>=cutoff[lane]:
                    seal=c.seal_lane(env,lane,filt,seats)
                    visible=[c.array_sha(x) for x in (f[j],ids[j],obs["action_mask"][own[j]],mask[j])]
                    item=(seal,visible,int(t[j]),bool(t[j]<cutoff[lane]))
                    if lane not in fallback:
                        if t[j]>1:
                            raise ValueError("Missing original cold state")
                        fallback[lane]=item
                    if t[j]>=cutoff[lane]:
                        roots[lane]=item;live[lane]=False
                        prefix_tiers[lane]=round(6*f[j,10])
            take=live[lanes]
            idx=own[take];a=chosen[take]
            controlled[lanes[take]]+=1
            paid[lanes[take]]+=(a==3)&(f[take,11]>0)
            act[idx]=a
            filt.record(idx,a)
        if live.any():
            done,_=c.step(env,live,act,obs)
            for lane in done:
                roots[int(lane)]=fallback[int(lane)]
        if not live.any():
            break
    if len(roots)!=n:
        raise ValueError("Missing curriculum handoff states")
    return roots,dict(prefix_seed=key,requested_turns=cutoff.tolist(),prefix_tiers=prefix_tiers.tolist(),
        guide_decisions=controlled.tolist(),guide_paid=paid.tolist(),prefix_sources=dict(prefix_sources))


def collect(engine,cfg,model,guide,score,field,key,n=32):
    roots,log=capture(engine,field,guide,score,key,n)
    local=replace(cfg,seed=key,n_games=n,snapshot_seats=tuple(range(1,8)),decisions_per_iter=sys.maxsize)
    col=train.base.season_collector(local,torch.device("cuda"))
    env=col.env=train.base.TerminalLedger(col.env,local)
    seats=col.library_seats=c.MappedSeats(env,field[0],list(range(n)),[key]*n)
    suffix_sources=Counter()
    tally_sources(seats,field[1],suffix_sources)
    filt=col.filter=c.action_filter(model,env.n_slots)
    if tuple(env.controlled)!=tuple(range(8)) or not np.array_equal(np.flatnonzero(col.learner),np.arange(0,n*8,8)):
        raise ValueError("Only seat zero may optimize the suffix")
    manifest=[]
    for lane in range(n):
        seal,visible,turn,cold=roots[lane]
        native=seal["native"]
        original=c.lane_hash(seal)
        future=fnd.keyed("high-tier-training-suffix",key,lane)
        game={**native["game"],"rng":{"s":[fnd.keyed("high-tier-future",future,j) for j in range(4)]}}
        fork={**seal,"native":{**native,"game":game},"sampler_seed":future}
        seats.draw_seeds[lane]=future
        installed=fnd.fork.install(env,lane,fork,seats,filt)
        manifest.append(dict(lane=lane,native_id=game["seed"],root=original,suffix_hash=installed,future=future,
                             visible=visible,turn=turn,cold_fallback=cold))
    if len({m["native_id"] for m in manifest})!=n:
        raise ValueError("Duplicate lobby in training cohort")
    col.obs=env.observe()
    idx=np.arange(n)*8
    effective=filt.apply(col.obs["features"][idx],col.obs["action_mask"][idx],idx)
    for lane,slot in enumerate(idx):
        visible=[c.array_sha(x) for x in (col.obs["features"][slot],col.obs["cards"][slot],
                                         col.obs["action_mask"][slot],effective[lane])]
        if not col.obs["ready"][slot] or visible!=manifest[lane]["visible"]:
            raise ValueError("Post-cutoff observation or legal masks differ")
    episodes,_=col.collect(model)
    if (len(episodes)!=n or len(env.completed)!=n or any(col.open) or col.rejected or col.dropped or col.n_forced
            or env.active.any() or col.n_actions!=sum(len(t) for t,_ in episodes)):
        raise ValueError("Incomplete autonomous suffix")
    for (steps,rank),(lane,place,reward) in zip(episodes,env.completed,strict=True):
        v=manifest[lane]["visible"]
        if (c.array_sha(steps[0][0])!=v[0] or rank!=place or any(t[6] for t in steps[:-1])
                or any(t[7] for t in steps) or not np.isclose(steps[-1][6],reward)
                or not np.isclose(reward,train.ppo.linear_reward(rank))):
            raise ValueError("A prefix, invalid return, or scripted action entered the training suffix")
    return episodes,dict(**log,roots=manifest,source_draws=dict(suffix_sources),seed=key,replay_seats=7,
                         placement_hist=np.bincount([r for _,r in episodes],minlength=9)[1:].tolist())


def add_round_returns(episodes):
    result=[];wins=observed=0;shaped=[]
    for steps,rank in episodes:
        end=list(steps[-1])
        if not np.isclose(end[6],base.REWARD[rank-1]/1.60) or any(t[6] for t in steps[:-1]):
            raise ValueError("Unexpected original terminal utility")
        end[6]*=.75
        adjusted=[*steps[:-1],tuple(end)]
        total=0
        for i in range(1,len(steps)):
            t=round(float(steps[i-1][0][0])*20)
            new=round(float(steps[i][0][0])*20)
            if t not in range(6,14) or new!=t+1:
                continue
            won,lost=steps[i][0][27:29]
            if won not in (0,1) or lost not in (0,1) or won+lost>1:
                raise ValueError("Unexpected observed previous-combat result")
            observed+=1
            if won:
                step=list(adjusted[i-1]);step[6]+=.25/8
                adjusted[i-1]=tuple(step);total+=1;wins+=1
        reward=sum(t[6] for t in adjusted)
        if not -.75<=reward<=1.000001 or total>8:
            raise ValueError("Shaped target exceeds critic range")
        shaped.append(reward);result.append((adjusted,rank))
    return result,dict(observed_rounds=observed,wins_followed_by_next_recruit=wins,
                       total_bonus=wins*.25/8,mean_episode_utility=float(np.mean(shaped)))
