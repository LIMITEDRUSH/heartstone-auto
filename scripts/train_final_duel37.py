"""Train late operations against a full-strength recorded finalist and compare ordinary closed-loop play."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
import time
from unittest.mock import patch

import qualify_final_duels37 as duel
import train_economic_residual37 as r
import high_tier_suffix_cohort37 as suffix

a,c,mix,store,train,torch,np=duel.a,r.c,r.mix,r.store,r.train,r.torch,r.np
OUT=duel.OUT;RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:442_739_000,29003:452_739_000}
ROLES=("duel","natural_suffix","cold")
EACH=100000
FIELD_SCHEDULE=(0,1,2,0,3,4,0,5,6,0)


def late(engine,cfg,model,guide,expert,field,start,turn,role):
    n=32
    roots=a.play(engine,field,guide,expert,start,n,turn)
    config=replace(cfg,seed=start,n_games=n,snapshot_seats=tuple(range(1,8)),decisions_per_iter=sys.maxsize)
    col=train.base.season_collector(config,torch.device("cuda"));env=col.env=train.base.TerminalLedger(col.env,config)
    seats=col.library_seats=c.MappedSeats(env,field[0],list(range(n)),[start]*n)
    filt=col.filter=c.action_filter(model,env.n_slots);obs=env.observe()
    sources=Counter();suffix.tally_sources(seats,field[1],sources)
    ledger=[]
    for i,original in enumerate(roots):
        item,why=duel.prepare(engine,field,guide,original)
        fallback=item is None
        if fallback:
            root=a.packed(env,i,filt,seats,obs)
        else:
            root=item if role=="duel" else original
        seal=a.old.unpack(root);native=seal["native"]
        if native["game"]["seed"]!=original["native"]:raise ValueError("Cold fallback or suffix has a different native opening")
        future=duel.key("training-suffix",start,i)
        game=dict(native["game"],rng={"s":[duel.key("training-native",future,j) for j in range(4)]})
        fork=dict(seal,native=dict(native,game=game),sampler_seed=future)
        seats.draw_seeds[i]=future
        actual=a.F.fork.install(env,i,fork,seats,filt)
        ledger.append(dict(lane=i,native=original["native"],prefix_paid=original["paid"],requested_turn=turn,
            reason=why["reason"],cold_fallback=fallback,duel=role=="duel" and not fallback,visible=root["owned_hashes"],
            base_hash=root["hash"],installed=actual,future=future,prefix_draws=original["sources"]))
    if len({v["native"] for v in ledger})!=n:raise ValueError("Duplicate training lobby")
    col.obs=env.observe()
    for i,info in enumerate(ledger):
        if info["visible"]!=[c.array_sha(col.obs[k][8*i]) for k in ("features","cards","action_mask")]:
            raise ValueError("Unseen future key changed current public observation or legal menu")
    # Round-boundary roots precede the recorded boards' normal draw. Perform
    # the collector's idempotent prepare once before fingerprinting actor inputs.
    if seats.prepare(col.obs):
        col.obs=env.observe()
    for i,info in enumerate(ledger):
        if not col.obs["ready"][8*i]:raise ValueError("Suffix has no initial learner action")
        info["actor_observation"]=[c.array_sha(col.obs[k][8*i]) for k in ("features","cards","action_mask")]
    episodes,_=col.collect(model)
    if len(episodes)!=n or col.n_forced or col.rejected or col.dropped or any(col.open) or env.active.any() or len(env.completed)!=n:
        raise ValueError("Incomplete or externally acted suffix")
    flags=[]
    for (steps,rank),(lane,real,rew) in zip(episodes,env.completed,strict=True):
        record=ledger[lane]
        if rank!=real or (record["duel"] and rank not in (1,2)) or any(x[6] or x[7] for x in steps[:-1]) or steps[-1][7] or not np.isclose(
            steps[-1][6],rew) or not np.isclose(rew,train.ppo.linear_reward(rank)):
            raise ValueError(f"Bad terminal ledger at lane {lane}: {rank}, {real}, {rew}, {steps[-1][6]}")
        if c.array_sha(steps[0][0])!=record["actor_observation"][0]:
            raise ValueError(f"First stored actor observation differs at lane {lane}")
        record.update(actual_rank=rank,actions=len(steps),suffix_paid=sum(int(x[3]==3 and x[0][11]>0) for x in steps))
        flags.append(record["duel"])
    return episodes,dict(seed=start,turn=turn,replay_seats=7,source_draws=dict(sources),roots=ledger),flags


def update(engine,model,anchor,opt,cfg,pools,guide,expert,key,i,quota,role,warm,widx):
    old_cohort=mix.cohort;build=train.ppo.build_batch;flags=[];evidence=[]
    def cohort(net,config,n,field,start):
        if not warm or role=="cold":
            eps,rec=old_cohort(net,config,n,field,start)
            flags.extend([False]*len(eps));return eps,rec
        turn=7 if (widx+len(evidence))%2 else 10
        eps,rec,which=late(engine,config,net,guide,expert,field,start,turn,role)
        flags.extend(which);evidence.append(rec)
        return eps,dict(seed=start,turn=turn,duel_episodes=sum(which),fallback=sum(x["cold_fallback"] for x in rec["roots"]))
    # The generic PPO update verifies the unmodified native terminal and then maps
    # full-game ranks to their normalized utility. Override the objective only for
    # explicitly constructed two-survivor duels, after that check.
    def targets(episodes,gamma,lam):
        if len(flags)!=len(episodes):raise ValueError("Missing curriculum flags")
        adjusted=[]
        for is_duel,(steps,rank) in zip(flags,episodes,strict=True):
            if is_duel:
                t=list(steps[-1]);t[6]=1. if rank==1 else -1.;steps=[*steps[:-1],tuple(t)]
            adjusted.append((steps,rank))
        return build(adjusted,gamma,lam)
    with patch.object(mix,"cohort",cohort),patch.object(train.ppo,"build_batch",targets):
        # Schedule field independently within both quota categories; they both see
        # the whole bank and all six source subsets during the ten updates.
        # base.update indexes the field with its iteration. Supply the chosen field
        # in every slot while keeping the true overall optimizer iteration.
        field=FIELD_SCHEDULE[(widx-1)%len(FIELD_SCHEDULE)]
        metrics=r.base.update(model,anchor,opt,cfg,[pools[field]]*7,key,i,quota)
    metrics.update(warm_requested=warm,field=field,source_field=field,real_duels=sum(flags),episodes=len(flags),
        positive_duels=sum(x["duel"] and x["actual_rank"]==1 for v in evidence for x in v["roots"]))
    metrics["first_place_decisions_in_sampled_environment"]=metrics.pop("natural_first_place_decisions")
    return metrics,evidence


def main(mode):
    RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN):
        if not mix.read(OUT/"qualification.json")["eligible"]:raise ValueError("Final-pair operating criterion was not met")
        engine,bank,catalog,parents,ref=train.field.inputs();raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD);protocol=OUT/"training-protocol.json"
        store.freeze(protocol,dict(code=train.sha(Path(__file__)),qualifier=train.sha(OUT/"qualification.json"),
            qualifier_code=train.sha(Path(duel.__file__)),suffix_code=train.sha(Path(suffix.__file__)),
            initial=train.sha(r.OUT/"protocol.json"),keys=KEYS,seeds=list(KEYS),roles=ROLES,per_category=EACH,groups=groups,field_schedule=FIELD_SCHEDULE,
            head=head,bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],
            experiment="Each seed/arm 200k effective PPO decisions. All arms include 100k completely normal starts. The other 100k are cold normal games for COLD, autonomous suffixes of fresh ordinary T7/T10 roots in NATURAL_SUFFIX, or the same qualified native final-pair construction on such roots in DUEL. Generate new roots with the corresponding frozen economic actor, never fit to qualification outcomes; prefix excluded from optimizer; every failed handoff falls back to the original native cold opening with refreshed streams. Sampled future action RNG and seven-recorded source mapping, optimizer and alternating normal/source-subset exposure matched before on-policy divergence. No donated warband. The two-roster intervention and the expected terminal objective jointly differ from NATURAL_SUFFIX.",
            objective="Ordinary and unmodified natural suffix episodes use original normalized first-premium native rank. Only the training-only last pair uses +1 for winning, -1 for losing. Keep native rank, explicit duel flag and opponent sources separately. No winner of the engineered duel can count as a normal-start first. Only ordinary current observations and legal choices enter actor, never forecast opponent boards or final ranks.",
            screen="Lock all six endpoints at 200k. On canonical 192 seven-recorded cold starts compare DUEL with both original parents, own true economic start, matched all-normal cold control and matched ordinary suffix control. Require positive incremental gains vs own three controls and own historical parent in both seeds with mean own-parent gain >=.10, genuine paid and postpayment recruit events, then replicate on fresh 256 ordinary training-bank starts before 40-source development. No promotion based on duel success or selecting an intermediate checkpoint."))
        if mode=="register":return
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.47)
        train.old.expect_sha(Path(head["path"]),head["sha256"]);guide=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        experts=a.donors.experts(catalog,raw)
        def make(s):
            net=r.build(catalog,raw,s,guide,head["path"]);cfg=replace(r.base.config(s),lr=4e-5,lr_final=4e-5)
            return net,r.Residual(guide,net.expert).eval(),train.old.adamw(net.backbone,cfg),cfg
        if mode=="smoke":
            checks={}
            for role in ("natural_suffix","duel"):
                net,anchor,opt,cfg=make(19001)
                m,ev=update(engine,net,anchor,opt,cfg,pools,guide,experts[19001],KEYS[19001]-10000,1,cfg.minibatch,role,True,1)
                checks[role]=dict(metrics=m,roots=[[x["native"],x["prefix_paid"],x["cold_fallback"],x["future"]] for v in ev for x in v["roots"]])
            common=min(len(x["roots"]) for x in checks.values())
            if common<32 or checks["duel"]["roots"][:common]!=checks["natural_suffix"]["roots"][:common] or checks["duel"]["metrics"]["real_duels"]<=0:
                raise ValueError("Unmatched natural/duel training roots, futures, or zero positive exposure")
            store.freeze(OUT/"optimizer-fixture.json",dict(protocol=train.sha(protocol),checks=checks));return
        identity=train.sha(protocol)
        if mix.read(OUT/"optimizer-fixture.json")["protocol"]!=identity:raise ValueError("Stale warm/cold fixture")
        agents={}
        for s in KEYS:
            for role in ROLES:
                net,anchor,opt,cfg=make(s);folder=RUN/str(s)/role
                state=mix.read(folder/"progress.json") if (folder/"progress.json").exists() else dict(used=0,i=0,
                    amounts={"normal":0,"alternate":0},iterations={"normal":0,"alternate":0})
                if state["used"]:
                    path=Path(state["resume"]);train.old.expect_sha(path,state["sha256"])
                    if state["protocol"]!=identity or sum(state["amounts"].values())!=state["used"]:raise ValueError("Inconsistent recovery")
                    ck=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
                    if (ck["used"],ck["i"])!=(state["used"],state["i"]):raise ValueError("Wrong optimizer checkpoint")
                    net.backbone.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
                agents[s,role]=(net,anchor,opt,cfg,folder,state)
        while not (mix.research.RUN/"pause.requested").exists():
            pending=[k for k,v in agents.items() if v[-1]["used"]<2*EACH]
            if not pending:
                for (s,role),(net,*_) in agents.items():
                    with patch.object(r,"OUT",OUT/role):
                        if not r.evaluate(engine,bank,net,s,2*EACH):return
                scores={};win=[];own=[]
                for s in KEYS:
                    def rows(path):return [c.read_gz(path/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
                    src=OUT/"duel/dev"/f"{2*EACH}-{s}"
                    controls={p:mix.OUT/"dev"/p for p in [f"parent-{t}" for t in KEYS]}
                    controls["economic"]=r.opening.OUT/"dev"/f"24-{s}"
                    for role in ("cold","natural_suffix"):controls[role]=OUT/role/"dev"/f"{2*EACH}-{s}"
                    result={k:r.compare.interval(r.compare.compare(rows(src),rows(v),False)) for k,v in controls.items()}
                    absval=mix.read(src/"metrics.json");scores[s]=dict(absolute=absval,paired=result)
                    win.append(absval["paid_then_buy_and_play_or_magnetize"]>0 and min(result[k]["estimate"][0] for k in ("economic","cold","natural_suffix",f"parent-{s}"))>0)
                    own.append(result[f"parent-{s}"]["estimate"][0])
                store.freeze(OUT/"screen.json",dict(by_seed=scores,eligible_for_fresh=bool(all(win) and np.mean(own)>=.10)));return
            s,role=min(pending,key=lambda k:agents[k][-1]["used"]);net,anchor,opt,cfg,folder,state=agents[s,role]
            which="normal" if state["amounts"]["normal"]<=state["amounts"]["alternate"] else "alternate"
            quota=min(train.QUOTA,EACH-state["amounts"][which]);i=state["i"]+1;key=KEYS[s]+10000*(i-1)
            start=time.monotonic()
            stats,ev=update(engine,net,anchor,opt,cfg,pools,guide,experts[s],key,i,quota,role,which=="alternate",state["iterations"][which]+1)
            used=state["used"]+stats["effective"];rec=OUT/str(s)/role;path=folder/f"resume-{i%2}.pt"
            store.durable(path,lambda f:torch.save(dict(model=net.backbone.state_dict(),optimizer=opt.state_dict(),used=used,i=i),f))
            if used==2*EACH:
                policy=folder/f"policy-{used}.pt";store.durable(policy,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+used),f))
                store.freeze(rec/"weight.json",dict(path=str(policy),sha256=train.sha(policy),requires=identity))
            if ev:c.gzip_write(rec/f"roots-{i:03d}.json.gz",ev)
            state["amounts"][which]+=stats["effective"];state["iterations"][which]+=1
            store.save_json(rec/f"update-{i:03d}.json",dict(**stats,total=used,category=which,key=key,seconds=time.monotonic()-start))
            state.update(used=used,i=i,next_key=key+10000,protocol=identity,resume=str(path),sha256=train.sha(path))
            store.save_json(folder/"progress.json",state);print(s,role,used,which,stats["real_duels"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["register","smoke","train"])
    main(parser.parse_args().mode)
