"""Optimize normal full-rule recruit decisions with independently sampled same-lobby terminal baselines."""
import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import time

import qualify_matched_return37 as qualify

d,r,np,c,mix,store=qualify.d,qualify.r,qualify.np,qualify.c,qualify.mix,qualify.store
base,torch,train=r.base,r.torch,r.train
OUT=qualify.OUT;RUN=mix.research.RUN.parent/OUT.name
SEEDS={19001:346_739_000,29003:356_739_000}
ROLES=("sibling","other_lobby")
MILES=(100000,400000)


def update(model,anchor,opt,cfg,fields,key,iteration,quota,role):
    cohort=mix.cohort;build=train.ppo.build_batch;ledger=train.base.TerminalLedger
    baselines=[];receipts=[]
    def matched(net,config,n,field,start):
        all_eps=[];runs=[]
        for stream in range(2):
            train.old.stage1.set_seed(start+1501+stream)
            observed=[]
            class Ledger(ledger):
                def __init__(self,env,settings):
                    super().__init__(env,settings)
                    self.roots=[c.orjson.loads(env.save(j))["game"]["seed"] for j in range(settings.n_games)]
                    observed.append(self)
            with patch.object(train.base,"TerminalLedger",Ledger):
                episodes,receipt=cohort(net,config,n,field,start)
            if len(observed)!=1:raise ValueError("Unexpected native ledger count")
            actual=observed[0];lanes=[j for j,_,_ in actual.completed]
            if sorted(lanes)!=list(range(32)) or len(set(actual.roots))!=32:raise ValueError("Incomplete matched batch")
            ranked={lane:rank for lane,rank,_ in actual.completed}
            runs.append(dict(lanes=lanes,ranks=[ranked[i] for i in range(32)],native=actual.roots,
                sources=receipt["source_draws"],act_key=start+1501+stream))
            all_eps.append(episodes)
        if runs[0]["native"]!=runs[1]["native"]:raise ValueError("Different initial lobby across siblings")
        # Both methods have identical paired collection and fixed-point-free unrelated comparator.
        rng=np.random.default_rng(np.random.SeedSequence([start,913]))
        shift=int(rng.integers(1,32))
        for side,episodes in enumerate(all_eps):
            for lane,(steps,rank) in zip(runs[side]["lanes"],episodes,strict=True):
                if rank!=runs[side]["ranks"][lane]:raise ValueError("Episode order differs from ledger")
                mate=lane if role=="sibling" else (lane+(shift if side==0 else -shift))%32
                baselines.append((len(steps),rank,runs[1-side]["ranks"][mate]))
        rec=dict(key=start,other_lobby_shift=shift,streams=runs);receipts.append(rec)
        return all_eps[0]+all_eps[1],dict(seed=start,replay_seats=n,group_size=2)
    def advantage(episodes,gamma,lam):
        batch=build(episodes,gamma,lam)
        if len(episodes)!=len(baselines):raise ValueError("Incomplete sibling-return accounting")
        target=[];a=[]
        for (steps,rank),(count,own,other) in zip(episodes,baselines,strict=True):
            if (count,own)!=(len(steps),rank) or not np.isclose(steps[-1][6],base.REWARD[rank-1]/1.6):
                raise ValueError("Terminal utility or native episode mapping changed")
            y=np.float32(base.REWARD[rank-1]/1.6)
            target.append(np.full(count,y,np.float32))
            a.append(np.full(count,y-base.REWARD[other-1]/1.6,np.float32))
        batch["ret"]=np.concatenate(target);batch["adv"]=np.concatenate(a)
        return batch
    with patch.object(mix,"cohort",matched),patch.object(train.ppo,"build_batch",advantage):
        stats=base.update(model,anchor,opt,cfg,fields,key,iteration,quota)
    b=np.array([(base.REWARD[a-1]-base.REWARD[b-1])/1.60 for _,a,b in baselines])
    stats.update(terminal_residual_rms=float(np.sqrt(np.mean(b*b))),terminal_nontie=float(np.mean(b!=0)),episodes=len(b))
    return stats,receipts


def main(mode):
    RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN):
        engine,bank,catalog,parents,ref=train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");fields,groups=mix.fields(bank,raw)
        head=mix.read(base.donor.HEAD);protocol=OUT/"training-protocol.json"
        store.freeze(protocol,dict(code=train.sha(Path(__file__)),native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],
            head=head,seed_keys=SEEDS,source_groups=groups,qualification=train.sha(OUT/"variance-protocol.json"),
            initial=train.sha(r.OUT/"protocol.json"),reward=base.REWARD,seeds=list(SEEDS),branches=ROLES,milestones=MILES,
            hypothesis="On-policy action sampling in two independent trajectories for each identical normal lobby provides an action-independent baseline for terminal outcome. Test whether controlling initial luck improves credit for autonomous recruiting beyond a same-distribution terminal baseline from another lobby. The operator provides no demonstration. No statistic of a real future, rival source, or paired outcome enters actor inputs at deployment.",
            design="Two full natural trajectories per training lobby against seven unmodified recorded opponents, fresh per update. Both arms use Monte Carlo raw normalized original first-premium rank as critic target; actor advantage is own terminal utility minus other trajectory utility. SIBLING subtracts other trajectory on the same opening and indexed source streams, OTHER_LOBBY subtracts a different lane in the very same collection/field with a fixed-point-free cyclic permutation. Both trajectories train, no tie/short game/postpayment exclusions, same terminal policy gradient signal for every decision within a trajectory before minibatch normalization. Public critic, placement auxiliary, clipped algorithm, anchor and exact effective counts reused; no forced temporally localized preferences.",
            training="Per seed and role 400k effective newly sampled decisions, fresh AdamW at 4e-5 and initial economic Gen24 policy. Preassigned 100k descriptive checkpoint and 400k endpoint. Normal training-bank screen at endpoint vs matched-method control, both old parent models, initial economic policy and equal-budget ordinary PPO. Paired candidate must improve vs each own comparator in both seeds and mean own-parent gain >=.10 with real autonomous paid and operating events, before a distinct 256-hall development replication and subsequent 40-source comparison. No extension solely from intermediate results."))
        if mode=="register":return
        if mode=="train" and (not mix.read(OUT/"qualification.json")["eligible"] or not (OUT/"optimizer-fixture.json").is_file()):
            raise ValueError("Variance gate or optimizer fixture missing")
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.46);train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        def make(s):
            cfg=replace(base.config(s),lr=4e-5,lr_final=4e-5,lam=1.)
            net=r.build(catalog,raw,s,fixed,head["path"]);anchor=r.Residual(fixed,net.expert).eval()
            return net,anchor,train.old.adamw(net.backbone,cfg),cfg
        if mode=="smoke":
            tests={}
            for role in ROLES:
                net,anchor,opt,cfg=make(19001)
                stats,recs=update(net,anchor,opt,cfg,fields,SEEDS[19001]-10000,1,cfg.minibatch,role)
                tests[role]=dict(stats=stats,groups=recs)
            x,y=(tests[k] for k in ROLES)
            if x["groups"]!=y["groups"] or x["stats"]["ppo"]["vf"]!=y["stats"]["ppo"]["vf"] or x["stats"]["terminal_residual_rms"]==y["stats"]["terminal_residual_rms"]:
                raise ValueError("The two objectives require identical actual episodes and different matched baselines")
            store.freeze(OUT/"optimizer-fixture.json",dict(protocol=train.sha(protocol),tests=tests));return
        identity=train.sha(protocol);learners={}
        for s in SEEDS:
            for role in ROLES:
                net,anchor,opt,cfg=make(s);folder=RUN/str(s)/role
                state=mix.read(folder/"progress.json") if (folder/"progress.json").is_file() else dict(iteration=0,used=0)
                if state["used"]:
                    p=Path(state["resume"]);train.old.expect_sha(p,state["sha256"])
                    if state["protocol"]!=identity:raise ValueError("Different training protocol")
                    ck=torch.load(p,weights_only=True,map_location="cpu",mmap=True)
                    if ck["used"]!=state["used"] or ck["iteration"]!=state["iteration"]:raise ValueError("Partial optimizer resume")
                    net.backbone.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
                learners[s,role]=(net,anchor,opt,cfg,folder,state)
        while not (mix.research.RUN/"pause.requested").exists():
            pending=[k for k,v in learners.items() if v[-1]["used"]<MILES[-1]]
            if not pending:
                for (s,role),(net,*_) in learners.items():
                    with patch.object(r,"OUT",OUT/role):
                        if not r.evaluate(engine,bank,net,s,MILES[-1]):return
                results={};passed=[];own=[]
                for s in SEEDS:
                    def rows(path):return [c.read_gz(path/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
                    source=OUT/"sibling/dev"/f"400000-{s}"
                    refdirs={"own_economic":r.opening.OUT/"dev"/f"24-{s}","other_lobby":OUT/"other_lobby/dev"/f"400000-{s}",
                        "ordinary":r.OUT/"dev"/f"400000-{s}",**{f"parent-{p}":mix.OUT/"dev"/f"parent-{p}" for p in SEEDS}}
                    result={k:r.compare.interval(r.compare.compare(rows(source),rows(v),False)) for k,v in refdirs.items()}
                    absolute=mix.read(source/"metrics.json")
                    passed.append(absolute["paid_then_buy_and_play_or_magnetize"]>0 and min(result[k]["estimate"][0] for k in ("own_economic","other_lobby","ordinary",f"parent-{s}"))>0)
                    own.append(result[f"parent-{s}"]["estimate"][0]);results[s]=dict(absolute=absolute,paired=result)
                store.freeze(OUT/"screen.json",dict(by_seed=results,eligible_for_fresh=bool(all(passed) and np.mean(own)>=.10)));return
            s,role=min(pending,key=lambda k:learners[k][-1]["used"]);net,anchor,opt,cfg,folder,state=learners[s,role]
            i=state["iteration"]+1;key=SEEDS[s]+10000*(i-1)
            quota=min(train.QUOTA,next(m for m in MILES if m>state["used"])-state["used"])
            start=time.monotonic();stats,groups=update(net,anchor,opt,cfg,fields,key,i,quota,role)
            new=state["used"]+stats["effective"];rec=OUT/str(s)/role
            ck=folder/f"resume-{i%2}.pt";store.durable(ck,lambda f:torch.save(dict(model=net.backbone.state_dict(),
                optimizer=opt.state_dict(),used=new,iteration=i),f))
            if new in MILES:
                policy=folder/f"policy-{new}.pt"
                store.durable(policy,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+new),f))
                store.freeze(rec/f"weight-{new}.json",dict(path=str(policy),sha256=train.sha(policy),requires=identity))
            c.gzip_write(rec/f"groups-{i:03d}.json.gz",groups)
            store.save_json(rec/f"update-{i:03d}.json",dict(**stats,total=new,key=key,seconds=time.monotonic()-start))
            state.update(iteration=i,used=new,next_sampling_key=key+10000,protocol=identity,resume=str(ck),sha256=train.sha(ck))
            store.save_json(folder/"progress.json",state)
            print(s,role,new,stats["terminal_residual_rms"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["register","smoke","train"])
    main(parser.parse_args().mode)
