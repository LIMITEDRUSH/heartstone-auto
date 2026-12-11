"""Fit and compare two matched normal/three-rival curricula by native terminal outcomes."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
import time
from unittest.mock import patch

import qualify_three_rival_course37 as course

r,c,mix,OUT=course.r,course.c,course.mix,course.OUT
base,train,torch,np,store=r.base,r.train,r.torch,r.np,r.store
RUN=mix.research.RUN.parent/OUT.name
SEEDS={19001:632_910_000,29003:652_910_000}
ROLES=("rank","rival")
EACH=50_000
FRESH=tuple(632_350_000+i*64 for i in range(8))


def update(net,anchor,opt,cfg,pools,key,i,quota,roster,field,role):
    original_cohort=mix.cohort
    original_batch=train.ppo.build_batch
    labels=[]
    evidence=[]

    def collect(model,cfg,_,local,start):
        if roster==7:
            return original_cohort(model,cfg,7,local,start)
        eps,log=course.tables.collect(model,cfg,local,start,3)
        scores=[course.contrast.score_order(h["finish_order"],log["recorded_positions"]) for h in log["halls"]]
        for (steps,rank),player in zip(eps,log["learners"],strict=True):
            hall,seat=player["lane"],player["seat"]
            if rank!=player["rank"] or rank!=1+log["halls"][hall]["finish_order"].index(seat) or len(steps)!=player["steps"]:
                raise ValueError("Mixed lobby return is attached to the wrong learner")
            share=scores[hall][seat]
            payoff=base.REWARD[rank-1]/1.6
            if role=="rival":
                payoff=.5*payoff+.5*(2*share-1)
            labels.append((rank,len(steps),payoff))
            player.update(fraction_of_recorded_outranked=share,terminal_training_reward=payoff)
        evidence.append(log)
        return eps,dict(seed=start,replay_seats=roster,source_draws=log["unscaled_opponent_sources"],
            placement_hist=np.bincount([p["rank"] for p in log["learners"]],minlength=9)[1:].tolist(),
            actual_full_lobbies=len(log["halls"]),decisions=sum(p["steps"] for p in log["learners"]))

    def assign(episodes,gamma,lam):
        if roster==7:
            return original_batch(episodes,gamma,lam)
        shaped=[]
        for (steps,rank),(expected,n,payoff) in zip(episodes,labels,strict=True):
            if rank!=expected or len(steps)!=n or not np.isclose(steps[-1][6],base.REWARD[rank-1]/1.6):
                raise ValueError("Raw placement accounting changed before auxiliary reward")
            end=list(steps[-1]);end[6]=payoff
            shaped.append(([*steps[:-1],tuple(end)],rank))
        return original_batch(shaped,gamma,lam)

    with patch.object(mix,"cohort",collect),patch.object(train.ppo,"build_batch",assign):
        stats=base.update(net,anchor,opt,cfg,[pools[field]]*7,key,i,quota)
    stats.update(field=field,recorded=roster,role=role)
    return stats,evidence


def development(engine,field,learners):
    dev=OUT/"dev"
    for (s,role),(net,_,_,state) in learners.items():
        if state["used"]!=2*EACH:
            raise ValueError("Unlocked endpoint")
        with patch.object(r,"OUT",dev/role):
            if not r.evaluate(engine,field,net.eval(),s,state["used"]):
                return
    comparison={};admit={}
    def rows(p):
        return [c.read_gz(p/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
    for s in SEEDS:
        reference={f"parent-{j}":mix.OUT/"dev"/f"parent-{j}" for j in SEEDS}
        reference.update(economic=r.opening.OUT/"dev"/f"24-{s}",ordinary=r.OUT/"dev"/f"{2*EACH}-{s}")
        paths={k:dev/k/"dev"/f"{2*EACH}-{s}" for k in ROLES}
        for role in ROLES:
            focal=rows(paths[role])
            other=next(k for k in ROLES if k!=role)
            refs=dict(**reference,**{other:paths[other]})
            comparison[f"{s}-{role}"]={k:r.compare.interval(r.compare.compare(focal,rows(p),False)) for k,p in refs.items()}
    for role in ROLES:
        m=[comparison[f"{s}-{role}"] for s in SEEDS]
        parents=[x[f"parent-{s}"]["estimate"][0] for x,s in zip(m,SEEDS,strict=True)]
        paid=[mix.read(dev/role/"dev"/f"{2*EACH}-{s}"/"metrics.json")["paid_games"] for s in SEEDS]
        admit[role]=bool(min(paid)>0 and min(parents)>0 and np.mean(parents)>=.10 and
                         all(min(v[k]["estimate"][0] for k in ("economic","ordinary"))>0 for v in m))
    store.freeze(OUT/"screen.json",dict(by_seed= comparison,eligible_for_fresh=admit,
        interpretation="A rival-specific training benefit also needs positive rival-minus-rank gain in both seeds; compare directly regardless of eligibility."))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    optimizer_lock=mix.research.run_lock(store.PARENT/"supervisor") if mode!="register" else nullcontext()
    with mix.research.run_lock(RUN),optimizer_lock:
        engine,bank,catalog,parents,ref=train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=mix.fields(bank,raw)
        head=mix.read(base.donor.HEAD)
        configs={s:replace(base.config(s),lr=4e-5,lr_final=4e-5) for s in parents}
        protocol=OUT/"training-protocol.json"
        store.freeze(protocol,dict(qualifier=train.sha(OUT/"qualification-protocol.json"),seed_keys=SEEDS,
            source_code={p.name:train.sha(p) for p in (Path(__file__),Path(course.tables.__file__),Path(base.__file__),Path(r.__file__))},
            configs={s:asdict(c) for s,c in configs.items()},head=head,bank=ref["replay_banks"]["warmstart"],groups=groups,
            independent_streams=FRESH,per_seed_and_method={3:EACH,7:EACH},
            objective="Train both seeds in two matched arms of 100k decisions. Exactly 50k effective optimizer decisions in three-recorded mixed tables and 50k in normal seven-recorded games. In each roster cycle the whole training bank and six source-disjoint fields by roster-specific update number. All live scripted boards at scale 1. Both RANK and RIVAL play the full rules and optimize ordinary normalized first-premium placement in the seven-recorded task. RANK also uses that target in the three-recorded task; there RIVAL instead uses .5 times that target plus .5*(2*fraction of recorded opponents finishing below learner -1). One true final eight-seat native order per table. Learners act only on public features; no roster identity, terminal label or trial result reaches the deployed network. Matched native/action RNG and AdamW initialization; diverging on-policy trajectories after optimization are allowed.",
            screen="At the fixed 100k endpoints, use exposed 192 training-library normal openings to report both arms against both original parents, own economic initialization, ordinary equal-budget PPO, and each other. For an arm to proceed, both seeds must voluntarily pay and improve versus own parent, economic and ordinary equal-budget PPO, mean gain against original parents >=.10. Only then score that arm on preassigned 256 fresh training-library ordinary openings with the same controls prior to 40-source development; same entry rule. If both arms clear, choose the larger minimum seed-specific gain over economic on the first screen to evaluate first; keep all data exposures. A mixed-rival reward benefit requires beating rank-only in both seeds. Official seven-rival gates and sealed boundaries stay intact."))
        if mode=="register":
            return
        if not mix.read(OUT/"qualification.json")["eligible"]:
            raise ValueError("Three-rival coverage not established on new tables")
        identity=train.sha(protocol)
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.48)
        train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        learners={};smoke={}
        for s,cfg in configs.items():
            for role in ROLES:
                tag=f"{s}-{role}"
                net=r.build(catalog,raw,s,fixed,head["path"])
                anchor=r.Residual(fixed,net.expert).eval();opt=train.old.adamw(net.backbone,cfg)
                statefile=RUN/tag/"progress.json"
                state=mix.read(statefile) if statefile.exists() else dict(used=0,iteration=0,
                        totals={"3":0,"7":0},updates={"3":0,"7":0})
                if mode=="smoke":
                    stats,ev=update(net,anchor,opt,cfg,pools,SEEDS[s]-10000,1,cfg.minibatch,3,0,role)
                    signatures=[[(h["native"],h["finish_order"]) for h in rec["halls"]] for rec in ev]
                    if (not stats["paid"] or len(ev)==0 or not stats["tier3_plus"] or
                        torch.equal(net.backbone.h_type.weight,fixed.h_type.weight)):
                        raise ValueError("No autonomous economic PPO update")
                    smoke[tag]=dict(stats=stats,finished=signatures)
                    continue
                if mix.read(OUT/"optimizer-fixture.json")["protocol"]!=identity:
                    raise ValueError("Missing matched-arm engineering update")
                if state["used"]:
                    if state["protocol"]!=identity or sum(state["totals"].values())!=state["used"]:
                        raise ValueError("Invalid saved budget")
                    path=Path(state["resume"]);train.old.expect_sha(path,state["sha256"])
                    blob=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
                    if (blob["used"],blob["iteration"])!=(state["used"],state["iteration"]):
                        raise ValueError("Inconsistent optimizer recovery")
                    net.backbone.load_state_dict(blob["model"]);opt.load_state_dict(blob["optimizer"])
                learners[s,role]=net,anchor,opt,state
        if mode=="smoke":
            for s in SEEDS:
                a,b=[smoke[f"{s}-{role}"] for role in ROLES]
                if a["finished"]!=b["finished"] or a["stats"]["paid"]!=b["stats"]["paid"]:
                    raise ValueError("Changed initial trajectories between objectives")
            store.freeze(OUT/"optimizer-fixture.json",dict(protocol=identity,branches=smoke))
            return
        while not (mix.research.RUN/"pause.requested").exists():
            pending=[k for k,x in learners.items() if x[3]["used"]<2*EACH]
            if not pending:
                development(engine,bank,learners)
                return
            s,role=min(pending,key=lambda k:learners[k][3]["used"])
            net,anchor,opt,state=learners[s,role];tag=f"{s}-{role}"
            roster=7 if state["totals"]["7"]<=state["totals"]["3"] else 3
            idx=state["updates"][str(roster)]+1
            field=0 if idx%2 else 1+(idx//2-1)%6
            i=state["iteration"]+1;key=SEEDS[s]+10000*(i-1)
            quota=min(train.QUOTA,EACH-state["totals"][str(roster)])
            start=time.monotonic()
            stats,ev=update(net,anchor,opt,configs[s],pools,key,i,quota,roster,field,role)
            used=state["used"]+stats["effective"]
            ck=RUN/tag/f"resume-{i%2}.pt"
            store.durable(ck,lambda f:torch.save(dict(model=net.backbone.state_dict(),optimizer=opt.state_dict(),used=used,iteration=i),f))
            if used==2*EACH:
                dest=RUN/tag/f"policy-{used}.pt"
                store.durable(dest,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+used),f))
                store.freeze(OUT/tag/"weight.json",dict(path=str(dest),sha256=train.sha(dest),required_economic_protocol=identity))
            if ev:
                c.gzip_write(OUT/tag/f"tables-{i:03d}.json.gz",ev)
            state["totals"][str(roster)]+=stats["effective"];state["updates"][str(roster)]+=1
            store.save_json(OUT/tag/f"update-{i:03d}.json",dict(**stats,key=key,total=used,by_roster=state["totals"],seconds=time.monotonic()-start))
            state.update(used=used,iteration=i,protocol=identity,resume=str(ck),sha256=train.sha(ck),next_key=key+10000)
            store.save_json(RUN/tag/"progress.json",state)
            print(tag,used,roster,"recorded rivals",stats["paid"],"paid actions",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["register","smoke","train"])
    main(parser.parse_args().mode)
