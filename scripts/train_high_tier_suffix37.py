"""Train autonomous normal and early-investment suffixes with observed combat credit."""
from dataclasses import asdict
from pathlib import Path
import time
from unittest.mock import patch

import high_tier_suffix_cohort37 as curriculum

base,mix,train,c=curriculum.base,curriculum.mix,curriculum.train,curriculum.c
store,torch,np=base.store,base.torch,base.np
OUT=mix.research.OUT/"high-tier-suffix-v1"
RUN=base.RUN.parent/"high-tier-suffix-v1"
SEEDS={19001:813_000_000,29003:823_000_000}
CHECK=base.CHECK


def update(engine,net,anchor,opt,cfg,pools,key,it,quota,guide,score,n=32):
    field=0 if ((it-1)//2)%2==0 else 1+((it-1)//4)%6
    warm=it%2==0
    standard=mix.cohort
    build=train.ppo.build_batch
    credit=[]
    def cohort(model,config,seats,unused,start):
        if warm:
            return curriculum.collect(engine,config,model,guide,score,pools[field],start,n)
        return standard(model,config,seats,pools[field],start)
    def shaped(episodes,gamma,lam):
        adjusted,stats=curriculum.add_round_returns(episodes)
        credit.append(stats)
        return build(adjusted,gamma,lam)
    with patch.object(mix,"cohort",cohort),patch.object(train.ppo,"build_batch",shaped):
        row=base.update(net,anchor,opt,cfg,pools,key,it,quota)
    if len(credit)!=1:
        raise ValueError("Expected exactly one complete PPO batch")
    row.update(field=field,opening="guided_prefix_excluded" if warm else "normal",
               combat_credit=credit[0],guided_actions_in_optimizer=0)
    return row


def main(smoke):
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN):
        # Engineering uses an independent model, sample stream and one minibatch.
        # Production shares the existing exclusive GPU training lock.
        import contextlib
        lock=contextlib.nullcontext() if smoke else mix.research.run_lock(store.PARENT/"supervisor")
        with lock:
            run(smoke)


def run(smoke):
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.28 if smoke else .55)
    engine,bank,catalog,parents,ref=train.field.inputs()
    raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
    pools,groups=mix.fields(bank,raw)
    prior=base.donor.war.Composition(catalog,raw)
    head=mix.read(base.donor.HEAD)
    train.old.expect_sha(Path(head["path"]),head["sha256"])
    weights=mix.read(base.donor.ANCHOR)["weights"]
    timing_file=curriculum.econ.OUT/"training-source-timing.json"
    timing=mix.read(timing_file)["median_first_observed_turn"]
    def make():
        return base.Composed(c.load_policy(head["path"],"cuda"),prior,weights)
    anchor=make().eval().requires_grad_(False)
    guide=anchor.backbone
    score=curriculum.econ.Economy(prior,weights,timing,curriculum.econ.CENTER)
    configs={s:base.config(s) for s in SEEDS}
    spec=dict(seeds=SEEDS,checkpoints=CHECK,native=engine.build_info()["source_hash"],
        baseline={s:h for s,(_,h) in parents.items()},source_bank=ref["replay_banks"]["warmstart"],groups=groups,
        shared_initial=head,composition=train.sha(base.donor.ANCHOR),guide_timing=train.sha(timing_file),
        guide_protocol=train.sha(curriculum.econ.OUT/"protocol.json"),configs={s:asdict(v) for s,v in configs.items()},
        temperature=base.TEMPERATURE,terminal_utility=base.REWARD,
        training="Independent full-network updates from the strong combined donor. Half of updates start as usual. Half first acquire new native public curriculum states with the frozen early-investment initialization. Targets assigned 1:1:2 to the first owned action of turns 3,5,7, before any outcomes. Prematurely eliminated prefixes use that same lobby's original cold start and are flagged. Only subsequent stochastic autonomous decisions enter PPO. Suffix native and replay futures refreshed and exact public state/masks checked. Both rosters rotate across the full training bank and disjoint groups.",
        objective="Original normalized terminal utility times .75, plus .25/8 for each observed combat win on turns 6..13 followed by the next recruit, at the last owned action of the previous turn. Actions before the handoff, missing rounds, death, buys, level and board totals receive no shaping bonus. Log original native placement separately. The final winning combat may lack a following recruit. Raw rank, first, top4, eighth and protective intervals determine development.",
        evaluation="Same unassisted greedy combined network and 192 ordinary seven-recorded-opponent games as anchored PPO, both original parents, true shared starting donor, and equal-budget anchored PPO at matching milestones. Both paid and positive vs own parent with mean >=.10 before 40-source development. No curriculum or combat rewards at evaluation.",
        code={p.name:train.sha(p) for p in [Path(__file__),Path(curriculum.__file__),Path(curriculum.econ.__file__),
             Path(base.__file__),Path(mix.__file__),Path(train.ppo.__file__),Path(curriculum.fnd.fork.__file__)]})
    if smoke:
        net=make();cfg=configs[19001];opt=train.old.adamw(net,cfg)
        row=update(engine,net,anchor,opt,cfg,pools,804_091_000,2,cfg.minibatch,guide,score,16)
        roots=[r for cohort in row["cohorts"] for r in cohort["roots"]]
        paid=sum(sum(cohort["guide_paid"]) for cohort in row["cohorts"])
        if (not paid or not row["paid"] or not row["tier3_plus"] or not row["combat_credit"]["wins_followed_by_next_recruit"]
                or row["effective"]!=cfg.minibatch or len({r["native_id"] for r in roots})!=len(roots)
                or torch.equal(net.backbone.h_type.weight,anchor.backbone.h_type.weight)):
            raise ValueError("Missing post-investment operations, combat feedback, or policy update")
        store.freeze(OUT/"protocol.json",spec)
        store.freeze(OUT/"optimizer-smoke.json",dict(role="independent engineering rollout and optimization only",
            protocol=train.sha(OUT/"protocol.json"),controlled_prefix_paid=paid,**row))
        print("Verified restored autonomous PPO and combat credit",len(roots),row["effective"],flush=True)
        return
    store.freeze(OUT/"protocol.json",spec)
    identity=train.sha(OUT/"protocol.json")
    if mix.read(OUT/"optimizer-smoke.json")["protocol"]!=identity:
        raise ValueError("Training has no matching engineering verification")
    branches={}
    for s,cfg in configs.items():
        net=make();opt=train.old.adamw(net,cfg)
        path=RUN/str(s)/"progress.json"
        state=mix.read(path) if path.exists() else dict(used=0,iteration=0)
        if state["used"]:
            if state["identity"]!=identity:
                raise ValueError("Recovery contract differs")
            ck=Path(state["resume"]);train.old.expect_sha(ck,state["sha256"])
            saved=torch.load(ck,weights_only=True,map_location="cpu",mmap=True)
            if (saved["used"],saved["iteration"])!=(state["used"],state["iteration"]):
                raise ValueError("Inconsistent economic-suffix checkpoint")
            net.backbone.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"])
        branches[s]=(net,opt,state)
    while not (mix.research.RUN/"pause.requested").exists() and not (OUT/"retired.json").exists():
        for s,(net,_,state) in branches.items():
            if state["used"] in CHECK:
                with patch.object(base,"OUT",OUT):
                    if not base.evaluate(engine,bank,net.eval(),s,state["used"]):
                        return
        todo=[s for s in SEEDS if branches[s][2]["used"]<CHECK[-1]]
        if not todo:
            store.freeze(OUT/"completed.json",dict(effective={s:branches[s][2]["used"] for s in SEEDS}))
            return
        s=min(todo,key=lambda s:branches[s][2]["used"])
        net,opt,state=branches[s]
        it=state["iteration"]+1;key=SEEDS[s]+10000*(it-1)
        used=state["used"];quota=min(train.QUOTA,next(x for x in CHECK if x>used)-used)
        tic=time.monotonic()
        row=update(engine,net,anchor,opt,configs[s],pools,key,it,quota,guide,score)
        used+=row["effective"];ck=RUN/str(s)/f"resume-{it%2}.pt"
        store.durable(ck,lambda f:torch.save(dict(model=net.backbone.state_dict(),optimizer=opt.state_dict(),
                                                    used=used,iteration=it),f))
        if used in CHECK:
            policy=RUN/str(s)/f"policy-{used}.pt"
            store.durable(policy,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+used),f))
            store.freeze(OUT/f"weight-{s}-{used}.json",dict(path=str(policy),sha256=train.sha(policy),
                          required_composition_sha=train.sha(base.donor.ANCHOR),temperature=base.TEMPERATURE))
        store.save_json(OUT/str(s)/f"update-{it:05d}.json",dict(**row,seed=s,iteration=it,total=used,
                       key=key,seconds=time.monotonic()-tic))
        state.update(used=used,iteration=it,identity=identity,resume=str(ck),sha256=train.sha(ck),next_key=key+10000)
        store.save_json(RUN/str(s)/"progress.json",state)
        print(s,used,row["opening"],"paid",row["paid"],"observed wins",row["combat_credit"]["wins_followed_by_next_recruit"],flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
