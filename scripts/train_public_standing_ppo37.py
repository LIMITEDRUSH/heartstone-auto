"""Train and evaluate normal policies with own-board or public-table risk forecasts."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import public_standing_actor37 as risk

ppo,study=risk.ppo,risk.study
r,mix,c,np,torch,store=ppo.r,ppo.mix,ppo.c,ppo.np,ppo.torch,ppo.store
OUT=mix.research.OUT/"public-standing-ppo-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:88_517_000,29003:91_517_000}
FRESH=tuple(94_517_000+64*i for i in range(8))
ROLES=("own","standings")
MILESTONES=(32,96)


def paused():
    return (mix.research.RUN/"pause.requested").exists()


def create(cat,s):
    torch.manual_seed(s)
    model=risk.Actor(cat).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00024,weight_decay=.0005)
    return model,opt


def read_checkpoint(receipt,model,opt,s,role,update):
    p=Path(receipt["path"])
    r.train.old.expect_sha(p,receipt["sha256"])
    blob=torch.load(p,map_location="cuda",weights_only=True)
    if (blob["s"],blob["role"],blob["i"],blob["next_key"])!=(s,role,update,KEYS[s]+10000*(update+1)):
        raise ValueError("Unexpected training role or recovery position")
    model.load_state_dict(blob["model"])
    if opt is not None:opt.load_state_dict(blob["optimizer"])


def factory(models,s,role):
    return partial(risk.Controller,weights=models[str(s)][role],rich=role=="standings")


def update(engine,field,net,expert,controller,model,opt,key,n):
    # Only this process runs a single synchronous update. Use the original
    # collector, filtering, sampling weights and PPO solver verbatim.
    counts=[]
    def make(*args,**kw):
        actor=controller(*args,**kw)
        counts.append(actor)
        return actor
    with patch.object(ppo,"Controller",make):
        record=ppo.update(engine,field,net,expert,model,opt,key,n)
    record["issued_forecasts"]=sum(a.memory.issued for a in counts)
    record["eligible_forecast_actions"]=sum(int((v["history"][:,-1,risk.mem.WIDTH]>0).sum()) for a in counts for v in a.saved)
    if not record["issued_forecasts"] or not record["eligible_forecast_actions"]:
        raise ValueError("No observed real forecasts during learning")
    return record


def engineering(engine,field,cat,net,experts,models):
    report={}
    key=mix.DEV_BLOCKS[0]
    archive=c.read_gz(r.opening.OUT/"dev"/"24-19001"/f"{key}.json.gz")
    *_,ref=mix.games.rollout(engine,field[0],net,key,32,experts[19001],trace=True,source_order=field[1])
    for old,actual in zip(archive,ref,strict=True):
        if (not actual["sources"] or any(old[k]!=actual[k] for k in old if k!="sources")
                or (old["sources"] and old["sources"]!=actual["sources"])):
            raise ValueError("Source-logged economic rerun does not reproduce archived decisions and outcomes")
    c.gzip_write(OUT/"economic-engineering-reference.json.gz",ref)
    for role in ROLES:
        model,opt=create(cat,19001)
        ctr=factory(models,19001,role)
        actor=ctr(experts[19001],model,32,key)
        *_,rows=mix.games.rollout(engine,field[0],net,key,32,actor,trace=True,source_order=field[1])
        if not all((a["actions"],a["native_seed"],a["sources"],a["placement"])==
                   (b["actions"],b["native_seed"],b["sources"],b["placement"]) for a,b in zip(rows,ref,strict=True)):
            raise ValueError("Initial complete policy differs from economic start")
        w=model.pressure[-1].weight.detach().clone()
        sample=update(engine,field,net,experts[19001],ctr,model,opt,KEYS[19001]-7616,ppo.BATCH)
        moved=float((model.pressure[-1].weight.detach()-w).abs().sum())
        if not moved>0:raise ValueError("New policy input received no gradient")
        report[role]=dict(canonical_games=len(rows),new_action_branch_update=moved,**sample)
    if report["own"]["cohorts"]!=report["standings"]["cohorts"]:
        raise ValueError("Initialization did not pair ordinary sampled behavior")
    store.freeze(OUT/"engineering.json",report)


def evaluate(engine,field,cat,net,parents,experts,models,i,fresh=False):
    keys=FRESH if fresh else mix.DEV_BLOCKS
    folder=OUT/("normal" if fresh else f"dev-{i:03d}")
    lock=mix.read(OUT/f"lock-{i:03d}.json")
    runs={};activity={}
    for s,(path,h) in parents.items():
        r.train.old.expect_sha(path,h);parent=c.load_policy(path,"cuda")
        for role in ("parent","economic",*ROLES):
            label=f"{s}-{role}";runs[label]=[]
            if role in ROLES:
                model,_=create(cat,s);read_checkpoint(lock[label],model,None,s,role,i);model.eval()
            for key in keys:
                if paused():return
                dest=folder/label/f"{key}.json.gz"
                if not fresh and role in ("economic","parent"):
                    known=r.opening.OUT/"dev"/f"24-{s}" if role=="economic" else mix.OUT/"dev"/f"parent-{s}"
                    dest=known/f"{key}.json.gz"
                    if not dest.exists():raise ValueError("Missing canonical baseline tape")
                if not dest.exists():
                    actor=None if role=="parent" else experts[s]
                    if role in ROLES:actor=factory(models,s,role)(experts[s],model,ppo.N,key)
                    *_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else net,key,ppo.N,actor,
                                              trace=True,source_order=field[1])
                    if role in ROLES:
                        for lane,row in enumerate(rows):
                            row["changed_vs_economic_at_same_state"]=int(actor.changed[lane])
                            row["last_forecast_turn"]=int(actor.memory.milestone[lane]) if actor.memory.milestone[lane]>0 else None
                    c.gzip_write(dest,rows)
                runs[label].append(c.read_gz(dest))
            if role in ROLES:
                rr=sum(runs[label],[])
                activity[label]=dict(changed=sum(z["changed_vs_economic_at_same_state"]>0 for z in rr),
                    forecast_games=sum(z["last_forecast_turn"] is not None for z in rr))
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={};gains=[];seeds=[];bad=[]
    for s in parents:
        for role in ROLES:
            label=f"{s}-{role}"
            refs=[f"{p}-parent" for p in parents]+[f"{s}-economic",f"{s}-"+("own" if role=="standings" else "standings")]
            paired[label]={ref:r.compare.interval(r.compare.compare(runs[label],runs[ref],False)) for ref in refs}
            gain=paired[label][f"{s}-parent"]["estimate"][0]
            econ=paired[label][f"{s}-economic"]["estimate"][0]
            bad.append(gain<=0 and econ<=-.20)
            if role=="standings":
                gains.append(gain)
                seeds.append(gain>0 and econ>0 and paired[label][f"{s}-own"]["estimate"][0]>0 and
                    activity[label]["changed"]>=16 and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
    res=dict(absolute=absolute,paired=paired,activity=activity,qualifies=bool(all(seeds) and np.mean(gains)>=.10))
    store.freeze(OUT/("normal/results.json" if fresh else f"screen-{i:03d}.json"),res)
    if i==MILESTONES[0] and all(bad):
        store.freeze(OUT/"retired.json",dict(reason="Both matched arms of both seeds reached the joint futility guard"))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if not mix.read(study.OUT/"qualified.json")["train_critic"]:raise ValueError("Predictive qualification failed")
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD)
        models=mix.read(study.OUT/"locked.json")
        original=OUT/"protocol.json"
        r.train.old.expect_sha(original,"5245cae926546671d58f6ed8e6e19f3c0ea32badaebc974603d547be5a5caa51")
        store.freeze(OUT/"protocol-v2.json",dict(previous=r.train.sha(original),
            engineering_amendment="The original economic archive has empty source arrays. Its prior equality check against newly logged source draws stopped the worker before any optimizer update. Re-run unmodified economic policy on the original 32 openings with source recording enabled; require every other archived field to agree, then compare both candidate initializations to this complete reference including source draws. Training, endpoints and outcome gates unchanged.",
            files={p.name:r.train.sha(p) for p in (
            Path(__file__),Path(risk.__file__),Path(study.__file__),Path(ppo.__file__),Path(risk.mem.__file__),Path(mix.games.__file__))},
            qualification=r.train.sha(study.OUT/"qualified.json"),forecast=r.train.sha(study.OUT/"locked.json"),
            training=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],groups=groups,keys=KEYS,
            donor=head,economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},
            parents={s:v[1] for s,v in parents.items()},fixed=MILESTONES,fresh=FRESH,native_batch=ppo.N,effective=ppo.QUOTA,
            design="Both online actors start at the same seed-specific economic Gen24 policy and preserve all effective actions and all ordinary opponent draws. Both use equal architectures, optimizer, sampling keys and true final rank. Supply only a frozen forecast of mean rank and chance of elimination before two more rounds, computed from the current normal owner observation at first owned action T6/8/10/12; carry through the following round then expire. OWN uses own-only predictor; STANDINGS uses qualified public rival life, armor, tier and announced opponent in addition. Neither deployment sees terminal labels, current hidden boards, source IDs or future. No penalty or reward for upgrading, no action masks added.",
            learning="Forecast and elapsed round feed a zero-initialized trainable family adjustment and a fixed ordinal prior in the residual rank critic. PPO uses true terminal U=(4.5-rank+2.1*first)/4. GAE lambda=1 within a recruitment turn and .70 across the next boundary; no intermediate proxy rewards. Same original PPO solver, rollout, current-actor memory and noise T=.5 in both roles. Each arm 96 updates x8192 =786432 effective decisions; 3145728 total. Fixed greedy deployment. No checkpoint selection.",
            gates="At 32 canonical development report but stop early only if both arms of both seeds have rank gain <=-.20 vs actual economic start and <=0 vs original respective parents. At 96 require standings to beat own-only, economic and original in both seeds, equal own-parent mean >=.10, >=16 changed and >=16 genuinely paid-then-bought-and-played games in each. Then repeat the same frozen comparisons on new 256 ungraded ordinary starts before considering 40 source development. Other original parent also reported, conditional root-paired intervals, separate first/top4/eighth. No sealed access."))
        if mode=="register":return
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.3)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda");experts=ppo.d.controls.experts(cat,raw)
        if not (OUT/"engineering.json").exists():engineering(engine,fields[0],cat,fixed,experts,models)
        if mode=="engineering":return
        for i in range(1,MILESTONES[-1]+1):
            for s in parents:
                for role in ROLES:
                    if paused() or (OUT/"retired.json").exists():return
                    dest=OUT/str(s)/role/f"update-{i:03d}.json"
                    if dest.exists():continue
                    model,opt=create(cat,s)
                    if i>1:
                        prev=mix.read(dest.parent/f"update-{i-1:03d}.json")["checkpoint"]
                        read_checkpoint(prev,model,opt,s,role,i-1)
                    key=KEYS[s]+10000*i;field=0 if i%2 else 1+((i//2-1)%6)
                    metrics=update(engine,fields[field],fixed,experts[s],factory(models,s,role),model,opt,key,ppo.QUOTA)
                    snap=RUN/str(s)/role/f"update-{i:03d}.pt"
                    store.durable(snap,lambda fd:torch.save(dict(i=i,s=s,role=role,next_key=key+10000,
                        model=model.state_dict(),optimizer=opt.state_dict()),fd))
                    store.freeze(dest,dict(i=i,s=s,role=role,key=key,field=field,total=i*ppo.QUOTA,
                        checkpoint=dict(path=str(snap),sha256=r.train.sha(snap)),**metrics))
                    print(s,role,i,metrics["paid"],metrics["issued_forecasts"],flush=True)
            if i in MILESTONES:
                store.freeze(OUT/f"lock-{i:03d}.json",{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{i:03d}.json")["checkpoint"]
                    for s in parents for role in ROLES})
                if not (OUT/f"screen-{i:03d}.json").exists():
                    evaluate(engine,fields[0],cat,fixed,parents,experts,models,i)
                if paused() or (OUT/"retired.json").exists():return
        if mix.read(OUT/f"screen-{i:03d}.json")["qualifies"]:
            evaluate(engine,fields[0],cat,fixed,parents,experts,models,i,True)
        else:
            store.freeze(OUT/"normal/skipped.json",dict(reason="96-update standing critic and actor did not clear both seeds"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("register","engineering","train"))
    main(p.parse_args().mode)
