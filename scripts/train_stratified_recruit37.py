"""Train complete native policies on probability-preserving investment and redraw continuations."""
import argparse
import time
from pathlib import Path

import stratified_recruit_returns37 as paths
import train_contextual_shop37 as context
from survival_credit_policy37 import systematic


core,c,L,np,torch=paths.core,paths.c,paths.L,paths.np,paths.torch
mix,store,r=core.mix,core.store,core.r
OUT=core.OUT.parent/"stratified-recruit-ppo-v1"
RUN=core.RUN.parent/OUT.name
KEYS={19001:251_735_000,29003:261_735_000}
ROLES=("iid","stratified")
END,DRAWS,N=128,6144,32


def load(cat,s,role,i):
    actor,_=core.restore(cat,s,64)
    torch.manual_seed(s+37372)
    actor.entity["buy"]=context.ContextBuy(actor.entity["buy"])
    opt=torch.optim.AdamW(actor.parameters(),lr=.00018,weight_decay=.0002)
    if i:
        rec=mix.read(OUT/str(s)/role/f"update-{i:03d}.json")["checkpoint"]
        fn=Path(rec["path"]);r.train.old.expect_sha(fn,rec["sha256"])
        state=torch.load(fn,map_location="cpu",weights_only=True)
        if (state["s"],state["role"],state["i"],state["next_key"])!=(s,role,i,KEYS[s]+128*(i+1)):
            raise ValueError("Mismatched optimizer or sampling position")
        actor.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
    return actor,opt


def update(model,opt,data,key,n):
    rng=np.random.default_rng([key,19463])
    ix=systematic(data["mass"],DRAWS,rng)
    scale=float(data["mass"].sum()/(150*n))
    unit={k:torch.from_numpy(v[ix]) for k,v in data.items() if k not in ("mass","v")}
    def policy(b):
        logits=model(*(unit[k][b] for k in ("f","ids","mask","hero")))
        lp=logits.log_softmax(1)
        chosen=lp.gather(1,unit["action"][b,None]).squeeze(1)
        return lp,chosen
    batches=torch.arange(DRAWS).split(256)
    with torch.inference_mode():
        mismatch=max(float((policy(b)[1]-unit["lp"][b]).abs().max()) for b in batches)
    if mismatch>.001:
        raise ValueError(f"Pre-update full-action log probabilities diverged by {mismatch}")
    metrics=[];model.train()
    for b in batches:
        lp,chosen=policy(b);ratio=(chosen-unit["lp"][b]).exp();adv=unit["adv"][b]
        actor=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()*scale
        rank=-(unit["target"][b]*model.value(unit["f"][b]).log_softmax(1)).sum(1).mean()
        entropy=-(lp.exp()*lp).sum(1).mean()
        loss=actor+.2*rank-.002*entropy
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad):raise ValueError("Nonfinite on-policy gradient")
        opt.step();metrics.append([float(v.detach()) for v in (actor,rank,entropy,grad)])
    return dict(optimizer_draws=DRAWS,unique_sampled_decisions=len(np.unique(ix)),
        raw_nontrivial_decisions=len(data["mass"]),mass_weighted_decisions=float(data["mass"].sum()),
        paid_draws=int(((unit["action"]==L.A_UPGRADE)&(unit["f"][:,11]>0)).sum()),
        fractional_rank_targets=int(((unit["target"]>0).sum(1)>1).sum()),preupdate_max=mismatch,
        losses=np.mean(metrics,0).tolist())


def engineering(engine,field,cat):
    proof={}
    for s in KEYS:
        key=KEYS[s]-128
        ref,_=core.restore(cat,s,64);new,_=load(cat,s,"iid",0)
        if core.play(engine,field,ref,key,8,False,s)[0]!=core.play(engine,field,new,key,8,False,s)[0]:
            raise ValueError("Initial expanded model does not reproduce the operating checkpoint")
        check={};root_reference=None
        for role in ROLES:
            model,opt=load(cat,s,role,0)
            data,panel=paths.collect(engine,field,model,key,16,role=="stratified")
            if panel["forks"]<2:raise ValueError("Insufficient authentic fixture forks")
            prefix=[(z["native"],z["actions"],z["sources"],z.get("fork_hash")) for z in panel["rows"] if z["group"]<0]
            if root_reference is None:root_reference=prefix
            elif prefix!=root_reference:raise ValueError("The controls do not share the ordinary prefix")
            for row in panel["rows"]:
                if role=="stratified" and row["group"]>=0:
                    a=row["pivot_action"];g=row["group"]
                    if (g==0)!=(a==L.A_UPGRADE) or (g==1)!=(a==L.A_REFRESH):
                        raise ValueError("Incorrect conditional action at a branch root")
            prev=model.global_head.weight.detach().clone()
            receipt=update(model,opt,data,key,16)
            moved=float((prev-model.global_head.weight).abs().sum().detach())
            if moved<=0:raise ValueError("Full actor failed to train")
            check[role]=dict(forks=panel["forks"],terminals=panel["terminals"],max_logp_error=receipt["preupdate_max"],
                             actor_l1_change=moved,root_mass_conserved=True,cost=panel["cost"])
        proof[s]=check
    store.freeze(OUT/"engineering.json",proof)


def screen(engine,field,cat):
    controls=mix.research.OUT/"recorded-close-v1/matched-field/original"
    runs={}
    for s in KEYS:
        for role in ("parent","economic","start"):
            directory=core.OUT/"dev-064"/str(s) if role=="start" else controls/f"{role}-{s}"
            runs[f"{s}-{role}"]=[c.read_gz(directory/f"{key}.json.gz") for key in mix.DEV_BLOCKS]
        for role in ROLES:
            model,_=load(cat,s,role,END);blocks=[]
            for key in mix.DEV_BLOCKS:
                if core.paused():return
                dest=OUT/"dev"/f"{s}-{role}"/f"{key}.json.gz"
                if not dest.exists():c.gzip_write(dest,core.play(engine,field,model,key,32,False,s)[0])
                blocks.append(c.read_gz(dest))
            runs[f"{s}-{role}"]=blocks
    core.source_parity(runs)
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={};gains=[];ok=[]
    for s in KEYS:
        label=f"{s}-stratified";refs=[f"{t}-parent" for t in KEYS]+[f"{s}-{x}" for x in ("start","economic","iid")]
        paired[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
        gains.append(paired[label][f"{s}-parent"]["estimate"][0])
        ok.append(all(v["estimate"][0]>0 for v in paired[label].values()) and absolute[label]["first"]>=1
                  and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
    store.freeze(OUT/"dev/results.json",dict(absolute=absolute,paired=paired,qualifies=bool(all(ok) and np.mean(gains)>=.1)))


def main(mode):
    starts={s:mix.read(core.OUT/str(s)/"online-064.json")["checkpoint"] for s in KEYS}
    store.freeze(OUT/"protocol.json",dict(trainer=r.train.sha(Path(__file__)),collector=r.train.sha(Path(paths.__file__)),
        native_driver=r.train.sha(Path(core.__file__)),conditional_buy_head=r.train.sha(Path(context.__file__)),
        evidence=r.train.sha(paths.probe.OUT/"natural-payments/results.json"),starts=starts,
        keys=KEYS,roles=ROLES,roots=N,updates=END,optimizer_draws_per_update=DRAWS,
        hypothesis="Earlier positive-price decisions often outweighed refresh, especially at first payment, while prior alternative comparisons mainly covered minion purchases. Ordinary categorical trajectories rarely observe both downstream outcomes of an investment in the identical situation. Train the complete actor, including later spending/deployment, under its own probability distribution with purposeful sampling of the three different futures. Previous survival splitting split at final population thresholds, retained a donor scoring surface and did not perform action-stratified integration.",
        collection="Cold full-strength openings, seven unscaled 185-source recorded seats, both independent compact policies start from update 64 with the same zero conditional purchase head and reset optimizer. At most one boundary, first T4..10 regular decision with a positive affordable upgrade, refresh legal, both probabilities >=.02 and remaining action mass >=.10. Prefix samples the whole policy. Three suffixes share a newly keyed native/opponent future and subsequent common categorical noise. STRATIFIED takes U with mass pi(U), R with pi(R), and one sample from all remaining legal actions with their total mass. IID takes three independent full-policy samples, mass 1/3. Original unconditional action log probability at every pivot. No eligible boundary means one complete ordinary game. Control and treatment have identical starting policy, per-update origin count, branching schedule rule and optimizer budget. Arm-specific exposure, terminals and engine cost recorded.",
        learning="All decisions before and after boundary learn. Prefix target mixes all later terminal rank distributions by their old-policy branch masses. Descendants carry their own terminal rank and branch mass. Absolute rank utility (4.5-rank+2.1*first)/4, state-only public value baseline, undiscounted terminal returns. Sample systematic draws proportional to branch mass, scale actor by total weighted decisions/(origins*150). One PPO pass with clip .15, categorical rank critic .20, entropy .002, max grad 1, AdamW lr .00018, wd .0002. Report sampled coverage and voluntary evaluation separately from quadrature-imposed training actions. Checkpoint model+optimizer+independent deterministic next sampling key at every update.",
        screening="Use fixed update 128, all 192 paired ordinary greedy development starts. Each stratified seed must exceed both original parents, its own warm economic policy, exact start and same-budget iid control, mean own-parent gain >=.10, >=1 first and >=16 paid followed by buying and playing/magnetizing per seed. Then and only then lock both for fresh 256 ordinary cold starts plus all controls before any 40-source development or formal threshold. No promotion from training counts."))
    if mode=="register":return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),core.p.replay.recover.deferred_opponent_discover():
        engine,bank,cat,_,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        store.freeze(OUT/"inputs.json",dict(build=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],
                                          filter=core.p.FILTER,starting_weights=starts))
        if not (OUT/"engineering.json").exists():engineering(engine,field,cat)
        for i in range(1,END+1):
            for s in KEYS:
                for role in ROLES:
                    if core.paused():return
                    dest=OUT/str(s)/role/f"update-{i:03d}.json"
                    if dest.exists():continue
                    started=time.monotonic();key=KEYS[s]+i*128
                    model,opt=load(cat,s,role,i-1);model.eval()
                    data,panel=paths.collect(engine,field,model,key,N,role=="stratified")
                    metrics=update(model,opt,data,key,N);del data
                    path=RUN/str(s)/role/f"update-{i:03d}.pt"
                    store.durable(path,lambda fd:torch.save(dict(i=i,s=s,role=role,next_key=key+128,
                                 model=model.state_dict(),optimizer=opt.state_dict()),fd))
                    tape=c.gzip_write(dest.with_suffix(".json.gz"),panel)
                    root=np.array(panel["root_rank_probabilities"])
                    store.freeze(dest,dict(i=i,key=key,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),
                        tape=tape,seconds=time.monotonic()-started,origins=N,terminals=panel["terminals"],
                        forks=panel["forks"],win_mass=float(root[:,0].sum()),cost=panel["cost"],**metrics))
                    print(i,s,role,panel["forks"],metrics["raw_nontrivial_decisions"],flush=True)
        store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{END:03d}.json")["checkpoint"]
                     for s in KEYS for role in ROLES})
        screen(engine,field,cat)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("register","train"))
    main(parser.parse_args().mode)
