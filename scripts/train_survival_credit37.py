"""Learn regular recruit decisions with conditional mass-weighted terminal supervision."""
import argparse
from pathlib import Path
import survival_credit_policy37 as p

tree=p.trees
r,mix,c,store=tree.r,tree.mix,tree.c,tree.store
np,torch=p.np,p.torch
OUT=mix.research.OUT/"survival-credit-ppo-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:151_819_000,29003:155_819_000}
FRESH=tuple(159_819_000+i*64 for i in range(8))
ROLES=("ordinary","split")
UPDATES,DRAWS,BATCH=128,8192,512


def paused():return (mix.research.RUN/"pause.requested").exists()


def load(cat,s,role,i):
    torch.manual_seed(s)
    model=p.Actor(cat).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.0005)
    if i:
        receipt=mix.read(OUT/str(s)/role/f"update-{i:03d}.json")
        dest=Path(receipt["checkpoint"]["path"]);r.train.old.expect_sha(dest,receipt["checkpoint"]["sha256"])
        state=torch.load(dest,map_location="cuda",weights_only=True)
        if (state["i"],state["s"],state["role"],state["next_key"])!=(i,s,role,KEYS[s]+256*(i+1)):
            raise ValueError("Inconsistent restore point")
        model.load_state_dict(state["weights"]);opt.load_state_dict(state["optimizer"])
    return model,opt


def update(engine,field,net,expert,model,opt,key,split):
    model.eval()
    cohorts=[];parts=[];panels=[];seen=set()
    sizes=[32,32] if split else [32,32,6]
    for j,n in enumerate(sizes):
        batch,game=p.collect(engine,field,net,expert,model,key+64*j,n,split)
        origins={g[0]["native"] for g in game["trees"]}
        if len(origins)!=n or seen&origins:raise ValueError("Repeated opening")
        seen.update(origins)
        parts.append(batch);panels.append(game)
        outcomes=[tree.path_stats(g) for g in game["trees"]]
        cohorts.append(dict(key=game["key"],roots=n,native=sorted(origins),
            leaves=sum(a[6] for a in outcomes),win_mass=sum(a[0] for a in outcomes),
            paid_win_roots=sum(a[7]>0 for a in outcomes),cost=game["cost"]))
    data={k:np.concatenate([z[k] for z in parts]) for k in parts[0]}
    del parts
    m=data["mass"];ix=p.systematic(m,DRAWS,np.random.default_rng(key))
    # Per-root mean sum of on-policy score contributions, up to one fixed
    # units factor, instead of down-weighting a longer individual game.
    scale=float(m.sum()/(sum(sizes)*150))
    pre=max(p.solve(model,None,data,b,scale)[0] for b in ix.reshape(-1,BATCH))
    if pre>.0005:raise ValueError(f"Pre-update action log probability differs: {pre}")
    model.train()
    loss=[p.solve(model,opt,data,b,scale)[1] for b in ix.reshape(-1,BATCH)]
    return panels,dict(cohorts=cohorts,effective_draws=DRAWS,unique_drawn=int(len(np.unique(ix))),
        eligible_decisions=len(m),weighted_decisions=float(m.sum()),origins=sum(sizes),
        positive_paid_draws=int(((data["action"][ix]==p.L.A_UPGRADE)&(data["f"][ix,11]>0)).sum()),
        partial_rank_labels=int((np.count_nonzero(data["target"][ix],axis=1)>1).sum()),
        preupdate_max=pre,losses=np.mean(loss,axis=0).tolist())


def evaluate(engine,field,net,cat,parents,experts):
    runs={}
    for s,(path,h) in parents.items():
        r.train.old.expect_sha(path,h);parent=c.load_policy(path,"cuda")
        for role in ("parent","economic",*ROLES):
            model=None
            if role in ROLES:model,_=load(cat,s,role,UPDATES);model.eval()
            label=f"{s}-{role}";blocks=[]
            for key in FRESH:
                if paused():return
                dest=OUT/"normal"/label/f"{key}.json.gz"
                if not dest.exists():
                    actor=p.Scores(experts[s],model,32) if role in ROLES else experts[s] if role=="economic" else None
                    _,_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else net,key,32,actor,
                        trace=True,source_order=field[1])
                    c.gzip_write(dest,rows)
                blocks.append(c.read_gz(dest))
            runs[label]=blocks
    absolute={label:mix.dev.score(sum(rows,[])) for label,rows in runs.items()}
    paired={};passes=[];gains=[];crowns=[]
    for s in parents:
        label=f"{s}-split";ordinary=f"{s}-ordinary"
        refs=[f"{s}-parent" for s in parents]+[f"{s}-economic",ordinary]
        paired[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
        met=paired[label];gain=met[f"{s}-parent"]["estimate"][0];gains.append(gain)
        crown=absolute[label]["first"]-absolute[ordinary]["first"];crowns.append(crown)
        passes.append(gain>0 and met[f"{s}-economic"]["estimate"][0]>0 and met[ordinary]["estimate"][0]>0
            and crown>=0 and absolute[label]["first"]>=1 and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
    store.freeze(OUT/"normal/results.json",dict(absolute=absolute,paired=paired,first_differences=crowns,
        qualifies=bool(all(passes) and sum(crowns)>=2 and np.mean(gains)>=.10)))


def engineering(engine,field,net,cat,expert):
    proof={}
    model,opt=load(cat,19001,"split",0);model.eval()
    for split in (False,True):
        key=KEYS[19001]-512
        batch,panel=p.collect(engine,field,net,expert,model,key,32,split)
        baseline=tree.data.Sample(expert,key,32,0)
        _,_,ref=mix.games.rollout(engine,field[0],net,key,32,baseline,trace=True,source_order=field[1])
        for g,row in zip(panel["trees"],ref,strict=True):
            spine=[x for x in g if not any(x["path"])]
            sources=[q for x in spine for q in x["sources"]]
            if ([a for x in spine for a in x["actions"]]!=row["actions"] or
                spine[-1]["rank"]!=row["placement"] or sources!=row["sources"] or g[0]["native"]!=row["native_seed"]):
                raise ValueError("Initial spine differs from untouched economic policy")
        ix=p.systematic(batch["mass"],BATCH,np.random.default_rng(key))
        err,_=p.solve(model,None,batch,ix,1.)
        if err>.0005:raise ValueError("Stochastic collection and learning differ")
        proof[str(split)]=dict(origins=32,terminal_leaves=sum(len([v for v in g if "rank" in v]) for g in panel["trees"]),
            eligible=len(batch["mass"]),mass=float(batch["mass"].sum()),preupdate_max=err)
    before=model.global_head.weight.detach().clone()
    p.solve(model,opt,batch,ix,1.)
    moved=float((before-model.global_head.weight.detach()).abs().sum())
    if moved<=0:raise ValueError("Conditional weighted actor received no update")
    test=p.distribution([dict(path=[],mass=1),dict(path=[0],mass=.5,rank=1),dict(path=[1],mass=.5,rank=7)])
    if not np.allclose(test[()],np.array([.5,0,0,0,0,0,.5,0])):raise ValueError("Prefix label duplicated")
    store.freeze(OUT/"engineering.json",dict(proof=proof,actor_gradient_update=moved))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if not mix.read(tree.OUT/"results.json")["supports_weighted_training"]:raise ValueError("Splitting did not qualify")
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0];head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(qualification=r.train.sha(tree.OUT/"results.json"),
            files={x.name:r.train.sha(x) for x in (Path(__file__),Path(p.__file__),Path(tree.__file__),Path(p.base.__file__),Path(mix.games.__file__))},
            bank=ref["replay_banks"]["warmstart"],head=head,models={s:v[1] for s,v in parents.items()},
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},
            keys=KEYS,fresh=FRESH,updates=UPDATES,optimizer_draws=DRAWS,
            question="Independent full-bank qualification observed more paid winner origins and lower terminal first variance per decision under conserved-mass natural survival branching. Does that translate to actual ordinary unbranched recruit policy gains when all earlier decisions share their conditional terminal distribution?",
            design="Start exactly at seed-specific economic Gen24. Ordinary and split share the identical zero residual owner-visible entity actor and rank critic. Both sample all legal filtered actions at T=.5 in training. Hero decisions keep their economic scores. Unbranched ordinary greedy deployment. No extra visible inputs, privileged critic, scripted upgrade, reward for growth or tier, or search at deployment. Fixed 185-source complete field throughout.",
            sample="Per update SPLIT has 64 normal roots as two x32 with the qualified natural 3-then-4 descendant rule; ORDINARY has the same first 64 roots plus 6 independent normal roots, approximating the measured 1.09x decision cost. Exact cost may differ; receipts include native steps, batches, roots, active decisions, mass and unique draws. Independent keys across training seeds. Both use 8192 mass-proportional systematic shuffled optimizer draws per update. Retain exact logged native histories, including no-payment and early-death roots.",
            learning="For each ancestor before a split, terminal target is the rank histogram of all its descendants normalized by its own mass. A child action receives its own conditional target and ancestor mass. Objective terminal U=(4.5-rank+2.1*first)/4 only. Advantage is conditional U minus the pre-update state critic, no within-episode time normalization. Loss is clipped PPO with ratio [.85,1.15], per-root scaling by fixed 150, categorical rank loss .20, KL to economic anchor .025; AdamW .00025, wd .0005, clip norm 1, one pass of sixteen x512. Both arms and seeds 128 updates, fixed endpoint. Log resampling multiplicity separately from native actions. Resume from optimizer, weights, update and counter-based sampling keys.",
            evaluation="All final roles run 256 fresh identical ordinary cold starts. Split must beat ordinary, seed economic, own original on mean rank independently, mean own-original gain >=.10, at least one actual first and >=16 paid then bought-and-played roots per seed; first counts >= matched ordinary each, >=2 additional firsts across seeds. Report cross-parent differences and paired root intervals, separate actual placement outcomes. Development only; final quality and source isolation rules still apply."))
        if mode=="register":return
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.30)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda");experts=tree.data.controls.experts(cat,raw)
        if not (OUT/"engineering.json").exists():engineering(engine,field,net,cat,experts[19001])
        if mode=="engineering":return
        for i in range(1,UPDATES+1):
            for s in parents:
                for role in ROLES:
                    if paused():return
                    dest=OUT/str(s)/role/f"update-{i:03d}.json"
                    if dest.exists():continue
                    model,opt=load(cat,s,role,i-1);key=KEYS[s]+256*i
                    panels,rec=update(engine,field,net,experts[s],model,opt,key,role=="split")
                    ckpt=RUN/str(s)/role/dest.with_suffix(".pt").name
                    store.durable(ckpt,lambda fd:torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),
                        i=i,s=s,role=role,next_key=key+256),fd))
                    tape=dest.with_suffix(".json.gz");digest=c.gzip_write(tape,panels)
                    store.freeze(dest,dict(i=i,s=s,role=role,key=key,checkpoint=dict(path=str(ckpt),sha256=r.train.sha(ckpt)),
                        tapes_sha=digest,**rec))
                    print(s,role,i,"roots",rec["origins"],"partial targets",rec["partial_rank_labels"],flush=True)
        store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{UPDATES:03d}.json")["checkpoint"]
            for s in parents for role in ROLES})
        if not (OUT/"normal/results.json").exists():evaluate(engine,field,net,cat,parents,experts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","train"))
    main(parser.parse_args().mode)
