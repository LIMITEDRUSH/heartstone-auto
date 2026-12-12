"""Test whether learning entity-dependent transaction consequences improves ordinary terminal PPO."""
import argparse
from pathlib import Path

import train_recruit_consequences37 as pretrain
import train_survival_credit37 as ordinary

p,r,mix,c,torch,np,store=ordinary.p,ordinary.r,ordinary.mix,ordinary.c,ordinary.torch,ordinary.np,ordinary.store
OUT=mix.research.OUT/"consequence-encoder-ppo-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:181_923_000,29003:185_923_000}
FRESH=tuple(189_923_000+64*i for i in range(8))
UPDATES=96


def load(cat,s,role,i,encoders):
    torch.manual_seed(s)
    model=p.Actor(cat).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.0005)
    rec=encoders[f"{s}-{role}"] if i==0 else mix.read(OUT/str(s)/role/f"update-{i:03d}.json")["checkpoint"]
    path=Path(rec["path"]);r.train.old.expect_sha(path,rec["sha256"])
    blob=torch.load(path,map_location="cuda",weights_only=True)
    if i==0:
        if set(blob)!=set(pretrain.ENCODER):raise ValueError("Unexpected pretrained tensors")
        for k in pretrain.ENCODER:getattr(model,k).load_state_dict(blob[k])
    else:
        if (blob["s"],blob["role"],blob["i"],blob["next_key"])!=(s,role,i,KEYS[s]+256*(i+1)):
            raise ValueError("Wrong PPO restore position")
        model.load_state_dict(blob["model"]);opt.load_state_dict(blob["optimizer"])
    return model,opt


def engineering(engine,field,net,cat,experts,encoders):
    proof={}
    for s in KEYS:
        key=KEYS[s]-512
        models=[load(cat,s,role,0,encoders)[0].eval() for role in pretrain.ROLES]
        for attr in ("global_head","entity","pair","critic"):
            a,b=[getattr(model,attr).state_dict() for model in models]
            if any(not torch.equal(a[k],b[k]) for k in a):raise ValueError("Initial action or value head differs")
        warm=sum(float((x-y).abs().sum()) for x,y in zip(models[0].unit.parameters(),models[1].unit.parameters(),strict=True))
        if warm<=0:raise ValueError("No representation treatment")
        reference=None
        for model in (None,*models):
            actor=experts[s] if model is None else p.Scores(experts[s],model,16)
            _,_,rows=mix.games.rollout(engine,field[0],net,key,16,actor,trace=True,source_order=field[1])
            if reference is None:reference=rows
            elif rows!=reference:raise ValueError("Encoding warm start changed initial native policy")
        proof[s]=dict(ordinary_roots=16,identical_action_placement_source_records=True,unit_l1_distance=warm)
    store.freeze(OUT/"engineering.json",proof)


def evaluate(engine,field,net,cat,parents,experts,encoders):
    runs={}
    for s,(path,h) in parents.items():
        r.train.old.expect_sha(path,h);parent=c.load_policy(path,"cuda")
        for role in ("parent","economic",*pretrain.ROLES):
            label=f"{s}-{role}";runs[label]=[]
            if role in pretrain.ROLES:model=load(cat,s,role,UPDATES,encoders)[0].eval()
            for key in FRESH:
                if ordinary.paused():return
                dest=OUT/"normal"/label/f"{key}.json.gz"
                if not dest.exists():
                    policy=p.Scores(experts[s],model,32) if role in pretrain.ROLES else experts[s] if role=="economic" else None
                    _,_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else net,key,32,policy,
                                               trace=True,source_order=field[1])
                    c.gzip_write(dest,rows)
                runs[label].append(c.read_gz(dest))
    absolute={k:mix.dev.score(sum(rows,[])) for k,rows in runs.items()};paired={};passes=[];gain=[]
    for s in parents:
        for role in pretrain.ROLES:
            label=f"{s}-{role}"
            controls=[f"{t}-parent" for t in parents]+[f"{s}-economic"]
            if role=="entity":controls.append(f"{s}-family")
            paired[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in controls}
            if role=="entity":
                m=absolute[label]
                gain.append(paired[label][f"{s}-parent"]["estimate"][0])
                passes.append(all(record["estimate"][0]>0 for record in paired[label].values()) and m["first"]>=1
                    and m["first"]>=absolute[f"{s}-family"]["first"] and m["paid_then_buy_and_play_or_magnetize"]>=16)
    store.freeze(OUT/"normal/results.json",dict(absolute=absolute,paired=paired,qualifies=bool(all(passes) and np.mean(gain)>=.10)))


def main(mode):
    OUT.mkdir(exist_ok=True)
    with mix.research.run_lock(OUT):
        store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),pretrain=r.train.sha(pretrain.OUT/"training-protocol.json"),
            rollout=r.train.sha(Path(ordinary.__file__)),actor=r.train.sha(Path(p.__file__)),keys=KEYS,fresh=FRESH,
            roles=pretrain.ROLES,updates=UPDATES,admission="Only if the independently held transaction-prediction gate specified in the registered pretraining passes in both seeds. No learned effect score added to action scores or rewards.",
            manipulation="Only initialize card embedding, entity MLP and state context MLP from the corresponding locked action-entity or action-family native prediction arm. Discard the regression head, reset both action and public rank heads identically and both AdamW states to empty. Verify both initial greedy complete trajectories equal each seed's own original Gen24 baseline.",
            training="All ordinary full-rule eight-seat cold starts from fixed 185-source bank. Both roles per seed use same 70 natural openings per update (32+32+6), selection and optimizer streams. Exactly the unbranched survival-training sampler and update, without any survival splitting: 8192 systematic shuffled optimizer draws, sixteen x512, true terminal (4.5-rank+2.1*first)/4, state-only public rank baseline; PPO clip .15, rank CE .20, KL anchor .025, AdamW .00025 wd .0005 grad norm 1. Ninety-six complete updates per role per seed, fixed final checkpoint. No actor reads targets, private rivals, simulated futures or the outcome probe.",
            gate="At the fixed endpoint run both PPO arms, economic and original parent seeds on identical 256 new ordinary greedy starts. Entity must beat matched family, own economic and both original parents in each seed, mean own-parent gain >=.10, at least one first per seed, first at least matched family and >=16 natural paid-and-operated roots/seed. Then 40-source development only. Standard formal rank, first, safeguards, timing/continuation and sealed gates still apply."))
        if mode=="register":return
        qualified=mix.read(pretrain.OUT/"held.json")
        if not qualified["qualifies"]:
            store.freeze(OUT/"skipped.json",dict(qualification=r.train.sha(pretrain.OUT/"held.json"),reason="Held representation gate failed"))
            return
        encoders=mix.read(pretrain.OUT/"encoders.json")
        engine,bank,cat,parents,ref=r.train.field.inputs();raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0];head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"inputs.json",dict(encoders=encoders,qualification=r.train.sha(pretrain.OUT/"held.json"),
            bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],head=head,
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},parents={s:v[1] for s,v in parents.items()}))
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.30)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda")
        experts=ordinary.tree.data.controls.experts(cat,raw)
        from continue_public_standing_ppo37 import deferred_opponent_discover
        with deferred_opponent_discover():
            if not (OUT/"engineering.json").exists():engineering(engine,field,net,cat,experts,encoders)
            for i in range(1,UPDATES+1):
                for s in parents:
                    for role in pretrain.ROLES:
                        if ordinary.paused():return
                        dest=OUT/str(s)/role/f"update-{i:03d}.json"
                        if dest.exists():continue
                        model,opt=load(cat,s,role,i-1,encoders);key=KEYS[s]+256*i
                        panels,receipt=ordinary.update(engine,field,net,experts[s],model,opt,key,False)
                        ckpt=RUN/str(s)/role/dest.with_suffix(".pt").name
                        store.durable(ckpt,lambda fd:torch.save(dict(s=s,role=role,i=i,next_key=key+256,model=model.state_dict(),
                            optimizer=opt.state_dict()),fd))
                        tape=c.gzip_write(dest.with_suffix(".json.gz"),panels)
                        store.freeze(dest,dict(i=i,s=s,role=role,key=key,checkpoint=dict(path=str(ckpt),sha256=r.train.sha(ckpt)),
                            tape_sha=tape,**receipt))
                        print(i,s,role,receipt["eligible_decisions"],flush=True)
            store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{UPDATES:03d}.json")["checkpoint"]
                for s in parents for role in pretrain.ROLES})
            if not (OUT/"normal/results.json").exists():evaluate(engine,field,net,cat,parents,experts,encoders)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","train"))
    main(cli.parse_args().mode)
