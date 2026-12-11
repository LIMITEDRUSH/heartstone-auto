"""Matched recurrent PPO on independent or temporally associated replay opponents."""
import argparse
from pathlib import Path
from unittest.mock import patch

import qualify_rival_persistence37 as linkage
import serial_recorded_seats37 as draws
import train_round_memory_ppo37 as train

r,mix,c,torch,np,store=train.r,train.mix,train.c,train.torch,train.np,train.store
OUT=mix.research.OUT/"serial-rivals-ppo-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:118_517_000,29003:121_517_000}
FRESH=tuple(124_517_000+64*i for i in range(8))
ROLES=("independent","serial")
UPDATES=64


def paused():
    return (mix.research.RUN/"pause.requested").exists()


def load(cat,s,role,update,initial):
    key=f"{s}-recurrent"
    ref=initial[key] if not update else mix.read(OUT/str(s)/role/f"update-{update:03d}.json")["checkpoint"]
    path=Path(ref["path"])
    r.train.old.expect_sha(path,ref["sha256"])
    blob=torch.load(path,map_location="cuda",weights_only=True)
    expected=(update,role) if update else (32,"recurrent")
    if (blob["i"],blob["role"])!=expected or blob["s"]!=s:
        raise ValueError("Unexpected starting policy")
    model,opt=train.agent(cat,s,"recurrent")
    model.load_state_dict(blob["model"]);opt.load_state_dict(blob["optimizer"])
    return model,opt


def update(engine,field,net,expert,model,opt,key,quota,rho):
    sampled=[]
    def seats(*args):
        seat=draws.Seats(*args,rho=rho)
        sampled.append(seat)
        return seat
    with patch.object(mix.games,"SourceSeats",seats):
        record=train.update(engine,field,net,expert,model,opt,key,quota)
    record["draws_and_learner_encounters"]=[s.audit() for s in sampled]
    if not all(v["all_draws"] and any(f["status"]=="linked" and not f["ghost"] for f in v["fights"])
               for v in record["draws_and_learner_encounters"]):
        raise ValueError("No verified drawn and encountered real rival")
    return record


def sampler_check(rho):
    z=np.stack([draws.innovations(541719,i,0,1) for i in range(8192)])
    other=np.stack([draws.innovations(541719,i,0,2) for i in range(8192)])
    checks={}
    for value in (0.,rho):
        q=np.stack([draws.quantiles(row,value) for row in z])
        counts=np.stack([np.bincount(np.minimum((v*10).astype(int),9),minlength=10) for v in q.T])/len(z)
        corr=float(np.corrcoef(draws.ndtri(q[:,:-1]).ravel(),draws.ndtri(q[:,1:]).ravel())[0,1])
        between=float(np.corrcoef(draws.ndtri(q).ravel(),np.stack([draws.ndtri(draws.quantiles(row,value)) for row in other]).ravel())[0,1])
        err=float(np.abs(counts-.1).max())
        if err>.022 or abs(corr-value)>.025 or abs(between)>.035:raise ValueError("Board draw law failed fixed numerical check")
        checks[str(value)]=dict(roots=len(z),turns=q.shape[1],max_decile_error=err,latent_adjacent_correlation=corr,cross_seat_correlation=between)
    return checks


def field_fixture(engine,field,net,experts,cat,initial,rho):
    results={}
    for s in KEYS:
        key=mix.DEV_BLOCKS[0]
        model,_=load(cat,s,"serial",0,initial);model.eval()
        def rollout(value):
            measured=[]
            def create(*args):
                obj=draws.Seats(*args,rho=value);measured.append(obj);return obj
            with patch.object(mix.games,"SourceSeats",create):
                actor=train.Controller(experts[s],model,32,key)
                *_,rows=mix.games.rollout(engine,field[0],net,key,32,actor,trace=True,source_order=field[1])
            return rows,measured[0].audit()
        vanilla,refaudit=rollout(None)
        reference=c.read_gz(train.OUT/"dev-032"/f"{s}-recurrent"/f"{key}.json.gz")
        for a,b in zip(vanilla,reference,strict=True):
            if any(a[k]!=b[k] for k in ("actions","placement","native_seed","sources")):raise ValueError("Source logger changed native path")
        iid,ia=rollout(0.)
        serial,sa=rollout(rho)
        changed=0
        for a,b,old in zip(iid,serial,vanilla,strict=True):
            early=lambda g,t:[x for x in g["sources"] if x[0]<=t]
            if early(a,4)!=early(old,4) or early(a,5)!=early(b,5) or a["native_seed"]!=b["native_seed"]:
                raise ValueError("Early shared exposure failed")
            changed+=a["sources"]!=b["sources"]
        if changed<16:raise ValueError("Temporal training arms did not actually differ")
        results[s]=dict(native_origins=32,verified_warm_trajectory=32,changed_rival_streams=changed,
            encounters={"original":refaudit,"independent":ia,"serial":sa})
    return results


def evaluate(engine,field,net,experts,cat,parents,initial,fresh):
    folder=OUT/("normal" if fresh else "dev")
    keys=FRESH if fresh else mix.DEV_BLOCKS
    runs={}
    for s,(p,h) in parents.items():
        r.train.old.expect_sha(p,h);parent=c.load_policy(p,"cuda")
        for role in ("parent","economic","start",*ROLES):
            label=f"{s}-{role}";runs[label]=[]
            if role in (*ROLES,"start"):
                model,_=load(cat,s,role,0 if role=="start" else UPDATES,initial);model.eval()
            for key in keys:
                if paused():return
                file=folder/label/f"{key}.json.gz"
                if not fresh and role in ("parent","economic","start"):
                    ref={"parent":mix.OUT/"dev"/f"parent-{s}","economic":r.opening.OUT/"dev"/f"24-{s}",
                         "start":train.OUT/"dev-032"/f"{s}-recurrent"}[role]
                    file=ref/f"{key}.json.gz"
                    if not file.exists():raise ValueError("Expected locked warm comparator")
                if not file.exists():
                    actor=(None if role=="parent" else experts[s]) if role in ("parent","economic") else train.Controller(experts[s],model,32,key)
                    *_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else net,key,32,
                        actor,trace=True,source_order=field[1])
                    c.gzip_write(file,rows)
                runs[label].append(c.read_gz(file))
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={};gains=[];admit=[]
    for s in parents:
        for role in ROLES:
            label=f"{s}-{role}"
            refs=[f"{p}-parent" for p in parents]+[f"{s}-economic",f"{s}-start"]
            if role=="serial":refs.append(f"{s}-independent")
            paired[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
            if role=="serial":
                point=lambda k:paired[label][k]["estimate"][0]
                gains.append(point(f"{s}-parent"))
                admit.append(all(point(f"{s}-{k}")>0 for k in ("parent","economic","start","independent")) and
                    absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
    store.freeze(folder/"results.json",dict(absolute=absolute,paired=paired,passes=bool(all(admit) and np.mean(gains)>=.10)))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        result=mix.read(linkage.OUT/"results.json")
        if not result["qualified"]:raise ValueError("Real opponent persistence did not qualify")
        halves=mix.read(linkage.OUT/"protocol.json")["halves"]
        rho=draws.estimate(result,sum(halves,[]))
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD)
        init_path=train.OUT/"lock-032.json";initial=mix.read(init_path)
        store.freeze(OUT/"protocol.json",dict(files={p.name:r.train.sha(p) for p in
            (Path(__file__),Path(draws.__file__),Path(train.__file__),Path(train.mem.__file__),Path(mix.games.__file__))},
            linkage=r.train.sha(linkage.OUT/"results.json"),rho=rho,half_rhos=[draws.estimate(result,h) for h in halves],
            initial=r.train.sha(init_path),donor=head,economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},
            parents={s:v[1] for s,v in parents.items()},bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],
            groups=groups,keys=KEYS,updates=UPDATES,quota=train.QUOTA,fresh=FRESH,
            hypothesis="Change within-seat opponent strength persistence only. Whole legal unscaled rows, seven distinct independently sampled seats and within-turn probabilities unchanged in law before survival selection. The association of body percentiles within the same return matchup was measured in training recordings; it is not a complete validation of Gaussian dynamics or real opponent difficulty.",
            sampler="Matched common iid standard Gaussian innovations per seat and origin. T5 stationary start, T6..14 lag-1 Gaussian AR for serial arm and rho=0 for matched independent arm. Map Phi(z) to uniform stable body-rank row. Rho on 0,.01,..,.95 chosen to match source-equal observed reduction in mean absolute percentile gap at actual lags. Original keyed sampler outside T5..14 and all odd updates. Even updates use the assigned draw. Rotate full and six disjoint training groups equally across exposure types. Keep environment draw selection and scout/ghost telemetry outside the policy.",
            training="Start both arms per seed at that seed's immutable recurrent 32-update policy and optimizer. Same full rules, public observation, economic backbone and rank objective, PPO solver, policy randomness and actual complete cold starts. 64 new updates x8192 per seed/arm; only training seat draws differ on even updates. Both see original field on half of updates. Draw and actual learner encounter strength recorded separately for four lanes per cohort, with ghost flags/lost terminal fights.",
            evaluation="At the fixed endpoint greedy standard independent original field only. Report paired outcomes against both original parents, economic and actual warm starting checkpoint, plus same-budget iid control. Serial role must beat own parent, economic, warm and iid in each seed, average own-parent improvement >=.10; >=16 games each with real paid and both later buy/play-family actions. Repeat gate on 256 new standard starts before 40-source development. Conditional library intervals; no change to formal standard or access to sealed."))
        store.freeze(OUT/"law-fixture.json",sampler_check(rho))
        if mode=="register":return
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.28)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda");experts=train.d.controls.experts(cat,raw)
        if not (OUT/"engineering.json").exists():
            store.freeze(OUT/"engineering.json",field_fixture(engine,fields[0],net,experts,cat,initial,rho))
        for i in range(1,UPDATES+1):
            field=0 if (i-1)%4<2 else 1+((i-1)//4)%6
            for s in parents:
                for role in ROLES:
                    if paused():return
                    file=OUT/str(s)/role/f"update-{i:03d}.json"
                    if file.exists():continue
                    model,opt=load(cat,s,role,i-1,initial);key=KEYS[s]+i*10000
                    param=None if i%2 else (rho if role=="serial" else 0.)
                    rec=update(engine,fields[field],net,experts[s],model,opt,key,train.QUOTA,param)
                    dest=RUN/str(s)/role/file.with_suffix(".pt").name
                    store.durable(dest,lambda fd:torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),
                        s=s,i=i,role=role,next_key=key+10000),fd))
                    store.freeze(file,dict(s=s,i=i,role=role,key=key,rho=param,field=field,total=i*train.QUOTA,
                        checkpoint=dict(path=str(dest),sha256=r.train.sha(dest)),**rec))
                    print(s,role,i,"paid",rec["paid"],"field",field,"rho",param,flush=True)
        store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{UPDATES:03d}.json")["checkpoint"] for s in parents for role in ROLES})
        if not (OUT/"dev/results.json").exists():evaluate(engine,fields[0],net,experts,cat,parents,initial,False)
        if paused():return
        if mix.read(OUT/"dev/results.json")["passes"]:evaluate(engine,fields[0],net,experts,cat,parents,initial,True)
        else:store.freeze(OUT/"normal/skipped.json",dict(reason="Original-field fixed endpoint did not clear gate"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","train"))
    main(parser.parse_args().mode)
