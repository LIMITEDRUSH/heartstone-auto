"""Qualify a training-only final-pair subgame against one full-strength recorded rival."""
import argparse
from pathlib import Path

import qualify_inherited_warbands37 as q

a,c,np,mix,study=q.archive,q.c,q.np,q.mix,q.study
OUT=mix.research.OUT/"final-duel-course-v1"
RUN=mix.research.RUN.parent/OUT.name
KEYS={19001:397_739_000,29003:402_739_000}
N,BLOCKS,FUTURES=8,8,3


def key(*parts):
    return a.F.keyed("final-duel-course-v1",*parts)


def prepare(engine,field,model,node):
    if "rank" in node:return None,dict(reason="learner finished before scheduled round",rank=node["rank"])
    seal=a.old.unpack(node);g=seal["native"]["game"]
    own=g["players"][0];alive=[p["id"] for p in g["players"][1:] if p["alive"]]
    if not alive:raise ValueError("Unfinished original has no living opponent")
    # Preserve scheduled opponent whenever real; a ghost pairing uses a uniform
    # living recorded seat selected independently of its hand, board, or HP.
    rival=own["next_opponent"] if own["next_opponent"] in alive else alive[key("ghost",node["native"])%len(alive)]
    remove=[i for i in alive if i!=rival]
    initial_health=[(p["health"],p["armor"]) for p in (own,g["players"][rival])]
    if remove:
        source=c.orjson.loads(c.orjson.dumps(g))
        for i in remove:source["players"][i]["health"]=0
        clone=engine.Game.from_json(c.orjson.dumps(source).decode())
        trigger=next((i for i in remove if clone.needs_action(i) and
                      np.frombuffer(clone.legal_mask(i),np.uint8)[a.L.A_FREEZE]),None)
        if trigger is None:return None,dict(reason="no lawful bookkeeping action on a retiring seat")
        # The accepted freeze belongs only to a retiring seat. The engine performs
        # ordinary elimination callbacks, pool returns, final ranking and pairing.
        clone.step(trigger,a.L.A_FREEZE)
        final=c.orjson.loads(clone.state_json())
    else:
        trigger=None;final=g
    living=[p["id"] for p in final["players"] if p["alive"]]
    if living!=[0,rival] or final["turn"]!=g["turn"] or final["phase"]!="Recruit":
        return None,dict(reason="native elimination callback altered the intended duel")
    if sorted(final["pairs"][0])!=[0,rival] or len(final["pairs"])!=1 or sorted(p["placement"] for p in final["players"] if not p["alive"])!=list(range(3,9)):
        raise ValueError("Invalid native final pair or retired placements")
    fk=dict(seal,native=dict(seal["native"],game=final))
    env=a.F.env_at(engine,1,key("carrier",node["native"]));filt=c.action_filter(model,env.n_slots)
    seats=c.MappedSeats(env,field[0],[seal["logical_hall"]],[seal["sampler_seed"]]);a.F.fork.install(env,0,fk,seats,filt)
    obs=env.observe()
    if not obs["ready"][0] or round(8*float(obs["features"][0,3]))!=2:raise ValueError("Final pair not visible on the learner's first decision")
    return dict(node,**a.packed(env,0,filt,seats,obs)),dict(reason="duel",rival=rival,retired=remove,trigger=trigger,
        original_alive=len(alive)+1,initial_hp_armor=initial_health,
        duel_hp_armor=[(p["health"],p["armor"]) for p in (final["players"][0],final["players"][rival])],
        original_hash=node["hash"])


def block(engine,field,net,expert,s,i,n):
    turn=7 if i%2==0 else 10;start=KEYS[s]+64*i
    roots=a.play(engine,field,net,expert,start,n,turn)
    duels=[];register=[]
    for root in roots:
        node,record=prepare(engine,field,net,root);duels.append(node);register.append(record)
    arch=RUN/str(s)/f"duels-{i:03d}.json.gz";c.gzip_write(arch,dict(duels=duels,roots=[v["native"] for v in roots]))
    allrows=[]
    for role,actor,policy in (("active",expert,1),("close",q.Close(expert),0)):
        specs=[];rows=[]
        for lane,node in enumerate(duels):
            for future in range(FUTURES):
                stream=key("rivals",roots[lane]["native"],future);action=key("policy",roots[lane]["native"],future)
                row=dict(role=role,native=roots[lane]["native"],turn=turn,rep=future,reason=register[lane]["reason"],
                    positive_fee_before=roots[lane]["paid"],environment_key=stream,action_key=action,won=None)
                allrows.append(row)
                if node is not None:
                    rows.append(row);specs.append((node,policy,stream,action))
        if specs:
            ends=a.play(engine,field,net,actor,key("duel-batch",s,i,role),len(specs),None,specs)
            for row,node,(root,_,_,_) in zip(rows,ends,specs,strict=True):
                if node["rank"] not in (1,2):raise ValueError("Duel ended outside final pair")
                row.update(won=int(node["rank"]==1),suffix=node["tape"][len(root["tape"]):],
                    sources=node["sources"][len(root["sources"]):],paid_after=node["paid"]-root["paid"])
    return dict(start=start,rows=allrows,register=register,arch=str(arch),sha=study.train.sha(arch))


def summarize(blocks):
    result={};values=[];eligible=True
    for s,parts in blocks.items():
        rows=[row for item in parts for row in item["rows"]]
        details={};units={};eligible_ids=None
        for role in ("active","close"):
            schedule=[v for v in rows if v["role"]==role]
            if len(schedule)!=N*BLOCKS*FUTURES:raise ValueError("Truncated duel schedule")
            samples=[v for v in schedule if v["won"] is not None]
            grid={(v["native"],v["rep"]):v for v in samples};ids=sorted({k[0] for k in grid})
            if eligible_ids is not None and eligible_ids!=ids:raise ValueError("Duel arms have different roots")
            eligible_ids=ids
            units[role]=np.array([[grid[i,k]["won"] for k in range(FUTURES)] for i in ids]).mean(1) if ids else np.array([])
            paid={v["native"] for v in samples if v["positive_fee_before"] and v["won"]}
            multi=[len({x[0] for x in v["suffix"]})>=2 for v in samples]
            details[role]=dict(eligible_roots=len(ids),completed_duels=len(samples),wins=sum(v["won"] for v in samples),
                paid_winning_roots=len(paid),two_or_more_operating_rounds=sum(multi),unavailable=len(schedule)-len(samples))
        delta=units["active"]-units["close"];values.append(delta)
        active=details["active"]
        win=active["wins"]/max(active["completed_duels"],1)
        multi=active["two_or_more_operating_rounds"]/max(active["completed_duels"],1)
        eligible=eligible and len(delta)>=40 and .1<=win<=.85 and active["paid_winning_roots"]>=8 and multi>=.5 and delta.mean()>0
        result[s]=details
    if all(len(v) for v in values):
        rng=np.random.default_rng(37911)
        boot=np.mean([rng.choice(x,(6000,len(x))).mean(1) for x in values],axis=0)
        gain=float(np.mean([v.mean() for v in values]));lo,hi=np.quantile(boot,[.025,.975])
        eligible=bool(eligible and gain>=.08 and lo>0)
        contrast=dict(by_seed=[float(v.mean()) for v in values],gain=gain,ci95=[lo,hi])
    else:eligible=False;contrast=None
    return dict(by_seed=result,active_minus_close=contrast,eligible=eligible)


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0];head=mix.read(study.donor.HEAD)
        p=OUT/"protocol.json"
        study.store.freeze(p,dict(code=study.train.sha(Path(__file__)),bank=ref["replay_banks"]["warmstart"],
            evidence=study.train.sha(q.OUT/"qualification.json"),engine=engine.build_info()["source_hash"],head=head,keys=KEYS,
            objective="The previous full roster curriculum changed the owned lineup but produced only +.076 mean rank for active later recruiting vs simply closing. Is subsequent operating behavior consequential in an isolated final duel against a full-strength recorded seat? Keep the learner's own naturally attained roster, HP, shop, costs, available tribes and actual paid history. No gifted board. This is a synthetic training-only two-survivor subgame, and duel wins cannot count as normal-game crowns.",
            protocol="Schedule 64 ordinary openings per seed, alternating T7 and T10 in 8-root blocks. Use the current announced living opponent or a predefined uniform living seat when paired with a ghost. On the clone set the other living seats to zero health; one legal freeze by a departing seat invokes actual native elimination hooks, placement assignment, pool returns and pair repair. Retain the round's natural initial damage-cap accounting. Record every rejected/previously finished root. Each usable duel and arm has three independent new successor streams drawn from the existing 185 sources, paired across arms. Full recruit actor samples Gen24 at .5 and closing witness ends whenever legal, with ordinary argmax for mandatory prompts. Report real duel wins and operating-round exposure, separate from any normal-placement claim.",
            qualification="Each seed >=40 supported distinct roots, 10–85% active duel wins, >=8 distinct previously paid roots winning a duel, >=50% active opportunities with at least two distinct recruit rounds, positive active-minus-close win fraction. Pooled active advantage >=8 percentage points and root-stratified lower 95% >0. Only then consider head-to-head terminal training mixed with ordinary full games against a normal-start-only control."))
        if mode=="register":return
        study.donor.torch.set_num_threads(1);study.donor.torch.cuda.set_per_process_memory_fraction(.18)
        study.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda");experts=a.donors.experts(catalog,raw)
        if mode=="smoke":
            b=block(engine,field,net,experts[19001],19001,202,4)
            if sum(v["reason"]=="duel" for v in b["register"])<2:raise ValueError("Insufficient engineering coverage on native duels")
            c.gzip_write(OUT/"engineering.json.gz",b)
            study.store.freeze(OUT/"engineering.json",dict(protocol=study.train.sha(p),attempted=4,duels=sum(v["won"] is not None for v in b["rows"])));return
        if mix.read(OUT/"engineering.json")["protocol"]!=study.train.sha(p):raise ValueError("Unverified current duel construction")
        blocks={s:[] for s in KEYS}
        for i in range(BLOCKS):
            for s in KEYS:
                if (mix.research.RUN/"pause.requested").exists():return
                file=OUT/str(s)/f"block-{i:02d}.json.gz"
                if not file.exists():c.gzip_write(file,block(engine,field,net,experts[s],s,i,N))
                blocks[s].append(c.read_gz(file))
        study.store.freeze(OUT/"qualification.json",summarize(blocks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["register","smoke","qualify"])
    main(parser.parse_args().mode)
