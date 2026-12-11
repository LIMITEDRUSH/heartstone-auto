"""Learn when a visible tech offer improves a real warband's projected combat."""
from pathlib import Path
import time

from bgagent.library import inject
import capture_recruit_tech_offers37 as capture

study, mix, c, np = capture.study, capture.mix, capture.c, capture.np
OUT = capture.OUT
SEEDS = {19001:705_000_000,29003:711_000_000}
TECH = capture.TECH


def entry(board,tier):
    return dict(board=board,tier=tier,stats={},counters=[],hand=[])


def features(board,offered,tag,slot,turn,tier):
    body=np.array([m["atk"]+m["hp"] for m in board],float)
    removed=board[slot] if slot>=0 else None
    strength=body[slot] if removed else 0.
    kw=removed["kw"] if removed else 0
    total=body.sum()
    common=np.array([turn/10,tier/6,len(board)/7,np.log1p(total)/6,np.log1p(body.max(initial=0))/5,
        np.log1p(strength)/5,strength/max(1,total),np.log1p(offered["atk"]+offered["hp"])/5,
        (len(board)<7),float(removed["golden"]) if removed else 0,kw.bit_count()/5,
        np.log1p(strength)/max(1,np.log1p(total)),(slot+1)/7],float)
    identity=np.array([tag==key for key in TECH],float)
    return np.r_[common,identity,np.outer(identity,common[[0,3,5,8]]).ravel(),
                 [(kw>>i)&1 for i in range(13)]]


def options(board,offers,legal,turn,tier):
    for o in offers:
        for slot in ([-1] if len(board)<7 else np.flatnonzero(legal)):
            m=o["minion"]
            after=list(board)
            if slot<0:
                after.append(m)
            else:
                after[slot]=m
            yield dict(card=o["id"],shop_slot=o["slot"],out=int(slot)),after,features(board,m,o["id"],slot,turn,tier)


def simulate(engine,template,board,tier,turn,op,key,trials):
    game=c.orjson.loads(template)
    game.update(seed=int(key),turn=int(turn),phase="Recruit")
    game["rng"]={"s":[mix.dev.exam.fnd.keyed("tech-combat",int(key),i) for i in range(4)]}
    inject(game,0,entry(board,tier),scale=1.)
    inject(game,1,op,scale=1.)
    native=engine.Game.from_json(c.orjson.dumps(game).decode())
    result=c.orjson.loads(native.debug(c.orjson.dumps(dict(cmd="combat_preview",a=0,b=1,n=trials,details=True)).decode()))
    records=result["trials"]
    if len(records)!=trials:
        raise ValueError("Incomplete matched combat")
    return np.array([-1 if r["truncated"] else r["winner"] for r in records])


def sample(engine,template,root,pool,key,n_opp,trials):
    moves=list(options(root["board"],root["offers"],root["sell_legal"],root["turn"],root["tier"]))
    if not moves:
        raise ValueError("Empty menu")
    t=root["turn"]
    band=t if t in pool else min(pool,key=lambda j:(abs(j-t),-j))
    choices=[(s,b) for s,b in pool[band] if s!=root.get("own_source")]
    rng=np.random.default_rng(key)
    scores=np.zeros(1+len(moves)); retained=0; opponents=[];cost=0
    for _ in range(n_opp):
        source,op=choices[int(rng.integers(len(choices)))]
        k=int(rng.integers(1,2**62))
        outcomes=np.stack([simulate(engine,template,board,root["tier"],t,op,k,trials)
                          for board in [root["board"],*[p[1] for p in moves]]])
        valid=np.all(outcomes>=0,axis=0)
        retained+=int(valid.sum());cost+=outcomes.size
        scores+=(np.sum(outcomes[:,valid]==0,axis=1)+.5*np.sum(outcomes[:,valid]==2,axis=1))
        opponents.append(dict(source=source,key=k,valid=int(valid.sum())))
    if retained:
        scores/=retained
    return dict(root=root["native"],own_source=root.get("own_source"),turn=t,tier=root["tier"],opponents=opponents,
        cards=[m["card"] for m in root["board"]],body=[m["atk"]+m["hp"] for m in root["board"]],
        moves=[p[0] for p in moves],x=[p[2].tolist() for p in moves],scores=scores.tolist() if retained else None,
        retained=retained,attempted_per_option=n_opp*trials,physical_combats=cost)


def fit(rows):
    valid=[r for r in rows if r["retained"]]
    x=np.concatenate([r["x"] for r in valid])
    y=np.concatenate([np.array(r["scores"][1:])-r["scores"][0] for r in valid])
    mass=np.concatenate([np.full(len(r["x"]),1/len(r["x"])) for r in valid])
    mean=np.average(x,weights=mass,axis=0);sd=np.maximum(.1,np.sqrt(np.average((x-mean)**2,weights=mass,axis=0)))
    z=np.column_stack([np.ones(len(x)),np.clip((x-mean)/sd,-5,5)])
    penalty=np.eye(z.shape[1])*(.05*mass.sum());penalty[0,0]=1.
    w=np.linalg.solve((z.T*mass)@z+penalty,z.T@(mass*y))
    return dict(weights=w.tolist(),mean=mean.tolist(),scale=sd.tolist(),fit_roots=len(valid))


def select(x,model):
    z=np.clip((np.array(x)-model["mean"])/model["scale"],-5,5)
    values=np.asarray(model["weights"])[0]+z@model["weights"][1:]
    i=int(values.argmax())
    return 1+i if values[i]>.03 else 0


def evaluate(rows,model,s):
    gains=[];changed=0;counts={}
    for r in rows:
        if not r["retained"]:
            continue
        picked=select(r["x"],model)
        scores=np.array(r["scores"])
        # Static control always takes the first offered tech at the weakest-body slot.
        fallback=int(np.argmin([r["body"][a["out"]] if a["out"]>=0 else 0 for a in r["moves"]]))+1
        gains.append([scores[picked]-scores[0],scores[picked]-scores[fallback],scores[fallback]-scores[0]])
        changed+=picked!=0
        tag=r["moves"][0]["card"]
        counts[tag]=counts.get(tag,0)+1
    a=np.asarray(gains)
    intervals=np.quantile(a[np.random.default_rng(s).integers(len(a),size=(10000,len(a)))].mean(1),
                          [.025,.975],axis=0).T
    est=a.mean(0)
    return dict(retained_roots=len(a),offers=counts,selected=int(changed),estimate=est.tolist(),ci=intervals.tolist(),
                passed=bool(len(a)>=30 and changed>=6 and est[0]>0 and est[1]>=-.01))


def main():
    with mix.research.run_lock(OUT):
        if not mix.read(OUT/"capture-results.json")["qualified_for_local_learning"]:
            raise ValueError("Insufficient natural market coverage")
        engine,bank,catalog,_,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        split=mix.read(mix.research.OUT/"sale-combat-v1/protocol.json")["original_training_only_source_split"]
        order=mix.fields(bank,raw)[0][0][1]
        pools={k:{t:[(s,b) for s,b in zip(order[t],v,strict=True) if split.get(s)==k]
                  for t,v in bank.items()} for k in ("fit","held")}
        initial=c.orjson.loads(mix.dev.exam.fnd.env_at(engine,1,702312372).save(0))["game"]
        template=c.orjson.dumps(initial)
        plain={}
        for tag in TECH:
            g=engine.Game.from_json(template.decode())
            g.debug(c.orjson.dumps(dict(cmd="add_minion",p=0,zone="board",card=tag)).decode())
            m=c.orjson.loads(g.state_json())["players"][0]["board"][-1]
            if catalog.cards[m["card"]+1]["id"]!=tag:
                raise ValueError("Wrong native card")
            plain[tag]=m
        files=[OUT/f"natural-{s}-{i:03d}.json.gz" for s in SEEDS for i in range(1,5)]
        roots=sum((c.read_gz(f)["roots"] for f in files),[])
        protocol=OUT/"learning-protocol.json"
        implementation=study.train.sha(Path(__file__))
        original="bcba6a9cb47f61f9f304f25fc27185d6460244aee5fc8100492940c9cecc624b"
        identity=implementation
        if protocol.exists() and mix.read(protocol)["code"]==original:
            identity=original
            study.store.freeze(OUT/"archive-read-amendment.json",dict(previous=original,current=implementation,
                change="Explicitly read the eight signed source archives on restart; the completed held combat output shares their former glob prefix. Collection, fitting, gates, metrics and already computed results are unchanged."))
        study.store.freeze(protocol,dict(code=identity,
            roots={f.name:study.train.sha(f) for f in files},keys=SEEDS,bank=ref["replay_banks"]["warmstart"],
            fit="Two independent sets of 768 synthetic own training warbands. Sample same/one/two earlier turns, require printed tech tier <= current tavern level and at least three owned units. All affordable insertions at end if space, otherwise all single-slot replacements. Opponent independently drawn from fitting sources at the current turn. Four opponent draws x four common native battles.",
            held="All qualifying actual shops in 256 prespecified native starts, with actual offered minion stats. Frozen same twelve opposing-roster draws x eight common native battles per root for both fits, from the distinct 27-source partition. Features only from own visible lineup, tier, offer and position. No actual future opponent or outcome in predictor. Whole root retained if at least one complete common trial.",
            target="Change in neutral-roster native win plus half-tie score against keeping the current board. Raw source states projected as in the recorded board environment. Synthetic replacements do not simulate their gold, lost sale abilities, recruit triggers, placement costs, hero or trinket synergies.",
            gate="Both fits must select at least 6 of at least 30 eligible natural held roots, have positive mean gain vs keeping, and trail always taking first offered tech at the weakest-body slot by no more than .01 expected combat points. Prospectively qualify for an actual full-game legal transaction check only. No claim of rank or investment benefit.",
            output_columns=["predicted trade versus no trade","predicted versus always taking tech","always taking tech versus no trade"],
            native=engine.build_info()["source_hash"],plain_native_card_hash=c.array_sha(np.array([plain[k]["card"] for k in TECH]))))
        for s,start in SEEDS.items():
            folder=OUT/str(s)
            for i in range(24):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                dest=folder/f"fit-block-{i:03d}.json.gz"
                if dest.exists():
                    continue
                rows=[];rng=np.random.default_rng(start+1000*i)
                for lane in range(32):
                    t=7+(i+lane)%7;past=t-(lane+i)%3
                    tag=TECH[(0,0,1,2)[(lane//3+i)%4]]
                    required=catalog.by_id[tag]["tier"]
                    choices=[(k,v) for k,v in pools["fit"][past] if len(v["board"])>=3 and v["tier"]>=required]
                    if not choices:
                        continue
                    origin,a=choices[int(rng.integers(len(choices)))]
                    root=dict(native=start+i*1000+lane,own_source=origin,turn=t,tier=a["tier"],board=a["board"],
                        offers=[dict(slot=0,id=tag,minion=plain[tag])],sell_legal=[True]*len(a["board"]))
                    rows.append(sample(engine,template,root,pools["fit"],int(rng.integers(2**62)),4,4))
                c.gzip_write(dest,dict(rows=rows,requested=32,completed=len(rows)))
            fitfile=folder/"model.json"
            if not fitfile.exists():
                rows=sum((c.read_gz(f)["rows"] for f in sorted(folder.glob("fit-block-*.json.gz"))),[])
                study.store.freeze(fitfile,fit(rows))
        test_file=OUT/"natural-combats.json.gz"
        if not test_file.exists():
            rows=[sample(engine,template,r,pools["held"],702_650_000+j,12,8) for j,r in enumerate(roots)]
            c.gzip_write(test_file,rows)
        held=c.read_gz(test_file);scores={s:evaluate(held,mix.read(OUT/str(s)/"model.json"),s) for s in SEEDS}
        fitcost={s:sum(r["physical_combats"] for f in (OUT/str(s)).glob("fit-block-*.json.gz")
                         for r in c.read_gz(f)["rows"]) for s in SEEDS}
        study.store.freeze(OUT/"local-results.json",dict(by_seed=scores,scheduled_natural=len(roots),
            trained_combat_trials=fitcost,held_combat_trials=sum(r["physical_combats"] for r in held),
            passed_both=all(v["passed"] for v in scores.values()),new_full_games=0))
        print(scores,flush=True)


if __name__=="__main__":
    main()
