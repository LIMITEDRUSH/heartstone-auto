"""Learn which owned minion is costly to sell, using matched native combat trials."""
from collections import defaultdict
import hashlib
from pathlib import Path
import time

from bgagent.library import inject
import train_full_board37 as donor

np,c,L,store,mix = donor.np,donor.c,donor.war.L,donor.store,donor.mix
OUT = mix.research.OUT/"sale-combat-v1"
KEYS = {19001:854_100_000,29003:864_100_000}
MILESTONES = (5,20,60)
ROOTS,TRIALS = 32,12


def features(board,turn):
    present = board[:,0]>0
    b = board[present]
    a,h = np.log1p(np.maximum(0,10*b[:,1])),np.log1p(np.maximum(0,10*b[:,2]))
    flags=b[:,5:]
    slots=np.flatnonzero(present)/6
    return np.column_stack((a,h,a+h,a*h/12,b[:,4],slots,flags,
        a[:,None]*flags/4,h[:,None]*flags/4,(turn/10)*flags,
        (a-a.mean())[:,None]*flags,(h-h.mean())[:,None]*flags,
        ((slots-.5)[:,None])*flags)).clip(-8,8)


def fit(rows):
    keys=sorted({k for r in rows for k in r["cards"]})
    ids={k:i for i,k in enumerate(keys)}
    design=[]; outcomes=[]
    for r in rows:
        x=np.array(r["x"])
        width=x.shape[1]
        n=len(x)
        cards=np.zeros((n,len(keys)))
        cards[np.arange(n),[ids[k] for k in r["cards"]]]=1
        x=np.column_stack((x,cards))
        strength=-np.array(r["leave_one_out"],float)
        # Comparisons keep the number of minions equal. A high fitted value
        # means the board fared worse when this particular minion was removed.
        design.append((x-x.mean(0))/np.sqrt(n))
        outcomes.append((strength-strength.mean())/np.sqrt(n))
    x,y=np.concatenate(design),np.concatenate(outcomes)
    ridge=np.diag(np.r_[np.full(width,1.25),np.full(len(keys),2.5)])
    w=np.linalg.solve(x.T@x+ridge,x.T@y)
    return dict(shared=w[:width].tolist(),cards={str(k):float(v) for k,v in zip(keys,w[width:],strict=True)})


def predict(x,keys,model):
    return x@model["shared"]+np.array([model["cards"].get(str(k),0) for k in keys])


def held_score(rows,model,key):
    units=defaultdict(list)
    accepted=informative=changed=0
    for r in rows:
        body=np.array(r["body"])
        values=predict(np.array(r["x"]),r["cards"],model)
        base,selected=int(body.argmin()),int(values.argmin())
        win=r["leave_one_out"]
        actual=win[selected]-win[base]
        units[r["own_source"]].append(actual)
        informative+=int(max(win)>min(win))
        changed+=int(selected!=base)
        accepted+=1
    means=np.array([np.mean(v) for v in units.values()])
    boot=np.random.default_rng(key).choice(means,(6000,len(means))).mean(1)
    return dict(roots=accepted,informative=informative,changed=changed,
                own_sources=len(units),source_equal_win_plus_half_tie_gain=float(means.mean()),
                fixed_opponent_pool_own_source_95=np.quantile(boot,[.025,.975]).tolist(),
                scope="Held training-bank source partition on both sides; interval groups own source, conditional on fixed opposing sample pool.")


def combat(engine,game):
    native=engine.Game.from_json(c.orjson.dumps(game).decode())
    info=c.orjson.loads(native.debug(c.orjson.dumps(dict(cmd="combat_preview",a=0,b=1,n=TRIALS,details=True)).decode()))
    trials=info["trials"]
    if len(trials)!=TRIALS:
        raise ValueError("Incomplete native trial group")
    return [(-1 if t["truncated"] else t["winner"]) for t in trials]


def block(engine,template,pool,key):
    rng=np.random.default_rng(key)
    out=[]; missed=0; previews=0
    for i in range(ROOTS):
        turn=5+(i+key//1000)%9
        bank=pool[turn]
        # At least three owned minions give a nontrivial sale decision. Only
        # known board structure and source identity determine this draw.
        possible=[v for v in bank if len(v[1]["board"])>=3]
        own,entry=possible[int(rng.integers(len(possible)))]
        others=[v for v in bank if v[0]!=own and len(v[1]["board"])>=1]
        other,op=others[int(rng.integers(len(others)))]
        game=c.orjson.loads(template)
        game["seed"]=int(rng.integers(1,2**62));game["turn"]=turn;game["phase"]="Recruit"
        inject(game,0,entry,scale=1.);inject(game,1,op,scale=1.)
        full=game["players"][0]["board"]
        native=engine.Game.from_json(c.orjson.dumps(game).decode())
        view,ids=native.observe(0)
        b=np.frombuffer(view,np.float32)[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
        cards=np.frombuffer(ids,np.int32)[slice(*L.C["board"])][b[:,0]>0].tolist()
        if cards!=[m["card"]+1 for m in full]:
            raise ValueError("Minion slot or card alignment changed")
        cases=[combat(engine,game)]
        for j in range(len(full)):
            game["players"][0]["board"]=full[:j]+full[j+1:]
            cases.append(combat(engine,game))
        previews+=len(cases)*TRIALS
        arr=np.asarray(cases)
        if (arr<0).any():
            missed+=1
            continue
        score=((arr==0)+.5*(arr==2)).mean(1)
        out.append(dict(own_source=own,opposing_source=other,key=game["seed"],turn=turn,cards=cards,
                        body=[m["atk"]+m["hp"] for m in full],x=features(b,turn).tolist(),
                        full=float(score[0]),leave_one_out=score[1:].tolist(),winners=cases))
    return dict(key=key,attempts=ROOTS,native_combat_trials=previews,truncated_roots=missed,rows=out)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,_,_,ref=donor.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        roster=mix.read(mix.research.OUT/"opening-economy-v1/training-source-timing.json")["training_sources"]
        order=sorted(roster,key=lambda v:hashlib.sha256(("37-sale-predictor/"+v).encode()).digest())
        assert len(set(order))==129
        split={v:"fit" if i<102 else "held" for i,v in enumerate(order)}
        sources=defaultdict(list)
        for r in raw["rows"]:
            sources[r["turn"]].append(r["game"])
        pools={k:{t:[(src,x) for src,x in zip(sources[t],items,strict=True) if split.get(src)==k]
                  for t,items in bank.items()} for k in ("fit","held")}
        template=c.orjson.dumps(c.orjson.loads(mix.dev.exam.fnd.env_at(engine,1,851_001_000).save(0))["game"])
        store.freeze(OUT/"protocol.json",dict(native=engine.build_info()["source_hash"],training_bank=ref["replay_banks"]["warmstart"],
            original_training_only_source_split=split,seeds=KEYS,milestones=MILESTONES,roots_per_block=ROOTS,matched_trials=TRIALS,
            code=donor.train.sha(Path(__file__)),context="Neutral heroes and no player secrets, same 37.2 recorded-board projection as the training field, full native start-of-combat effects, identical random keys across removals; neither true future opponents nor opponent hidden state are deployment features.",
            objectives="Predict relative cost of removing each currently held minion. All alternatives fight with one fewer minion. Equal training weight per menu, linear ridge on own card, public attributes/keywords/position. Separate 102 fitting and 27 held sources for both physical sides, held every fifth block. This measures projected combat, not long-term rank or optimal shopping.",
            gate="For each independent fit, require at least 20 informative held menus and positive source-equal combat gain against selling the smallest body before testing native rank transfer. No tuning on held examples. Normal seven-opponent field needed to test rank and compare actual relative gain over deployable donor."))
        for i in range(1,MILESTONES[-1]+1):
            for s in KEYS:
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder=OUT/str(s);f=folder/f"block-{i:03d}.json.gz"
                if not f.exists():
                    key=KEYS[s]+1000*i
                    part="held" if not i%5 else "fit"
                    t=time.monotonic()
                    receipt=block(engine,template,pools[part],key)
                    c.gzip_write(f,dict(**receipt,block=i,partition=part,seconds=time.monotonic()-t))
                    print(s,i,part,receipt["native_combat_trials"],flush=True)
                if i in MILESTONES and not (folder/f"fit-{i:03d}.json").exists():
                    rows={"fit":[],"held":[]}
                    for j in range(1,i+1):
                        obj=c.read_gz(folder/f"block-{j:03d}.json.gz")
                        rows[obj["partition"]].extend(obj["rows"])
                    model=fit(rows["fit"])
                    score=held_score(rows["held"],model,KEYS[s])
                    passed=score["informative"]>=20 and score["source_equal_win_plus_half_tie_gain"]>0
                    store.freeze(folder/f"fit-{i:03d}.json",dict(model=model,held=score,eligible=bool(passed),
                                 fit_roots=len(rows["fit"]),train_seed=s))
            if i in MILESTONES and i<MILESTONES[-1]:
                # Inspect the first fit that clears both training-only gates in
                # normal games before spending more paired simulator work.
                if all(mix.read(OUT/str(s)/f"fit-{i:03d}.json")["eligible"] for s in KEYS):
                    if not (OUT/f"advance-after-{i:03d}.json").exists():
                        return
        store.freeze(OUT/"completed.json",dict(seeds=KEYS,blocks=MILESTONES[-1]))


if __name__=="__main__":
    main()
