"""Measure actual use of a recurrent free scaling ability on archived native normal starts."""
from pathlib import Path
import check_recorded_close37 as sample

study,mix,c,np,L=sample.study,sample.mix,sample.c,sample.np,sample.capture.L
OUT=mix.research.OUT/"free-activation-v1"
CARD="BG37_Giant_306"


def recover(engine,field,b,seed,model,allowed):
    cases,key=b["cases"],b["key"]
    n=len(cases)
    arm=np.random.default_rng(np.random.SeedSequence([seed,key,113])).integers(0,4,n)
    tapes=[r["games"][a] for r,a in zip(cases,arm,strict=True)]
    env=mix.dev.exam.fnd.env_at(engine,n,key)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    filt=c.action_filter(model,env.n_slots)
    live=np.ones(n,bool);cursor=np.zeros(n,int)
    seen=[{} for _ in range(n)]
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        if len(own):
            masks=filt.apply(obs["features"][own],obs["action_mask"][own],own)
            for q,slot in enumerate(own):
                lane=int(slot)//8;t=round(float(obs["features"][slot,0])*20)
                a=tapes[lane]["actions"][cursor[lane]]
                if not masks[q,a]:
                    raise ValueError("Archive action fails actual training mask")
                acts[slot]=a;cursor[lane]+=1
                ids=obs["cards"][slot,slice(*L.C["board"])]
                choices=np.flatnonzero(np.isin(ids,allowed))+L.A_ACTIVATE
                if not len(choices):
                    continue
                r=seen[lane].setdefault(t,dict(turn=t,present_steps=0,raw_legal_steps=0,allowed_steps=0,
                    chosen=0,end_when_allowed=0,first_available=None))
                r["present_steps"]+=1
                r["raw_legal_steps"]+=int(obs["action_mask"][slot,choices].any())
                can=masks[q,choices].any()
                r["allowed_steps"]+=int(can);r["chosen"]+=int(a in choices)
                r["end_when_allowed"]+=int(can and a==L.A_END)
                if can and r["first_available"] is None:
                    r["first_available"]=dict(decision=int(cursor[lane]-1),actual=a,alternatives=choices[masks[q,choices]].tolist())
            filt.record(own,acts[own])
        ended,info=c.step(env,live,acts,obs)
        for lane in ended:
            r=tapes[lane]
            if len(r["actions"])!=cursor[lane] or r["sources"]!=seats.exposures[lane] or r["placement"]!=int(info["placement"][8*lane]):
                raise ValueError("Action count, final rank or assigned training sources differ")
        if not live.any():
            return [dict(native=t["native_seed"],rank=t["placement"],turns=list(ss.values())) for t,ss in zip(tapes,seen,strict=True)]
    raise ValueError("Unfinished native reproduction")


def main():
    engine,bank,catalog,_,ref=study.train.field.inputs()
    field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0]
    allowed=[k for k,v in catalog.cards.items() if v["id"]==CARD or v.get("normal_id")==CARD]
    h=mix.read(study.donor.HEAD)
    study.train.old.expect_sha(Path(h["path"]),h["sha256"])
    model=c.load_policy(h["path"],"cpu")
    files={(s,i):study.OUT/str(s)/f"block-{i:03d}.json.gz" for s in study.KEYS for i in range(1,5)}
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        study.store.freeze(OUT/"exposure-protocol.json",dict(driver=study.train.sha(Path(__file__)),
            card=CARD,ids=allowed,printed_effect=catalog.by_id[CARD]["text"],bank=ref["replay_banks"]["warmstart"],
            engine=engine.build_info()["source_hash"],inputs={f"{s}/{i}":study.train.sha(p) for (s,i),p in files.items()},
            source="256 already recorded training starts; one predetermined original stage route per lobby, all decisions, draws and final rank checked. Earlier board roster count showed the named unit at end of recruit in 62 of 256; it did not reveal use, legality, or advantage.",
            rationale="The card casts two recurrent end-of-turn buffs when activated at printed zero cost, unlike a one-time board replacement. Distinguish presence, legal activation, accepted actual usage and immediate END with activation still available after the real training filter. Consider testing an activation choice only if at least 24 distinct lobbies end a recruit with the action still available; no inference from raw power alone."))
        allrows=[]
        for (s,i),p in files.items():
            if (mix.research.RUN/"pause.requested").exists():
                return
            path=OUT/f"training-{s}-{i}.json.gz"
            if not path.exists():
                b=c.read_gz(p)
                if b["partition"]!="fit":
                    raise ValueError("Only training-fit openings")
                c.gzip_write(path,recover(engine,field[b["field"]],b,s,model,allowed))
            allrows.extend(c.read_gz(path))
        if len({r["native"] for r in allrows})!=256:
            raise ValueError("Expected 256 independent original normal starts")
        totals={k:sum(v[k] for r in allrows for v in r["turns"])
                for k in ("present_steps","raw_legal_steps","allowed_steps","chosen","end_when_allowed")}
        halls={k:sum(any(v[k] for v in r["turns"]) for r in allrows) for k in totals}
        study.store.freeze(OUT/"exposure.json",dict(lobbies=len(allrows),decisions=totals,distinct_lobbies=halls,
            qualifies=halls["end_when_allowed"]>=24))
        print(totals,halls,flush=True)


if __name__=="__main__":
    main()
