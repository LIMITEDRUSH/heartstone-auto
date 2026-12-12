"""Restore the missing opening and late decisions for independent full-game actor training."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import qualify_private_critic37 as replay

d,r,mix,c,np,store,L = replay.d,replay.r,replay.mix,replay.c,replay.np,replay.store,replay.L
OUT = mix.research.OUT/"compact-full-recruit-v1"
RUN = mix.research.RUN.parent/OUT.name
FIT = tuple(i for i in range(48) if i%4!=3)
HELD = tuple(range(3,48,4))
FILTER = dict(move_cap=6,cancel_cap=2,no_refreeze=True)


def filter_spec():
    return SimpleNamespace(cfg=SimpleNamespace(**FILTER))


def outside(engine,field,meta,rows,side):
    n=len(rows); key=meta["key"]
    env=mix.dev.exam.fnd.env_at(engine,n,key)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    if [c.orjson.loads(env.save(i))["game"]["seed"] for i in range(n)] != [g["native_seed"] for g in rows]:
        raise ValueError("Native openings differ")
    filt=c.action_filter(filter_spec(),env.n_slots)
    live=np.ones(n,bool);cursor=np.zeros(n,int)
    arrays={k:[] for k in ("f","ids","mask","act","tag")}
    for _ in range(4000):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            lanes=own//8
            f,ids=obs["features"][own],obs["cards"][own]
            mask=filt.apply(f,obs["action_mask"][own],own)
            a=np.array([rows[i]["actions"][cursor[i]] for i in lanes])
            if not mask[np.arange(len(a)),a].all():raise ValueError("Archived action failed current filter")
            turn=np.rint(20*f[:,0]).astype(int)
            take=np.flatnonzero(((turn<4)|(turn>14))&(mask.sum(1)>1))
            if len(take):
                ff,ii=d.public(f[take],ids[take])
                tag=np.c_[np.full(len(take),side),lanes[take],turn[take],cursor[lanes[take]]]
                for key2,v in zip(arrays,(ff,ii,np.packbits(mask[take],axis=1),a[take],tag),strict=True):
                    arrays[key2].append(v)
            moves[own]=a;filt.record(own,a);cursor[lanes]+=1
        stopped,info=c.step(env,live,moves,obs)
        for lane in stopped:
            g=rows[lane]
            if (len(g["actions"])!=cursor[lane] or g["placement"]!=int(info["placement"][lane*8])
                or g["sources"]!=seats.exposures[lane]):raise ValueError("Terminal, source or chronology changed")
        if not live.any():break
    if live.any():raise ValueError("Incomplete reproduction")
    return {k:np.concatenate(v) for k,v in arrays.items()}


def main(mode):
    OUT.mkdir(exist_ok=True)
    with mix.research.run_lock(OUT):
        record=OUT/"data-protocol.json"
        store.freeze(record,dict(driver=r.train.sha(Path(__file__)),source=r.train.sha(d.OUT/"data-protocol.json"),
            raw_validation=r.train.sha(Path(replay.recover.__file__)),filter=FILTER,fit=FIT,held=HELD,
            purpose="Prior residual and command-specific policies call a frozen economic or transformer policy on every decision and keep most of its score surface. Train a compact standalone actor that can change all legal scores, with its own card/entity and action heads, so online native policy improvement can run on spare CPU without executing either large parent. Distill natural teacher behavior for initialization only; the ultimate objective remains normal full-field rank and voluntary investment.",
            source_scope="Both actual stochastic Gen24 economic siblings from 48 original 32-root blocks per seed. No human labels. T4..14 multi-legal rows already carry the full filtered teacher distribution. Outside that interval reproduce native accepted actions with the original source stream to obtain observation, effective legal menu and sampled label; no inferred soft teacher there. Validate full action counts and source tapes even for rows not used. Resampling and neural weights on E. No validation or sealed sources."))
        if mode=="register":return
        engine,bank,_,_,ref=r.train.field.inputs(); raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields=mix.fields(bank,raw)[0]
        torch=r.torch;torch.set_num_threads(1)
        head=mix.read(r.base.donor.HEAD)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        cfg=torch.load(head["path"],weights_only=True,map_location="cpu")["model_config"]
        if {k:cfg[k] for k in FILTER}!=FILTER:raise ValueError("Wrong filter configuration")
        store.freeze(OUT/"inputs.json",dict(engine=engine.build_info()["source_hash"],head=head,
                    bank=ref["replay_banks"]["warmstart"],filter=FILTER))
        with replay.recover.deferred_opponent_discover():
            for i in range(48):
                for s in d.SEEDS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    dest=OUT/str(s)/f"extra-{i:03d}.json"
                    if dest.exists():continue
                    src=d.OUT/str(s)/f"block-{i:03d}.json";meta=mix.read(src)
                    tape=src.with_suffix(".json.gz");r.train.old.expect_sha(tape,meta["tapes_sha256"])
                    rows=c.read_gz(tape)["games"];field=fields[0 if i%2==0 else 1+(i//2)%6]
                    parts=[outside(engine,field,meta,g,side) for side,g in enumerate(rows)]
                    pack={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
                    path=RUN/str(s)/f"extra-{i:03d}.npz"
                    store.durable(path,lambda fd:np.savez_compressed(fd,**pack))
                    store.freeze(dest,dict(path=str(path),sha256=r.train.sha(path),original=r.train.sha(src),
                               source_tapes=meta["tapes_sha256"],native_roots=32,complete_tapes=64,
                               early=int((pack["tag"][:,2]<4).sum()),late=int((pack["tag"][:,2]>14).sum())))
                    print(s,i,len(pack["act"]),flush=True)
        store.freeze(OUT/"prepared.json",{s:[r.train.sha(OUT/str(s)/f"extra-{i:03d}.json") for i in range(48)] for s in d.SEEDS})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","prepare"))
    main(cli.parse_args().mode)
