"""Reproduce the exact unfinished compact training batch; retain the last pending native transition."""
import argparse
import faulthandler
import json
import os
import struct
import time
from pathlib import Path
from unittest.mock import patch

import continue_compact_native37 as study


base,c,mix,r=study.base,study.c,study.mix,study.r
SEED, UPDATE=19001,579
ROOT=study.RUN/"recovery-19001-0579"


def mark(name,value):
    path=ROOT/f"{name}.json"
    temp=path.with_suffix(".partial")
    temp.write_bytes(c.orjson.dumps(value))
    temp.replace(path)


def reproduce(engine,field,cat):
    original_step=c.step
    original_obs=c.observation
    i=0
    def observe(env,seats,live):
        nonlocal i
        i+=1
        mark("progress",dict(pid=os.getpid(),batch=i,phase="observe",time=time.time()))
        return original_obs(env,seats,live)
    def step(env,live,moves,obs):
        temp=ROOT/"lanes.partial"
        with temp.open("wb") as stream:
            for h in range(len(live)):
                raw=env.save(h).encode()
                stream.write(struct.pack("<I",len(raw)))
                stream.write(raw)
        temp.replace(ROOT/"lanes.bin")
        mark("pending",dict(batch=i,actions=moves.tolist(),live=live.tolist(),
             turn=[round(20*float(obs["features"][h*8,0])) for h in range(len(live))]))
        mark("progress",dict(pid=os.getpid(),batch=i,phase="native-step",time=time.time()))
        return original_step(env,live,moves,obs)
    key=base.KEYS[SEED]+128*UPDATE
    actor,_=study.restore(cat,SEED,UPDATE-1)
    mark("inputs",dict(receipt=r.train.sha(study.receipt(SEED,UPDATE-1)),key=key,seed=SEED,
                       update=UPDATE,native=engine.build_info()["source_hash"],pid=os.getpid()))
    with patch.object(c,"step",step),patch.object(c,"observation",observe):
        rows,cost,_=base.play(engine,field,actor,key,32,True,SEED)
    mark("reproduced-terminal",dict(cost=cost,rank=[v["placement"] for v in rows]))


def load_lanes():
    states=[]
    with (ROOT/"lanes.bin").open("rb") as stream:
        for _ in range(32):
            size,=struct.unpack("<I",stream.read(4))
            raw=stream.read(size)
            if len(raw)!=size:
                raise ValueError("Truncated pending snapshot")
            states.append(raw.decode())
        if stream.read(1):
            raise ValueError("Trailing lane data")
    return states


def isolate(engine,skip):
    pending=json.loads((ROOT/"pending.json").read_bytes())
    states=load_lanes()
    path=ROOT/"single-lanes.jsonl"
    with path.open("a",encoding="utf8",buffering=1) as log:
        for h,state in enumerate(states):
            if h in skip:
                continue
            env=engine.BatchEnv(1,seed=0,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=1)
            env.load(0,state)
            moves=pending["actions"][h*8:h*8+8]
            log.write(json.dumps(dict(lane=h,phase="start",pid=os.getpid(),batch=pending["batch"],t=time.time()))+"\n")
            _,_,info=env.step(base.np.array(moves,dtype=base.np.int64))
            log.write(json.dumps(dict(lane=h,phase="end",rejected=info["rejected"].tolist(),t=time.time()))+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("reproduce","isolate"))
    cli.add_argument("--skip",nargs="*",type=int,default=[])
    args=cli.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    faulthandler.enable()
    faulthandler.dump_traceback_later(45,repeat=True)
    base.torch.set_num_threads(1)
    with base.p.replay.recover.deferred_opponent_discover():
        eng,bank,cat,_,_=r.train.field.inputs()
        if args.mode=="reproduce":
            field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
            reproduce(eng,field,cat)
        else:
            isolate(eng,args.skip)
