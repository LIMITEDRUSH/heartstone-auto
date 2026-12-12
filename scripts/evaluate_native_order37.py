"""Evaluate native-action policies with separately identified initialized, trained and filtered controls."""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import train_native_order37 as train
from evaluate_corrected_parents37 import serialized_parents

study,base,c,r,mix,store,torch,np=train.study,train.base,train.c,train.r,train.mix,train.store,train.torch,train.np
OUT=train.OUT
PHASES=("initial","parents","mid","endpoint","fresh")
SUPPORT=("compact384","initial","parent","canonical_parent")
END_ROLES=("direct","whole","direct_zero","whole_zero")


@contextmanager
def count_native_caps():
    closes=[[] for _ in range(32)]
    observe=c.observation
    def observe_own(env,seats,live):
        obs,own,moves=observe(env,seats,live)
        if len(own):
            masks=obs["action_mask"][own]
            for slot in own[masks[:,0] & (masks.sum(1)==1)]:
                lane=int(slot)//8
                g=c.orjson.loads(env.save(lane))["game"]
                p=g["players"][0]
                if p["actions_this_turn"]>=50 and not p["uncapped"] and not p["pending"]:
                    closes[lane].append(dict(turn=g["turn"],gold=p["gold"],counter=p["actions_this_turn"]))
        return obs,own,moves
    with patch.object(c,"observation",observe_own):
        yield closes


def register():
    store.freeze(OUT/"evaluation-protocol.json",dict(driver=r.train.sha(Path(__file__)),protocol=r.train.sha(OUT/"protocol.json"),
        native=study.repair.NEW,dev=mix.DEV_BLOCKS,phases=PHASES,endpoint=END_ROLES,controls=SUPPORT,
        parent_loader=r.train.sha(Path(__file__).with_name("evaluate_corrected_parents37.py")),
        additional_protection="Require whole to beat both original parents even when the parents retain their "
        "historical six-move/cancel/refreeze filters, as well as both on the fully native action set. The frozen "
        "ordinary 50 actions per turn remains an engine constraint for all players in these evaluations. "
        "A positive whole-vs-zero-slot contrast describes contribution of learned order only conditional on all other "
        "frozen trained weights. Report unconstrained direct vs its own zero-slot ablation too. Full terminal tapes "
        "and native-counter funded closes for all new runs; filtered canonical controls may reuse corrected-build "
        "source-checked baseline tapes. Original-independent confirmation and formal thresholds remain separate."))


def summarize(blocks):
    rows=sum(blocks,[])
    score=mix.dev.score(rows)
    events=[g.get("cap_closes") for g in rows]
    if all(x is not None for x in events):
        score.update(cap_closes=sum(map(len,events)),funded_cap_games=sum(any(x["gold"]>=3 for x in e) for e in events))
    elif any(x is not None for x in events):raise ValueError("Partial cap instrumentation within a role")
    score["moves"]=sum(sum(a>196 for a in g["actions"]) for g in rows)
    score["actions"]=sum(len(g["actions"]) for g in rows)
    return score


def model_for(cat,parents,s,role,i):
    if role.endswith("parent"):
        path,sha=parents[s]
        r.train.old.expect_sha(path,sha)
        return c.load_policy(path,"cuda")
    if role=="compact384":return base.restore(cat,s,384)[0]
    if role=="initial":return train.restore(cat,s,"whole",0)[0]
    model=train.restore(cat,s,role.removesuffix("_zero"),i)[0]
    model.use_order=not role.endswith("_zero")
    return model


def score(phase):
    fresh=phase=="fresh"
    n=train.END if phase in ("endpoint","fresh") else 64 if phase=="mid" else 0
    keys=mix.read(OUT/"protocol.json")["fresh_keys"] if fresh else mix.DEV_BLOCKS
    folder=OUT/"evaluation"/phase
    roles={"initial":SUPPORT[:2],"parents":SUPPORT[2:],"mid":train.ROLES,
           "endpoint":(*SUPPORT,*END_ROLES),"fresh":(*SUPPORT,*END_ROLES)}[phase]
    if n and not all(train.receipt(s,role,n).exists() for s in train.KEYS for role in train.ROLES):
        raise ValueError("Endpoint weight pair incomplete")
    if n==train.END:
        lock=mix.read(OUT/"locked.json")
        if lock!={f"{s}-{role}":mix.read(train.receipt(s,role,n))["checkpoint"] for s in train.KEYS for role in train.ROLES}:
            raise ValueError("Selected endpoints changed")
    if fresh and not mix.read(OUT/"evaluation/endpoint/results.json")["qualifies"]:
        raise ValueError("No joint native-action development pass")
    field,cat,parents,_=study.inputs()
    store.freeze(folder/"lock.json",dict(phase=phase,keys=keys,protocol=r.train.sha(OUT/"evaluation-protocol.json"),
        parents={s:h for s,(_,h) in parents.items()},start={s:study.control.state_at(s,384) for s in train.KEYS},
        current={f"{s}-{role}":mix.read(train.receipt(s,role,n))["checkpoint"] for s in train.KEYS for role in train.ROLES} if n else {},
        development=r.train.sha(OUT/"evaluation/endpoint/results.json") if fresh else None))
    if (folder/"results.json").exists():return
    runs={}
    standard_filter=c.action_filter
    native_spec=SimpleNamespace(cfg=SimpleNamespace(**train.NATIVE_FILTER))
    if any(a.endswith("parent") for a in roles):torch.cuda.set_per_process_memory_fraction(.28)
    cache=OUT/"evaluation"/("fresh-tapes" if fresh else "development-tapes")
    for s in train.KEYS:
        for role in roles:
            model=None; blocks=runs[f"{s}-{role}"]=[]
            name=f"{s}-{role}"+(f"-{n:03}" if role in END_ROLES else "")
            for key in keys:
                if base.paused():return
                path=cache/name/f"{key}.json.gz"
                common=study.OUT/"benchmarks/development"/f"{s}-parent"/f"{key}.json.gz"
                if role=="canonical_parent" and not fresh and common.exists():
                    blocks.append(c.read_gz(common));continue
                if not path.exists():
                    if model is None:model=model_for(cat,parents,s,role,n)
                    change=(nullcontext() if role=="canonical_parent" else
                            patch.object(c,"action_filter",lambda source,size:standard_filter(native_spec,size)))
                    with change,count_native_caps() as caps:
                        if role.endswith("parent"):
                            rows=mix.games.rollout(study.engine,field[0],model,key,32,trace=True,source_order=field[1])[2]
                        else:rows=base.play(study.engine,field,model,key,32,False,s)[0]
                    for g,v in zip(rows,caps,strict=True):g["cap_closes"]=v
                    c.gzip_write(path,rows)
                blocks.append(c.read_gz(path))
            print(phase,s,role,len(keys)*32,flush=True)
    base.source_parity(runs)
    roots=None
    for blocks in runs.values():
        ids=[g["native_seed"] for g in sum(blocks,[])]
        if len(ids)!=32*len(keys) or len(set(ids))!=len(ids) or (roots is not None and roots!=ids):
            raise ValueError("Independent native start count or pairing changed")
        roots=ids
    absolute={k:summarize(v) for k,v in runs.items()}
    result=dict(absolute=absolute)
    if phase in ("endpoint","fresh"):
        own=[];ok=True;paired={}
        for s in train.KEYS:
            name=f"{s}-whole";correct=absolute[name]
            refs=[f"{t}-{role}" for t in train.KEYS for role in ("parent","canonical_parent")]
            refs.extend(f"{s}-{role}" for role in ("initial","direct"))
            for ref in [*refs,f"{s}-whole_zero",f"{s}-compact384"]:
                delta=r.compare.compare(runs[name],runs[ref],False)
                paired[f"{name}/{ref}"]=r.compare.interval(delta)
                if ref in refs:ok &= delta[:,0].mean()>0
                if ref==f"{s}-parent":own.append(delta)
            direct=f"{s}-direct"
            paired[f"{direct}/{direct}_zero"]=r.compare.interval(r.compare.compare(runs[direct],runs[direct+"_zero"],False))
            ok &= (correct["first"]>=1 and correct["paid_games"]>=32 and correct["paid_then_buy_and_play_or_magnetize"]>=16
                   and correct["funded_cap_games"]/correct["games"]<=.10)
        equal=r.compare.interval(np.mean(own,axis=0))
        result.update(paired=paired,equal_seed_own_parent=equal,qualifies=bool(ok and equal["estimate"][0]>=.20))
    store.freeze(folder/"results.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("phase",choices=("register",*PHASES))
    phase=parser.parse_args().phase
    register()
    if phase!="register":
        folder=OUT/"evaluation"/phase
        folder.mkdir(parents=True,exist_ok=True)
        torch.set_num_threads(1)
        with mix.research.run_lock(folder),base.p.replay.recover.deferred_opponent_discover(),serialized_parents():
            score(phase)
