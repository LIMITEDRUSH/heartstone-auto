"""Re-execute all controls on the corrected build; keep method selection and fresh screens separate."""
import argparse
from pathlib import Path

import continue_reflector_rules37 as study
import replicate_locked_recruit37 as comparisons

base,c,r,mix,store,torch = study.base,study.c,study.r,study.mix,study.store,study.torch
COMMON=("parent","economic","initial","start384")
ROLES={
    "ordinary":(*COMMON,"ordinary"),
    "crown":(*COMMON,"ordinary","crown"),
    "history":("parent","economic","start384","ordinary","marginal","conditional"),
}


def checkpoint(role,s,i,parents,donor):
    if role=="parent":return dict(path=str(parents[s][0]),sha256=parents[s][1])
    if role=="economic":return dict(donor=donor,head=r.train.sha(r.opening.OUT/str(s)/"gen-024.json"),
                                     anchor=r.train.sha(base.d.controls.study.donor.ANCHOR))
    if role=="start384":return study.control.state_at(s,384)
    if role=="initial":return mix.read(base.OUT/"student-lock.json")
    return mix.read(study.receipt(role,s,i))["checkpoint"]


def evaluate(mode,family,i):
    catalog_design=mix.read(study.OUT/"design.json")
    design=catalog_design[family]
    pool=study.OUT/"benchmarks"
    store.freeze(pool/"protocol.json",dict(runner=r.train.sha(Path(__file__)),plan=r.train.sha(study.OUT/"design.json"),
        summaries=r.train.sha(Path(comparisons.__file__)),pairing=r.train.sha(Path(r.compare.__file__)),
        dev_keys=mix.DEV_BLOCKS,roles=ROLES,engine=study.repair.NEW))
    if mode=="register":return
    common=mode=="baseline"
    fresh=mode=="fresh"
    if not common and i not in design["milestones"]:raise ValueError("Not a registered selection checkpoint")
    root=study.OUT/"runs"/family
    stage=root/f"dev-{i:04}"
    if not common:
        lock=mix.read(root/f"lock-{i:04}.json")
        if lock!={f"{s}-{role}":mix.read(study.receipt(role,s,i))["checkpoint"]
                  for s in base.KEYS for role in study.STUDIES[family]}:
            raise ValueError("No eligible frozen pair")
        if fresh and not mix.read(stage/"results.json")["qualifies"]:
            raise ValueError("Development gate failed")
    folder=pool/"baseline" if common else root/"fresh" if fresh else stage
    keys=(tuple(design["fresh_first_key"]+64*j for j in range(design["fresh_blocks"])) if fresh else mix.DEV_BLOCKS)
    roles=COMMON if common else ROLES[family]
    field,catalog,parents,raw=study.inputs()
    donor=mix.read(r.base.donor.HEAD)
    weights={f"{s}-{role}":checkpoint(role,s,i,parents,donor) for s in base.KEYS for role in roles}
    store.freeze(folder/"inputs.json",dict(mode=mode,seed_keys=keys,weights=weights,bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        binary=r.train.sha(Path(study.engine.build_info()["file"])),native=study.repair.NEW,filter=base.p.FILTER,
        dev_hash=r.train.sha(stage/"results.json") if fresh else None))
    if (folder/"results.json").exists():return
    experts=base.d.controls.experts(catalog,raw)
    runs={}
    cache=(pool/f"fresh-{family}-{i}" if fresh else pool/"development")
    torch.cuda.set_per_process_memory_fraction(.28)
    for s in base.KEYS:
        for role in roles:
            label=f"{s}-{role}"
            dest=cache/(label if role in COMMON else f"{label}-{i:04}")
            blocks=runs[label]=[]
            model=None
            for key in keys:
                if base.paused():return
                path=dest/f"{key}.json.gz"
                if not path.exists():
                    if model is None:
                        if role in ("parent","economic"):
                            ckpt=weights[label] if role=="parent" else donor
                            r.train.old.expect_sha(Path(ckpt["path"]),ckpt["sha256"])
                            model=c.load_policy(ckpt["path"],"cuda")
                        elif role in COMMON:
                            model=base.restore(catalog,s,0 if role=="initial" else 384)[0]
                        else:model=study.restore(catalog,role,s,i)[0]
                    if role in ("parent","economic"):
                        rows=mix.games.rollout(study.engine,field[0],model,key,32,
                                experts[s] if role=="economic" else None,trace=True,source_order=field[1])[2]
                    else:
                        play=study.operations.history.play if role in study.operations.ROLES else base.play
                        rows=play(study.engine,field,model,key,32,False,s)[0]
                    c.gzip_write(path,rows)
                blocks.append(c.read_gz(path))
            print(mode,label,len(keys)*32,flush=True)
    base.source_parity(runs)
    roots=None
    for blocks in runs.values():
        rows=sum(blocks,[])
        current=[g["native_seed"] for g in rows]
        if (len(current)!=len(keys)*32 or len(set(current))!=len(current) or (roots is not None and roots!=current)
                or any(g["placement"] not in range(1,9) or not g["sources"] for g in rows)):
            raise ValueError("Incomplete or mispaired ordinary evaluations")
        roots=current
    if common:
        result=dict(absolute={name:mix.dev.score(sum(blocks,[])) for name,blocks in runs.items()})
    else:
        candidate=ROLES[family][-1]
        comparator="ordinary" if family=="crown" else "marginal" if family=="history" else "start384"
        result=comparisons.summary(runs,dict(keys=keys,block=32,roles=roles,family=family,candidate=candidate,matched=comparator))
        if family=="ordinary":
            result["joint_regression"]=all(
                result["paired"][f"{s}-ordinary"][f"{s}-parent"]["estimate"][0]<=0 and
                result["paired"][f"{s}-ordinary"][f"{s}-start384"]["estimate"][0]<=-.5 for s in base.KEYS)
    store.freeze(folder/"results.json",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","baseline","dev","fresh"))
    cli.add_argument("family",nargs="?",default="ordinary",choices=ROLES)
    cli.add_argument("update",type=int,nargs="?",default=768)
    args=cli.parse_args()
    torch.set_num_threads(1)
    lock_dir=study.OUT/"benchmarks"
    lock_dir.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(lock_dir),base.p.replay.recover.deferred_opponent_discover():
        evaluate(args.mode,args.family,args.update)
