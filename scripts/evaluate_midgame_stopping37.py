"""Run the fixed stopping policies live on fresh normal starts only after the held screen passes."""
import argparse
from pathlib import Path

import collect_midgame_stopping37 as mid
import fit_midgame_stopping37 as fit

OUT = mid.OUT/"normal"
ROLES = ("natural","timing","fixed","context")
KEYS = tuple(1239735037 + 64*i for i in range(16))


def register():
    mid.store.freeze(OUT/"protocol.json",dict(code=mid.r.train.sha(Path(__file__)),design=mid.r.train.sha(mid.OUT/"protocol.json"),
        keys=KEYS, roles=ROLES, live="Independent normal 185-library openings. Both learned policies, the fitting-best "
        "constant and the ordinary menu act on their own currently visible menus in actual variable-width greedy batches. "
        "No prerecorded actions at deployment. Record first disagreement vs natural and intended intervention. In rare "
        "batch-dependent near ties the genuine live action remains, and such unexplained pre-pivot changes disqualify "
        "a timing-specific confirmation. Retain all terminals. All 512 shared roots, both seeds, identical held gates "
        "(minimum 32 real interventions, mean +.08 vs each comparator and three 98.333% lower bounds >0, each "
        "seed positive on all, no raw first-count decline, 2pp top-four/eighth protection vs natural). This is "
        "training-library replication only. Prior parents, 40 sources and sealed checks separate."))


def rule(role, weights):
    if role == "natural":
        return None
    if role == "fixed":
        return lambda turn, x: weights["fixed"] == turn
    theta = weights[role]["mean"]
    return lambda turn, x: mid.np.dot(x[:len(theta[str(turn)])],theta[str(turn)])>.10


def prefix_attribution(a,b):
    pivot=b["changed"]
    if not pivot:
        return a["actions"]==b["actions"] and a["placement"]==b["placement"]
    t,at=pivot["turn"],pivot["at"]
    expected=a["pivots"].get(str(t))
    return bool(expected and expected["at"]==at and a["actions"][:at]==b["actions"][:at] and
                a["actions"][at]==pivot["prior"] and b["actions"][at]==mid.L.A_UPGRADE and
                any(p["decision"]==at and p["price"]>0 for p in b["upgrades"]))


def run():
    if (OUT/"results.json").exists():
        return
    held=mid.mix.read(mid.OUT/"results.json")
    if not held["qualifies"]:
        mid.store.freeze(OUT/"skipped.json",dict(held=mid.r.train.sha(mid.OUT/"results.json"),why="Fixed held gate missed"))
        return
    if held["weights"]!=mid.r.train.sha(mid.OUT/"models.json"):
        raise ValueError("Unrecognized fitted timing weights")
    weights=mid.mix.read(mid.OUT/"models.json")["seeds"]
    mid.store.freeze(OUT/"lock.json",dict(weights=held["weights"],held=mid.r.train.sha(mid.OUT/"results.json"),
                     protocol=mid.r.train.sha(OUT/"protocol.json")))
    field,cat,_,_=mid.order.study.inputs()
    runs={}
    for s in mid.SEEDS:
        actors=mid.actors(cat,s)
        for role in ROLES:
            stages=runs[s,role]=[]
            for key in KEYS:
                if mid.base.paused(): return
                idx=OUT/str(s)/role/f"{key}.json"
                if not idx.exists():
                    rows,cost,_=mid.play(field,cat,actors,s,key,rule(role,weights[str(s)]))
                    path=mid.RUN/"normal"/str(s)/role/f"{key}.json.gz"
                    sha=mid.c.gzip_write(path,dict(rows=rows,cost=cost))
                    mid.store.freeze(idx,dict(path=str(path),sha256=sha,cost=cost))
                ref=mid.mix.read(idx)
                p=Path(ref["path"])
                mid.fit.offline.checked(p,ref["sha256"])
                stages.append(mid.c.read_gz(p)["rows"])
    mid.base.source_parity(runs)
    absolute,paired,per_seed,logs={}, {}, {}, {}
    differences={k:[] for k in ROLES[:-1]}
    for s in mid.SEEDS:
        base=sum(runs[s,"natural"],[])
        ids=[g["native_seed"] for g in base]
        if len(set(ids))!=512 or ids!=[g["native_seed"] for g in sum(runs[mid.SEEDS[0],"natural"],[])]:
            raise ValueError("Missing or unpaired normal starts")
        logs[s]={}
        for role in ROLES:
            rows=sum(runs[s,role],[])
            if ids!=[g["native_seed"] for g in rows]: raise ValueError("Role roots mismatch")
            stats=mid.exam.assess.summarize(runs[s,role])
            stats["changed"]=sum(v["changed"] is not None for v in rows)
            stats["prefix_mismatches"]=sum(not prefix_attribution(a,b) for a,b in zip(base,rows,strict=True))
            logs[s][role]=[dict(native=v["native_seed"],rank=v["placement"],pivot=v["changed"]) for v in rows]
            absolute[f"{s}/{role}"]=stats
        new=absolute[f"{s}/context"]
        natural=absolute[f"{s}/natural"]
        ok=(new["changed"]>=32 and new["first"]>=natural["first"] and new["top4"]>=natural["top4"]-.02*512
            and new["eighth"]<=natural["eighth"]+.02*512 and all(not absolute[f"{s}/{k}"]["prefix_mismatches"] for k in ROLES))
        for other in ROLES[:-1]:
            delta=mid.r.compare.compare(runs[s,"context"],runs[s,other],False)[:,0]
            differences[other].append(delta)
            paired[f"{s}/vs-{other}"]=fit.interval(delta)
            ok &= delta.mean()>0
        per_seed[str(s)]=bool(ok)
    equal={k:fit.interval(mid.np.mean(v,axis=0)) for k,v in differences.items()}
    mid.store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,per_seed=per_seed,
                     qualifies=bool(all(per_seed.values()) and all(v["mean"]>=.08 and v["ci"][0]>0 for v in equal.values())),
                     online_roots=logs, sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    mid.torch.set_num_threads(1)
    register()
    if mode=="run":
        with mid.mix.research.run_lock(OUT),mid.base.p.replay.recover.deferred_opponent_discover(),mid.order.native_support():
            run()
