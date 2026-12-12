"""Prospectively execute the frozen postpayment operating policies on new ordinary native openings."""
import argparse
from collections import Counter
from pathlib import Path

import train_postpaid_targets37 as experiment
import fit_postpaid_targets37 as fit

OUT = experiment.OUT/"normal"
KEYS = tuple(1289735037+64*i for i in range(16))


def register():
    experiment.store.freeze(OUT/"protocol.json",dict(code=fit.digest(Path(__file__)),
        design=fit.digest(experiment.OUT/"protocol.json"),keys=KEYS,
        deployed="Live greedy actor on all native legal actions. Select the frozen operating option at the actor's "
        "own first elective cash upgrade. No stored comparison actions or prefix corrections at deployment. "
        "Every origin is kept. Report if action traces first diverge outside the nominated operating intervention; "
        "such discrepancies prevent interpreting a pass. Reuse the held gates and opening-level paired intervals."))


def run():
    held_path=experiment.OUT/"results.json"
    held=fit.read(held_path)
    if not held["qualifies"]:
        experiment.store.freeze(OUT/"skipped.json",dict(held=fit.digest(held_path),reason="Held operating gate missed"))
        return
    model_path=experiment.OUT/"models.json"
    if held["weights"]!=fit.digest(model_path):
        raise ValueError("Postpayment weights changed")
    experiment.store.freeze(OUT/"lock.json",dict(held=fit.digest(held_path),weights=held["weights"],
        protocol=fit.digest(OUT/"protocol.json"),collector=fit.digest(Path(experiment.__file__))))
    models=fit.read(model_path)["seeds"]
    field,cat,_,_=experiment.order.study.inputs()
    donors={d:experiment.order.study.restore(cat,"ordinary",int(d),1536)[0].eval() for d in fit.DONORS}
    archive,account,issues,choices={},{},{},{}
    for s in fit.SEEDS:
        actors=experiment.mid.actors(cat,s)
        weights=models[str(s)]
        for role in (*fit.FIXED,"learned"):
            blocks=archive[s,role]=[]
            work=Counter()
            for key in KEYS:
                if experiment.base.paused(): return
                index=OUT/str(s)/role/f"{key}.json"
                if not index.exists():
                    choose=(lambda x:fit.choose(x,weights)) if role=="learned" else (lambda x:role)
                    rows,cost,_=experiment.play(field,cat,actors,donors,s,key,choose)
                    file=experiment.RUN/"normal"/str(s)/role/f"{key}.json.gz"
                    sha=experiment.c.gzip_write(file,dict(rows=rows,cost=cost))
                    experiment.store.freeze(index,dict(path=str(file),sha256=sha,cost=cost))
                ref=fit.read(index)
                path=Path(ref["path"])
                experiment.fit.offline.checked(path,ref["sha256"])
                record=experiment.c.read_gz(path)
                blocks.append(record["rows"])
                work.update({k:v for k,v in record["cost"].items() if k!="donor_inference_rows"})
                work.update({"donor_rows_"+k:v for k,v in record["cost"]["donor_inference_rows"].items()})
            account[f"{s}/{role}"]=dict(work)
    experiment.base.source_parity(archive)
    panels={}
    for s in fit.SEEDS:
        raw={k:sum(archive[s,k],[]) for k in (*fit.FIXED,"learned")}
        ids=[r["native_seed"] for r in raw["natural"]]
        if len(ids)!=512 or any(ids!=[r["native_seed"] for r in rows] for rows in raw.values()):
            raise ValueError("Missing or unmatched online terminal")
        issues[str(s)]={k:sum(not experiment.check(a,b) for a,b in zip(raw["natural"],rows,strict=True))
                        for k,rows in raw.items()}
        arms={k:list(map(fit.compress,rows)) for k,rows in raw.items()}
        arms["constant"]=arms[models[str(s)]["constant"]]
        panels[s]=ids,arms
        choices[str(s)]=[dict(root=i,**r) for i,r in zip(ids,arms["learned"],strict=True)]
    result=fit.assess(panels)
    result["qualifies"] &= all(not any(v.values()) for v in issues.values())
    experiment.store.freeze(OUT/"results.json",dict(**result,choices=choices,cost=account,prefix_discrepancies=issues,
        weights=held["weights"],sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    experiment.torch.set_num_threads(1)
    register()
    if mode=="run":
        with experiment.mix.research.run_lock(OUT),experiment.base.p.replay.recover.deferred_opponent_discover(),experiment.order.native_support():
            run()
