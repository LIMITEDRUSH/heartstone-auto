"""Evaluate the two frozen unrestricted post-investment learners on new normal openings."""
import argparse
from pathlib import Path

import train_postpayment_ppo37 as study

np,mix,store,r=study.np,study.mix,study.store,study.r
OUT=study.OUT/"development"
KEYS=tuple(1419735037+64*i for i in range(32))
ROLES=("original","fixed",*study.ROLES)


def interval(d):
    rng=np.random.default_rng(142871)
    boot=np.concatenate([d[rng.integers(len(d),size=(250,len(d)))].mean(1) for _ in range(80)])
    return dict(mean=float(d.mean()),ci=np.quantile(boot,[.005,.995]).tolist())


def run():
    locks=mix.read(study.OUT/"locked.json")
    if locks!={f"{s}/{name}":mix.read(study.index(s,name,study.END))["checkpoint"] for s in study.KEYS for name in study.ROLES}:
        raise ValueError("Bad final checkpoint lock")
    store.freeze(OUT/"inputs.json",dict(design=r.train.sha(study.OUT/"protocol.json"),weights=locks,keys=KEYS,
        exposure="New simulation and policy streams from 185 training sources; fixed endpoint, no validation/held-out sources."))
    if (OUT/"results.json").exists():return
    field,cat,_,_=study.order.study.inputs()
    absolute,paired,checks={}, {}, {}
    contrasts={f"{p}/{b}":[] for p in study.ROLES for b in ("original","fixed")}
    contrasts["sibling/public"]=[]
    roots=None
    for s in study.KEYS:
        panels={}
        for role in ROLES:
            net,head,_=study.restore(cat,s,role,study.END if role in study.ROLES else 0)
            blocks=panels[role]=[]
            for k in KEYS:
                if study.base.paused():return
                dest=OUT/str(s)/role/f"{k}.json"
                if not dest.exists():
                    if role=="original":
                        rows,cost=study.exam.play(field,cat,net.warm,head,k,s)
                    else:
                        rows,cost,_=study.play(field,cat,net,head,s,k,0,False)
                    path=study.RUN/"development"/str(s)/role/f"{k}.json.gz"
                    sha=study.c.gzip_write(path,rows)
                    store.freeze(dest,dict(path=str(path),sha256=sha,cost=cost))
                ref=mix.read(dest);p=Path(ref["path"]);study.fit.offline.checked(p,ref["sha256"])
                blocks.append(study.c.read_gz(p))
        study.base.source_parity(panels)
        rows={name:sum(blocks,[]) for name,blocks in panels.items()}
        for name,gs in rows.items():
            ids=[g["native_seed"] for g in gs]
            if len(set(ids))!=1024 or len(ids)!=1024 or (roots is not None and ids!=roots):raise ValueError("Unpaired ordinary evaluation roots")
            roots=ids
            if name in study.ROLES and list(map(study.prefix,gs))!=list(map(study.prefix,rows["fixed"])):
                raise ValueError("A learned continuation changed the fixed actor before its first payment")
            stats=study.exam.assess.summarize(panels[name])
            stats["changed_vs_original"]=sum(a["actions"]!=b["actions"] for a,b in zip(gs,rows["original"],strict=True))
            stats["changed_vs_fixed"]=sum(a["actions"]!=b["actions"] for a,b in zip(gs,rows["fixed"],strict=True))
            if name!="original":
                stats["wallet_verified_origins"]=sum(g["first_fee"] is not None for g in gs)
                stats["suffix_elective"]=sum(g["suffix_elective"] for g in gs)
            absolute[f"{s}/{name}"]=stats
        for pair in contrasts:
            name,control=pair.split("/")
            d=np.array([b["placement"]-a["placement"] for a,b in zip(rows[name],rows[control],strict=True)])
            contrasts[pair].append(d)
            paired[f"{s}/{pair}"]=dict(rank=interval(d),all=r.compare.interval(r.compare.compare(panels[name],panels[control],False)))
        for name in study.ROLES:
            a=absolute[f"{s}/{name}"]
            guard=checks[f"{s}/{name}"]=dict(paid=a["wallet_verified_origins"]>=32,higher=a["paid_then_higher_tier_fielded"]>=16)
            for control in ROLES[:2]:
                b=absolute[f"{s}/{control}"]
                guard[control]=bool(a["rank"]<b["rank"] and a["first"]>=max(1,b["first"]) and
                                    a["top4"]>=b["top4"]-.02*1024 and a["eighth"]<=b["eighth"]+.02*1024)
    equal={k:interval(np.mean(v,axis=0)) for k,v in contrasts.items()}
    eligible={name:all(all(checks[f"{s}/{name}"].values()) for s in study.KEYS) and
              all(equal[f"{name}/{b}"]["mean"]>=.10 and equal[f"{name}/{b}"]["ci"][0]>0 for b in ROLES[:2]) for name in study.ROLES}
    delta=equal["sibling/public"]
    incremental=bool(all(v.mean()>0 for v in contrasts["sibling/public"]) and delta["mean"]>=.05 and delta["ci"][0]>0)
    selected="sibling" if eligible["sibling"] and (incremental or not eligible["public"]) else "public" if eligible["public"] else None
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,gates=checks,eligible=eligible,
        sibling_improvement=incremental,selected=selected,qualifies=selected is not None,sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("run",))
    cli.parse_args()
    study.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),study.base.p.replay.recover.deferred_opponent_discover(),study.order.native_support():
        run()
