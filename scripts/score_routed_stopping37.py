"""Fit disjoint-stage payment decisions and score their locked choices on matched native trajectories."""
from pathlib import Path

import learn_routed_stopping37 as study

np,store,mix,OUT=study.np,study.store,study.mix,study.OUT


def block(s,i):
    ref=mix.read(OUT/str(s)/f"block-{i:03}.json")
    if ref["key"]!=study.KEYS[i]: raise ValueError("Wrong scheduled training or held root")
    return study.market.archive(Path(ref["path"]),ref["sha256"])


def utility(g): return 4.5-g["placement"]+2.1*(g["placement"]==1)


def fit(rows):
    x=np.asarray([f for f,_ in rows])
    y=np.asarray([u for _,u in rows])
    mean=x.mean(0)
    scale=np.maximum(.1,x.std(0))
    z=np.column_stack((np.ones(len(x)),np.clip((x-mean)/scale,-4,4)))
    penalty=np.full(z.shape[1],.08*len(x))
    penalty[0]=1.
    w=np.linalg.solve(z.T@z+np.diag(penalty),z.T@y)
    if not np.isfinite(w).all(): raise ValueError("Invalid stopping model")
    return dict(rows=len(rows),mean=mean.tolist(),scale=scale.tolist(),coef=w.tolist())


def defer(model,node):
    if node is None: return False
    z=np.clip((np.array(node["features"])-model["mean"])/model["scale"],-4,4)
    return float(model["coef"][0]+z@model["coef"][1:])>.05


def fit_models():
    if (OUT/"models.json").exists(): return True
    fitted,coverage={},{}
    for s in study.market.SEEDS:
        late,early=[],[]
        fixed=np.zeros(3)
        all_ids=set()
        for i in range(study.FIT):
            arms=block(s,i)
            for a,b,c in zip(arms["0"],arms["1"],arms["2"],strict=True):
                origin=a["native_seed"]
                if origin in all_ids or len({origin,b["native_seed"],c["native_seed"]})!=1:
                    raise ValueError("Unpaired or duplicate fitting origin")
                all_ids.add(origin)
                u=np.array([utility(g) for g in (a,b,c)])
                fixed+=u
                if i%2==0 and b["node"]:
                    late.append((b["node"]["features"],u[2]-u[1]))
                if i%2 and a["node"]:
                    early.append((a["node"]["features"],b["node"],u))
        if len(all_ids)!=4096: raise ValueError("Wrong fitting support")
        coverage[s]=dict(late=len(late),early=len(early),origins=len(all_ids))
        if len(late)<64 or len(early)<128: continue
        last=fit(late)
        first=fit([(f,u[2 if defer(last,later) else 1]-u[0]) for f,later,u in early])
        fitted[s]=dict(first=first,second=last,best_fixed=int(fixed.argmax()),fixed_utilities=(fixed/len(all_ids)).tolist())
    if len(fitted)!=len(study.market.SEEDS):
        store.freeze(OUT/"insufficient.json",dict(coverage=coverage,reason="Prespecified separate training support not met",held_openings=0))
        return False
    store.freeze(OUT/"models.json",dict(design=study.r.train.sha(OUT/"protocol.json"),by_seed=fitted,coverage=coverage))
    return True


def interval(v):
    if not len(v): return dict(n=0,mean=None,ci=None)
    rng=np.random.default_rng(17824131)
    b=np.concatenate([v[rng.integers(len(v),size=(200,len(v)))].mean(1) for _ in range(100)])
    return dict(n=len(v),mean=float(v.mean()),ci=np.quantile(b,[.025/3,1-.025/3]).tolist())


def evaluate():
    models=mix.read(OUT/"models.json")
    if models["design"]!=study.r.train.sha(OUT/"protocol.json"): raise ValueError("Mismatched stopping protocol")
    absolute,paired,gates,roots={},{},{},None
    contrasts={k:[] for k in ("vs_natural","vs_fixed","acceptance_value")}
    for s in study.market.SEEDS:
        params=models["by_seed"][str(s)]
        panels={k:[] for k in ("0","1","2","learned")}
        accepted,waited,depths=[],[],[]
        pay_value=[]
        for i in range(study.FIT,len(study.KEYS)):
            arms=block(s,i)
            learned=[]
            for triple in zip(arms["0"],arms["1"],arms["2"],strict=True):
                a,b,c=triple
                wait=defer(params["first"],a["node"])
                later=2 if defer(params["second"],b["node"]) else 1
                depth=later if wait else 0
                accept=depth<2 and triple[depth]["node"] is not None
                # Deferring a retained first offer also invokes the locked later policy.
                alt=2 if depth==1 else later
                pay_value.append(triple[alt]["placement"]-triple[depth]["placement"] if accept else 0)
                accepted.append(accept)
                waited.append(wait)
                depths.append(depth)
                learned.append(triple[depth])
            for k in ("0","1","2"): panels[k].append(arms[k])
            panels["learned"].append(learned)
        study.base.source_parity(panels)
        ranks={}
        for k,data in panels.items():
            flat=sum(data,[])
            ids=[g["native_seed"] for g in flat]
            if len(set(ids))!=2048 or (roots is not None and roots!=ids): raise ValueError("Incomplete held stopping cohort")
            roots=ids
            ranks[k]=np.array([g["placement"] for g in flat])
            stats=study.market.exam.assess.summarize(data)
            absolute[f"{s}/{k}"]=dict(stats,wallet_paid=sum(bool(g["first_fee"]) for g in flat))
        diffs=dict(vs_natural=ranks["0"]-ranks["learned"],vs_fixed=ranks[str(params["best_fixed"])]-ranks["learned"],
                   acceptance_value=np.array(pay_value))
        for k,d in diffs.items():
            contrasts[k].append(d)
            paired[f"{s}/{k}"]=interval(d)
        conditional=interval(diffs["acceptance_value"][accepted])
        now,warm=absolute[f"{s}/learned"],absolute[f"{s}/0"]
        gates[s]=dict(waits=sum(waited)>=32,acceptances=sum(accepted)>=32,coverage=now["wallet_paid"]>=32 and now["paid_then_higher_tier_fielded"]>=16,
            points=all(diffs[k].mean()>0 for k in ("vs_natural","vs_fixed")),retained=bool(conditional["n"] and conditional["mean"]>0),
            first=now["first"]>=warm["first"],top4=now["top4"]>=warm["top4"]-.02*2048,eighth=now["eighth"]<=warm["eighth"]+.02*2048)
        paired[f"{s}/policy"]=dict(first_waits=sum(waited),explicit_acceptances=sum(accepted),by_depth=np.bincount(depths,minlength=3).tolist(),
            retained_payment_conditional=conditional)
    equal={k:interval(np.mean(v,axis=0)) for k,v in contrasts.items()}
    ok=all(all(g.values()) for g in gates.values()) and all(v["ci"][0]>0 for v in equal.values()) and equal["vs_natural"]["mean"]>=.05 and equal["vs_fixed"]["mean"]>=.03
    store.freeze(OUT/"results.json",dict(models=study.r.train.sha(OUT/"models.json"),absolute=absolute,paired=paired,equal=equal,
        gates=gates,qualifies=bool(ok),sealed_sources=0))
