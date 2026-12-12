"""Lock the public financing decision on fitting games and measure real held-out rank gains."""
import numpy as np
from pathlib import Path

import learn_sale_financing37 as study
from describe_reverse_warbands37 import archive

OUT=study.OUT


def block(seed,i):
    ref=study.mix.read(OUT/str(seed)/f"block-{i:03}.json")
    if ref["key"]!=study.KEYS[i]:raise ValueError("Wrong financing source schedule")
    return archive(Path(ref["file"]["path"]),ref["file"]["sha256"])


def utility(g):
    return 4.5-g["placement"]+2.1*(g["placement"]==1)


def fit():
    if (OUT/"models.json").exists():return
    fitted={}
    for s in study.SEEDS:
        x,y=[],[]
        total=0.
        starts=set()
        for i in range(96):
            arms=block(s,i)
            for a,b in zip(arms["keep"],arms["trade"],strict=True):
                if a["native_seed"] in starts:raise ValueError("Repeated fit origin")
                starts.add(a["native_seed"])
                diff=utility(b)-utility(a);total+=diff
                if a["pivot"]:
                    x.append(a["pivot"]["x"]);y.append(diff)
        if len(starts)!=3072 or not x:raise ValueError("Insufficient fitting support")
        xx=np.array(x);penalty=np.full(xx.shape[1],40.);penalty[0]=4.
        beta=np.linalg.solve(xx.T@xx+np.diag(penalty),xx.T@np.asarray(y))
        if not np.isfinite(beta).all():raise ValueError("Invalid financing value estimate")
        fitted[s]=dict(beta=beta.tolist(),fixed="trade" if total>0 else "keep",roots=len(starts),reached=len(x))
    study.store.freeze(OUT/"models.json",dict(design=study.r.train.sha(OUT/"protocol.json"),models=fitted))


def interval(d):
    rng=np.random.default_rng(561827)
    ds=np.concatenate([d[rng.integers(len(d),size=(200,len(d)))].mean(1) for _ in range(75)])
    return dict(mean=float(d.mean()),ci=np.quantile(ds,[.0125,.9875]).tolist(),n=len(d))


def score():
    if (OUT/"results.json").exists():return
    model=study.mix.read(OUT/"models.json")
    if model["design"]!=study.r.train.sha(OUT/"protocol.json"):raise ValueError("Frozen financing design changed")
    contrasts={k:[] for k in ("policy/keep","policy/fixed","sale/keep","trade/sale")}
    absolute,paired,checks,ids={}, {}, {},None
    for s in study.SEEDS:
        m=model["models"][str(s)];beta=np.array(m["beta"])
        panels={k:[] for k in (*study.ARMS,"policy","fixed")}
        selected=[]
        for i in range(96,128):
            arms=block(s,i)
            for name in study.ARMS:panels[name].append(arms[name])
            chosen=[]
            for a,b in zip(arms["keep"],arms["trade"],strict=True):
                use=bool(a["pivot"] and np.dot(beta,a["pivot"]["x"])>.10)
                selected.append(use);chosen.append(b if use else a)
            panels["policy"].append(chosen)
            panels["fixed"].append(arms[m["fixed"]])
        study.base.source_parity(panels)
        flat={k:sum(v,[]) for k,v in panels.items()}
        origin=[g["native_seed"] for g in flat["keep"]]
        if len(set(origin))!=1024 or len(origin)!=1024 or (ids is not None and ids!=origin):raise ValueError("Unmatched held roots")
        ids=origin
        for name,gs in flat.items():
            stats=study.exam.assess.summarize(panels[name])
            stats.update(reached=sum(bool(g["pivot"]) for g in gs),actual_sale=sum("sold_eid" in g["tx"] for g in gs),
                linked_buy=sum("bought_eid" in g["tx"] for g in gs),same_offer=sum(bool(g["tx"].get("same_offer")) for g in gs),
                exact_fieldings=sum(g["completed_trade"] for g in gs),wallet_paid=sum(bool(g["fee"]) for g in gs))
            absolute[f"{s}/{name}"]=stats
        for name in contrasts:
            a,b=name.split("/")
            d=np.array([y["placement"]-x["placement"] for x,y in zip(flat[a],flat[b],strict=True)])
            contrasts[name].append(d)
            paired[f"{s}/{name}"]=dict(all=interval(d),selected=interval(d[selected]) if any(selected) else None)
        now=absolute[f"{s}/policy"];keep=absolute[f"{s}/keep"]
        checks[s]=dict(selected=sum(selected),coverage=sum(selected)>=32 and now["exact_fieldings"]>=16,
            first=now["first"]>=keep["first"],top4=now["top4"]>=keep["top4"]-.02*1024,
            eighth=now["eighth"]<=keep["eighth"]+.02*1024,
            better=all(contrasts[k][-1].mean()>0 for k in ("policy/keep","policy/fixed")))
    equal={k:interval(np.mean(v,axis=0)) for k,v in contrasts.items()}
    ok=all(all(v for k,v in row.items() if k!="selected") for row in checks.values()) and all(
        equal[k]["mean"]>=cut and equal[k]["ci"][0]>0 for k,cut in (("policy/keep",.08),("policy/fixed",.04)))
    study.store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,checks=checks,
                                              eligible=bool(ok),models=study.r.train.sha(OUT/"models.json"),sealed_sources=0))
