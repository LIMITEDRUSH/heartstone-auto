"""Evaluate two locked implicit-value actors and the equal-data clones in new normal native games."""
import argparse
from collections import Counter
from pathlib import Path

import train_native_iql37 as fit
import evaluate_native_order37 as assess
import evaluate_sequential_payment37 as pay

base,order,mix,r,store,c,np=fit.base,fit.order,fit.mix,fit.r,fit.store,fit.c,fit.np
OUT=fit.OUT/"evaluation"
ROLES=("whole64","bc","iql")
KEYS=tuple(841735037+64*i for i in range(16))


def register():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),training=r.train.sha(fit.OUT/"training-protocol.json"),
        keys=KEYS,roles=ROLES,sources=185,
        comparison="Paired native and recorded streams for 512 new normal full-rule lobbies per seed/role. "
        "Fixed epoch 4 for both extractions. All native actions and unsupported/unfavorable openings retained. "
        "Report opening-equal rank/first/top4/eighth with root bootstrap jointly across the two trained seeds. "
        "Diagnostics of positive fee, zero fee, tiers, after-payment higher-tier use, move-cap closes, and "
        "action divergence. Data concern the fixed training source library. No protected-source selection here."))


def summarize(blocks):
    result=assess.summarize(blocks)
    counts=Counter()
    prices=Counter()
    for row in sum(blocks,[]):
        pays=[u for u in row["upgrades"] if u["price"]>0]
        if pays:
            prices[pays[0]["price"]]+=1
        for t in range(2,7):
            counts[f"reached_tier_{t}_at_observed_recruit_end"]+=any(z["tier"]>=t for z in row["end_turn"])
        counts["paid_then_higher_tier_fielded"]+=any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1
                                                    for e in row["acquisitions"])
    return dict(result,**counts,first_paid_fee=dict(prices))


def run():
    locks=mix.read(fit.OUT/"locked.json")
    expected={f"{s}-{role}":mix.read(fit.receipt(s,role,fit.ACTOR))["checkpoint"] for s in fit.dataset.SEEDS for role in fit.ROLES}
    if locks!=expected:
        raise ValueError("A selected weight differs from the fixed endpoint")
    store.freeze(OUT/"lock.json",dict(actors=locks,design=r.train.sha(OUT/"protocol.json")))
    if (OUT/"results.json").exists():
        return
    field,cat,_,_=order.study.inputs()
    runs={}
    absolute,paired,gates={}, {}, {}
    diffs=[]
    for s in fit.dataset.SEEDS:
        for role in ROLES:
            actor=order.restore(cat,s,"whole",64)[0].eval()
            if role!="whole64":
                fit.restore(s,role,fit.ACTOR,actor,None,"cpu")
            blocks=runs[s,role]=[]
            for k in KEYS:
                if base.paused():
                    return
                p=OUT/str(s)/role/f"{k}.json.gz"
                if not p.exists():
                    with pay.track_deployments(cat) as units,assess.count_native_caps() as caps:
                        rows,cost,_=base.play(order.study.engine,field,actor,k,32,False,s)
                    for g,u,cap in zip(rows,units,caps,strict=True):
                        g.update(acquisitions=list(u.values()),cap_closes=cap)
                    c.gzip_write(p,dict(rows=rows,cost=cost))
                blocks.append(c.read_gz(p)["rows"])
            if len({g["native_seed"] for g in sum(blocks,[])})!=512:
                raise ValueError("Missing fixed normal openings")
            absolute[f"{s}-{role}"]=summarize(blocks)
        new=absolute[f"{s}-iql"]
        parent=absolute[f"{s}-whole64"]
        ok=(new["first"]>=max(1,parent["first"]) and new["paid_games"]>=32 and new["paid_then_higher_tier_fielded"]>=16
            and (new["top4"]-parent["top4"])/512>=-.02 and (new["eighth"]-parent["eighth"])/512<=.02)
        for role in ROLES[:2]:
            d=r.compare.compare(runs[s,"iql"],runs[s,role],False)
            p=paired[f"{s}-vs-{role}"]=r.compare.interval(d)
            p["different_histories"]=sum(a["actions"]!=b["actions"] for a,b in zip(sum(runs[s,"iql"],[]),sum(runs[s,role],[]),strict=True))
            ok &= p["estimate"][0]>0
            if role=="bc":
                diffs.append(d)
        gates[str(s)]=bool(ok)
    base.source_parity(runs)
    equal=r.compare.interval(np.mean(diffs,axis=0))
    gates["joint"]=bool(equal["estimate"][0]>=.10 and equal["interval"][0][0]>0)
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal_vs_bc=equal,gates=gates,
        qualifies=all(gates.values()),sealed_exposures=0,validation_exposures=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","run"))
    mode=parser.parse_args().mode
    register()
    if mode=="run":
        fit.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
