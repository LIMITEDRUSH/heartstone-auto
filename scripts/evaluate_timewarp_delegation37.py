"""Deploy the locked two-stage seasonal chooser on uninterrupted new normal openings."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import learn_timewarp_delegation37 as learn

visits,market,store,mix,np=learn.visits,learn.market,learn.store,learn.mix,learn.np
OUT, RUN = learn.OUT/"live", visits.RUN.parent/learn.OUT.name/"live"


class Chooser(visits.VisitPolicy):
    def __init__(self,actors,donor,s,key,offers,params):
        super().__init__(actors,donor,s,key,(),None)
        self.encoder,self.params=offers,params
        self.decisions=[{} for _ in range(32)]

    def forward(self,f,ids,mask,hero):
        result=super().forward(f,ids,mask,hero)
        for j,slot in enumerate(self.slots):
            h=slot//8
            records=self.visits[h]
            at=int(self.at[h])
            if not records or records[-1]["at"]!=at: continue
            event=records[-1]
            t=event["turn"]
            decisions=self.decisions[h]
            if t not in decisions and event["offered_change"]:
                feature=self.encoder.describe(event,decisions.get(6,{}).get("delegate",False))
                grant=learn.choose(self.params["minor" if t==6 else "major"],feature)
                decisions[t]=dict(at=at,delegate=grant,current=event["current"],donor=event["donor"],
                                  chronum=event["chronum"],offers=event["legal"])
            if decisions.get(t,{}).get("delegate",False):
                action=event["donor"]
                if not mask[j,action]: raise ValueError("Seasonal chooser selected an illegal option")
                event["executed"]=action
                self.proposed[j]=action
                result[j].zero_()
                result[j,action]=1.
        return result


def play(field,cat,actors,donor,s,key,offers,params):
    ctl=Chooser(actors,donor,s,key,offers,params)
    with patch.object(market,"MarketPolicy",return_value=ctl):
        rows,cost=market.play(field,cat,actors,donor,"early1536",s,key)
    for h,g in enumerate(rows):
        g.update(visits=ctl.visits[h],seasonal_decisions=ctl.decisions[h])
        for event in g["visits"]:
            if g["actions"][event["at"]]!=event["executed"]: raise ValueError("Selected offer did not execute")
    return rows,cost


def fixture(field,cat,actors,donor,s,offers,params):
    dst=OUT/str(s)/"engineering.json"
    if dst.exists(): return
    i=0
    ix=mix.read(visits.OUT/str(s)/f"block-{i:03}.json")
    arms=market.archive(Path(ix["path"]),ix["sha256"])
    rows,cost=play(field,cat,actors,donor,s,ix["key"],offers,params)
    branches=Counter()
    for h,g in enumerate(rows):
        tree=learn.tree(arms,h,offers)
        minor=learn.choose(params["minor"],tree["node"][6])
        major=learn.choose(params["major"],tree["node"][90+int(minor)])
        branch=learn.BRANCH[minor,major]
        expected=arms[branch][h]
        for t,choice in ((6,minor),(9,major)):
            if g["seasonal_decisions"].get(t,{}).get("delegate",False)!=choice:
                raise ValueError("Live decision and archived treatment mapping differ")
        if any(g[k]!=expected[k] for k in ("actions","sources","placement","first_fee","acquisitions","native_seed")):
            raise ValueError(f"Live schedule did not reproduce {s}/{h}/{branch}")
        branches[branch]+=1
    store.freeze(dst,dict(archive=ix["sha256"],matched=32,branches=branches,cost=cost))


def run(mode):
    entry=mix.read(learn.OUT/"internal.json")
    if not entry["enter_live"]: raise ValueError("Internal seasonal learning did not qualify")
    models=mix.read(learn.OUT/"models.json")
    frozen=market.r.train.sha(learn.OUT/"models.json")
    if frozen!=entry["models"]: raise ValueError("Seasonal model changed")
    store.freeze(OUT/"protocol.json",dict(driver=market.r.train.sha(Path(__file__)),models=frozen,earlier=market.r.train.sha(learn.OUT/"protocol.json"),
        entry=market.r.train.sha(learn.OUT/"internal.json"),keys=learn.FRESH,bank=market.r.train.sha(market.c.direct.pilot.DATA/"banks/train.json"),
        execution="Actual closed loop for learned and fixed operators from first hero choice to terminal. No reference action, common-prefix override, reset, resampling or inference-time simulation. For each seed deduplicate identical constant controls. Verify the learned controller on the first 32 previously completed openings before dispatch. Reproduce complete accepted actions, source stream, EID acquisitions, native wallet and result of the path selected from the four-way archive. Use the live gates already registered before fitting."))
    field,cat,_,_=visits.study.inputs()
    offers=learn.Offers(cat)
    actors={s:market.mid.actors(cat,s) for s in market.SEEDS}
    donors={s:visits.study.restore(cat,"ordinary",s,1536)[0].eval() for s in market.SEEDS}
    for s in market.SEEDS: fixture(field,cat,actors[s],donors[s],s,offers,models["by_seed"][str(s)])
    if mode=="engineering" or (OUT/"results.json").exists(): return
    absolute,paired,gates,comps,identity,costs={},{},{},{k:[] for k in ("current","both","fit_best")},None,Counter()
    for s in market.SEEDS:
        p=models["by_seed"][str(s)]
        controls=list(dict.fromkeys(["current","both",p["best_fixed"]]))
        panels={k:[] for k in controls+["learned"]}
        for key in learn.FRESH:
            for role in panels:
                if market.base.paused(): return
                dst=OUT/str(s)/role/f"{key}.json"
                if not dst.exists():
                    if role=="learned": rows,cost=play(field,cat,actors[s],donors[s],s,key,offers,p)
                    else: rows,cost,_=visits.play(field,cat,actors[s],donors[s],s,key,role,None)
                    path=RUN/str(s)/role/f"{key}.json.gz"
                    sha=market.c.gzip_write(path,rows)
                    store.freeze(dst,dict(key=key,role=role,path=str(path),sha256=sha,cost=cost))
                ref=mix.read(dst)
                if ref["key"]!=key or ref["role"]!=role: raise ValueError("Incorrect held opening")
                panels[role].append(market.archive(Path(ref["path"]),ref["sha256"]))
                costs.update(ref["cost"])
            print(s,key,flush=True)
        market.base.source_parity(panels)
        ranks={}
        for role,batches in panels.items():
            rows=sum(batches,[])
            roots=[g["native_seed"] for g in rows]
            if len(set(roots))!=2048 or identity is not None and roots!=identity:
                raise ValueError("Unmatched free-play cohort")
            identity=roots
            ranks[role]=np.array([g["placement"] for g in rows])
            stats=market.exam.assess.summarize(batches)
            stats.update(wallet_paid=sum(bool(g["first_fee"]) for g in rows),visits=visits.visit_stats(rows))
            if role=="learned":
                for val in (False,True):
                    stats["keep" if not val else "grant"]=sum(any(e["delegate"]==val for e in g["seasonal_decisions"].values()) for g in rows)
            absolute[f"{s}/{role}"]=stats
        for role in comps:
            k=p["best_fixed"] if role=="fit_best" else role
            gain=ranks[k]-ranks["learned"]
            comps[role].append(gain)
            paired[f"{s}/{role}"]=market.interval(gain)
        now,warm=absolute[f"{s}/learned"],absolute[f"{s}/current"]
        gates[s]=dict(choices=min(now["keep"],now["grant"])>=32,fees=now["wallet_paid"]>=32,
                      operation=now["paid_then_higher_tier_fielded"]>=16,first=now["first"]>=warm["first"],
                      top4=now["top4"]>=warm["top4"]-.02*2048,eighth=now["eighth"]<=warm["eighth"]+.02*2048)
    equal={k:market.interval(np.mean(v,axis=0)) for k,v in comps.items()}
    passed=all(all(row.values()) for row in gates.values()) and all(v["mean"]>=(.08 if k=="current" else .03)
        and v["ci"][0]>0 and all(d.mean()>0 for d in comps[k]) for k,v in equal.items())
    store.freeze(OUT/"results.json",dict(frozen=frozen,absolute=absolute,paired=paired,gates=gates,equal=equal,
        qualifies=bool(passed),cost=costs,sealed_sources=0))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("engineering","run"))
    mode=parser.parse_args().mode
    market.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),market.base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        run(mode)
