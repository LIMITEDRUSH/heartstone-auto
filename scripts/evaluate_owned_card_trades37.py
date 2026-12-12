"""Compare two locked post-investment trading heads in normal and curriculum openings."""
from pathlib import Path

import train_owned_card_trades37 as study

market, store, mix, np = study.market,study.store,study.mix,study.np
OUT = study.OUT/"development"


def run():
    if (OUT/"results.json").exists(): return
    weights=mix.read(study.OUT/"locked.json")
    if weights!={f"{s}/{k}":mix.read(study.receipt(s,k,study.END))["checkpoint"] for s in study.TRAIN for k in study.ROLES}:
        raise ValueError("Both trading endpoints must be locked before development")
    field,cat,_,_=study.study.inputs()
    actors={s:market.mid.actors(cat,s) for s in study.TRAIN}
    donors={s:study.study.restore(cat,"ordinary",s,1536)[0].eval() for s in study.TRAIN}
    absolute,paired,gates,equal,resources={},{},{},{},{}
    for course,keys in study.DEV.items():
        deltas={"vs_warm":[],"vs_item":[],"item_vs_warm":[]}
        identities=None
        for s in study.TRAIN:
            panels={}
            for role in ("warm",*study.ROLES):
                model,_=study.restore(s,"item" if role=="warm" else role,0 if role=="warm" else study.END)
                panels[role]=[]
                for key in keys:
                    if study.base.paused(): return
                    ix=OUT/course/str(s)/role/f"{key}.json"
                    if not ix.exists():
                        rows,cost,_=study.play(field,cat,actors[s],donors[s],model,s,key,course=="early_paid",-1)
                        path=study.RUN/"development"/course/str(s)/role/f"{key}.json.gz"
                        sha=study.c.gzip_write(path,rows)
                        store.freeze(ix,dict(key=key,path=str(path),sha256=sha,cost=cost))
                    ref=mix.read(ix)
                    if ref["key"]!=key: raise ValueError("Unregistered case")
                    panels[role].append(market.archive(Path(ref["path"]),ref["sha256"]))
                    for k,v in ref["cost"].items(): resources[k]=resources.get(k,0)+v
                rows=sum(panels[role],[])
                ids=[g["native_seed"] for g in rows]
                if len(set(ids))!=len(keys)*32 or identities is not None and ids!=identities:
                    raise ValueError("Unpaired trading cohorts")
                identities=ids
                forced=sum(g["course_payment"] is not None for g in rows)
                paid=sum(g["first_fee"] is not None for g in rows)
                if course=="normal" and forced: raise ValueError("Scripted payment on normal evaluation")
                absolute[f"{course}/{s}/{role}"]=dict(market.exam.assess.summarize(panels[role]),
                    scripted_first_fee=forced,voluntary_first_fee=paid-forced,
                    eligible=sum(bool(g["card_menus"]) for g in rows),
                    changed=sum(any(m[2]!=m[3] for m in g["card_menus"]) for g in rows),
                    changes_by_family={name:sum(m[2]!=m[3] for g in rows for m in g["card_menus"] if (m[2]<study.L.A_SELL)==buy)
                                       for name,buy in (("buy",True),("sell",False))})
            study.base.source_parity(panels)
            ranks={k:np.array([g["placement"] for g in sum(v,[])]) for k,v in panels.items()}
            for label,k,ref in (("vs_warm","relational","warm"),("vs_item","relational","item"),("item_vs_warm","item","warm")):
                d=ranks[ref]-ranks[k]
                deltas[label].append(d)
                paired[f"{course}/{s}/{label}"]=market.interval(d)
            if course=="normal":
                now,warm=(absolute[f"{course}/{s}/{k}"] for k in ("relational","warm"))
                gates[s]=dict(changed=now["changed"]>=32,paid=now["voluntary_first_fee"]>=32,
                    higher=now["paid_then_higher_tier_fielded"]>=16,first=now["first"]>=max(1,warm["first"]),
                    top4=now["top4"]>=warm["top4"]-.02*len(identities),eighth=now["eighth"]<=warm["eighth"]+.02*len(identities))
        for k,v in deltas.items(): equal[f"{course}/{k}"]=market.interval(np.mean(v,axis=0))
    comparisons={"normal/vs_warm":.05,"normal/vs_item":.03,"early_paid/vs_warm":.10}
    requirements={}
    for tag,threshold in comparisons.items():
        field,measure=tag.split("/")
        requirements[tag]=all(paired[f"{field}/{s}/{measure}"]["mean"]>0 for s in study.TRAIN) and (
            equal[tag]["mean"]>=threshold and equal[tag]["ci"][0]>0)
    store.freeze(OUT/"results.json",dict(weights=weights,absolute=absolute,paired=paired,equal=equal,gates=gates,
        comparisons=requirements,qualifies=all(requirements.values()) and all(all(v.values()) for v in gates.values()),
        cost=resources,sealed_sources=0))


if __name__=="__main__":
    study.torch.set_num_threads(1)
    with mix.research.run_lock(study.OUT),study.base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        study.register()
        run()
