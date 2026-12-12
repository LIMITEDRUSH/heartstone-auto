"""Test the fixed operating heads alone and together in new ordinary native lobbies."""
import argparse
from pathlib import Path

import train_recurring_recipient37 as fit
import evaluate_sequential_payment37 as pay

mix,store,r,c,np=fit.mix,fit.store,fit.r,fit.c,fit.np
OUT=fit.OUT/"evaluation"
ROLES=("parent","target","sale","joint")


def protocol():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),train=r.train.sha(fit.OUT/"protocol.json"),
        roles=ROLES,keys=mix.read(fit.OUT/"protocol.json")["held"],counter=r.train.sha(Path(pay.__file__)),
        statistic="Signed mean rank gain versus parent and differences in first, top4 and eighth. Bootstrap "
        "common opening jointly across roles and seeds, preserving their shared future keys. Operating "
        "head applied on ordinary cold starts, zero exploration. Conditional sample agrees before first "
        "eligible target. No slice selected by the learned outcome. See training protocol for the gate."))


def evaluate():
    locks=mix.read(fit.OUT/"locked.json")
    if locks!={str(s):r.train.sha(fit.receipt(s,fit.END)) for s in fit.KEYS}:
        raise ValueError("The tested weights differ from the fixed endpoints")
    store.freeze(OUT/"lock.json",dict(heads=locks,design=r.train.sha(OUT/"protocol.json")))
    if (OUT/"results.json").exists():
        return
    field,cat,_,_=fit.study.inputs()
    runs={}
    absolute,paired,gates={}, {}, {}
    gains=[]
    for s in fit.KEYS:
        parent=fit.order.restore(cat,s,"whole",64)[0].eval()
        w=np.array(mix.read(fit.receipt(s,fit.END))["state"]["w"])
        for role in ROLES:
            blocks=runs[s,role]=[]
            for key in mix.read(OUT/"protocol.json")["keys"]:
                if fit.base.paused():
                    return
                dest=OUT/str(s)/role/f"{key}.json.gz"
                if not dest.exists():
                    with pay.track_deployments(cat) as units:
                        rows,cost,_=fit.play(field,parent,cat,s,key,role,w)
                    for game,assets in zip(rows,units,strict=True):
                        game["acquisitions"]=list(assets.values())
                    c.gzip_write(dest,dict(rows=rows,cost=cost))
                games=c.read_gz(dest)["rows"]
                if role!="parent":
                    fit.check_pairs(runs[s,"parent"][len(blocks)],games)
                blocks.append(games)
            rows=sum(blocks,[])
            if len({g["native_seed"] for g in rows})!=384:
                raise ValueError("Missing normal opening")
            changed=lambda g,kind:any(e["kind"]==kind and e["parent"]!=e["chosen"] for e in g["operations"])
            elig=np.array([any(e["kind"]=="target" and e["alternatives"]>=2 for e in g["operations"]) for g in sum(runs[s,"parent"],[])])
            ranks=np.array([g["placement"] for g in rows])
            metrics=dict(games=len(rows),rank=float(ranks.mean()),first=int((ranks==1).sum()),
                top4=int((ranks<=4).sum()),eighth=int((ranks==8).sum()),paid_games=sum(any(u["price"]>0 for u in g["upgrades"]) for g in rows),
                paid=sum(sum(u["price"]>0 for u in g["upgrades"]) for g in rows),
                free=sum(sum(u["price"]==0 for u in g["upgrades"]) for g in rows),
                higher_tier_fielded=sum(any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1 for e in g["acquisitions"]) for g in rows),
                target_changed=sum(changed(g,"target") for g in rows),sale_changed=sum(changed(g,"sale") for g in rows),
                any_changed=sum(changed(g,"sale") or changed(g,"target") for g in rows),
                original_multi_target_origins=int(elig.sum()),rank_on_original_multi=float(ranks[elig].mean()) if elig.any() else None)
            absolute[f"{s}-{role}"]=metrics
            if role!="parent":
                diff=r.compare.compare(blocks,runs[s,"parent"],False)
                stat=paired[f"{s}-{role}"]=r.compare.interval(diff)
                if role=="joint":
                    gains.append(diff)
                    gates[str(s)]=bool(metrics["any_changed"]>=6 and stat["estimate"][0]>0 and
                        metrics["first"]>=absolute[f"{s}-parent"]["first"] and metrics["higher_tier_fielded"]>=8)
    fit.base.source_parity(runs)
    equal=r.compare.interval(np.mean(gains,axis=0))
    gates["equal"]=bool(equal["estimate"][0]>=.08 and equal["interval"][0][0]>0)
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,gates=gates,
        qualifies=all(gates.values()),training_library=185,sealed_exposures=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    protocol()
    if mode=="run":
        fit.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),fit.base.p.replay.recover.deferred_opponent_discover(),fit.order.native_support():
            evaluate()
