"""Test a locked freeze-recovery actor against keeping, trading, and ending the recruit."""
from collections import Counter
from pathlib import Path

import train_frozen_market37 as train

market, np, mix, store = train.market, train.np, train.mix, train.store
OUT, RUN = train.OUT/"development", train.RUN/"development"
CONTROLS = ("warm","market","end")


def summarize(blocks):
    stats = market.exam.assess.summarize(blocks)
    rows = sum(blocks,[])
    stats.update(wallet_paid=sum(bool(g["first_fee"]) for g in rows),
                 kept=sum(any(e["choice"]==0 for e in g["freeze_events"]) for g in rows),
                 exercised=sum(bool(g["freeze_changes"]) for g in rows),
                 recovery_actions=Counter(a for g in rows for _,_,a in g["freeze_changes"]),
                 first_offers=Counter(e["turn"] for g in rows for e in g["freeze_events"]),
                 nonend_options=sum(e["alternative"]!=train.L.A_END for g in rows for e in g["freeze_events"]),
                 paid_recovery=sum(any(at>g["first_fee"]["at"] for at,_,_ in g["freeze_changes"]) for g in rows if g["first_fee"]),
                 paid_recovery_nonend=sum(any(at>g["first_fee"]["at"] and a!=train.L.A_END for at,_,a in g["freeze_changes"]) for g in rows if g["first_fee"]))
    return stats


def run():
    weights = {str(s):mix.read(train.index(s,train.END))["checkpoint"] for s in train.TRAIN}
    if mix.read(train.OUT/"locked.json")!=weights: raise ValueError("Wrong freeze handling endpoints")
    store.freeze(OUT/"lock.json",dict(weights=weights,protocol=train.sha(train.OUT/"protocol.json"),keys=train.DEV))
    if (OUT/"results.json").exists(): return
    field,cat,_,_ = market.order.study.inputs()
    absolute, paired, guards, cost = {},{},{},Counter()
    gain = {k:[] for k in CONTROLS}
    common_roots = None
    for s in train.TRAIN:
        actors = market.mid.actors(cat,s)
        donor = market.order.study.restore(cat,"ordinary",s,1536)[0].eval()
        head = train.restore(s,train.END)[0]
        panels = {k:[] for k in (*CONTROLS,"learned")}
        for key in train.DEV:
            for mode in panels:
                if train.base.paused(): return
                receipt = OUT/str(s)/mode/f"{key}.json"
                if not receipt.exists():
                    rows,used = train.play(field,cat,actors,donor,head,s,key,mode)
                    path = RUN/str(s)/mode/f"{key}.json.gz"
                    tape = train.c.gzip_write(path,rows)
                    store.freeze(receipt,dict(key=key,mode=mode,path=str(path),sha256=tape,cost=used))
                ref = mix.read(receipt)
                if (ref["key"],ref["mode"])!=(key,mode): raise ValueError("Unexpected freeze evaluation block")
                panels[mode].append(market.archive(Path(ref["path"]),ref["sha256"]))
                cost.update(ref["cost"])
            print(s,key,flush=True)
        train.base.source_parity(panels)
        ranks = {}
        for mode,blocks in panels.items():
            ids = [g["native_seed"] for g in sum(blocks,[])]
            if len(set(ids))!=2048 or common_roots is not None and ids!=common_roots:
                raise ValueError("Unmatched normal openings")
            common_roots = ids
            absolute[f"{s}/{mode}"] = summarize(blocks)
            ranks[mode] = np.array([g["placement"] for g in sum(blocks,[])])
        for k in CONTROLS:
            delta = ranks[k]-ranks["learned"]
            gain[k].append(delta)
            paired[f"{s}/{k}"] = market.interval(delta)
        a,old = (absolute[f"{s}/{m}"] for m in ("learned","warm"))
        guards[s] = dict(operating=a["exercised"]>=32 and a["kept"]>=16,fees=a["wallet_paid"]>=32,
            fielded=a["paid_then_higher_tier_fielded"]>=16,first=a["first"]>=old["first"],
            top4=a["top4"]>=old["top4"]-.02*2048,eighth=a["eighth"]<=old["eighth"]+.02*2048)
    equal = {k:market.interval(np.mean(v,axis=0)) for k,v in gain.items()}
    passed = all(all(g.values()) for g in guards.values()) and all(
        a["mean"]>=(.08 if k=="warm" else .03) and a["ci"][0]>0 and all(d.mean()>0 for d in gain[k]) for k,a in equal.items())
    store.freeze(OUT/"results.json",dict(weights=weights,absolute=absolute,paired=paired,equal=equal,
        guard=guards,qualifies=bool(passed),cost=cost,development_sources=185,sealed_sources=0))


if __name__=="__main__":
    train.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),market.order.native_support(),train.base.p.replay.recover.deferred_opponent_discover():
        train.register()
        run()
