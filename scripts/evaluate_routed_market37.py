"""Score both fixed market-training endpoints against their common successful initializer."""
from pathlib import Path

import train_routed_market37 as train

market,store,mix,base,r,c,np = train.market,train.store,train.mix,train.base,train.r,train.c,train.np
OUT = train.OUT/"development"


def interval(x):
    rng = np.random.default_rng(17311491)
    sampled = np.concatenate([x[rng.integers(len(x),size=(200,len(x)))].mean(1) for _ in range(100)])
    return dict(mean=float(x.mean()),ci=np.quantile(sampled,[.0125,.9875]).tolist())


def run():
    if (OUT/"results.json").exists(): return
    weights = {f"{s}/{role}":mix.read(train.index(s,role,train.END))["checkpoint"] for s in train.TRAIN for role in train.ROLES}
    if mix.read(train.OUT/"locked.json")!=weights: raise ValueError("Incorrect endpoints")
    store.freeze(OUT/"lock.json",dict(weights=weights,design=r.train.sha(train.OUT/"protocol.json"),keys=train.DEV))
    field,cat,_,_=train.order.study.inputs()
    roles = ("warm",*train.ROLES)
    absolute,paired,gates,delta = {},{},{},{role:[] for role in (*train.ROLES,"late/whole")}
    roots = None
    for s in train.TRAIN:
        actors = market.mid.actors(cat,s)
        blocks = {}
        for role in roles:
            donor = train.order.study.restore(cat,"ordinary",s,1536)[0].eval() if role=="warm" else train.restore(cat,s,role,train.END)[0]
            blocks[role] = []
            for key in train.DEV:
                if base.paused(): return
                index = OUT/str(s)/role/f"{key}.json"
                if not index.exists():
                    rows,cost = market.play(field,cat,actors,donor,"early1536",s,key)
                    path = train.RUN/"development"/str(s)/role/f"{key}.json.gz"
                    sha = c.gzip_write(path,rows)
                    store.freeze(index,dict(path=str(path),sha256=sha,cost=cost))
                ref = mix.read(index)
                rows = market.archive(Path(ref["path"]),ref["sha256"])
                blocks[role].append(rows)
            flat = sum(blocks[role],[])
            ids = [g["native_seed"] for g in flat]
            if len(set(ids))!=1024 or (roots is not None and roots!=ids): raise ValueError("Unpaired market roots")
            roots = ids
            stats = market.exam.assess.summarize(blocks[role])
            stats["wallet_paid"] = sum(bool(g["first_fee"]) for g in flat)
            absolute[f"{s}/{role}"] = stats
        base.source_parity(blocks)
        ranks = {role:np.array([g["placement"] for g in sum(blocks[role],[])]) for role in roles}
        for role,k,ref in (("whole","whole","warm"),("late","late","warm"),("late/whole","late","whole")):
            d = ranks[ref]-ranks[k]
            delta[role].append(d)
            paired[f"{s}/{role}"] = interval(d)
        old = absolute[f"{s}/warm"]
        for role in train.ROLES:
            a = absolute[f"{s}/{role}"]
            gates[f"{s}/{role}"] = dict(positive=paired[f"{s}/{role}"]["mean"]>0,first=a["first"]>=max(1,old["first"]),
                top4=a["top4"]>=old["top4"]-.02*1024,eighth=a["eighth"]<=old["eighth"]+.02*1024,
                coverage=a["wallet_paid"]>=32 and a["paid_then_higher_tier_fielded"]>=16)
    equal = {k:interval(np.mean(v,axis=0)) for k,v in delta.items()}
    good = {k:equal[k]["mean"]>=.10 and equal[k]["ci"][0]>0 and all(all(gates[f"{s}/{k}"].values()) for s in train.TRAIN) for k in train.ROLES}
    late_ahead = equal["late/whole"]["mean"]>=.05 and all(paired[f"{s}/late/whole"]["mean"]>0 for s in train.TRAIN)
    selected = "late" if good["late"] and (not good["whole"] or late_ahead) else "whole" if good["whole"] else None
    store.freeze(OUT/"results.json",dict(weights=weights,absolute=absolute,paired=paired,equal=equal,gates=gates,qualifies=good,selected=selected,sealed_sources=0))


if __name__=="__main__":
    train.torch.set_num_threads(1)
    with mix.research.run_lock(train.OUT),base.p.replay.recover.deferred_opponent_discover(),train.order.native_support():
        train.register()
        run()
