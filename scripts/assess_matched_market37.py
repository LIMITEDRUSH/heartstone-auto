"""Revalue the two funding choices only after all continuation actors have been frozen."""
from collections import Counter
from pathlib import Path

import train_matched_market37 as train
import score_routed_stopping37 as ridge

fork, market, np, mix, store = train.fork, train.market, train.np, train.mix, train.store
OUT = train.OUT/"assessment"
OPERATORS = ("warm",*train.ROLES)


def block(field,cat,actors,nets,s,i):
    key = train.KEYS[i]
    refpath = OUT/str(s)/f"block-{i:03}.json"
    if refpath.exists():
        ix = mix.read(refpath)
        return market.archive(Path(ix["path"]),ix["sha256"])
    warm = nets["balanced"].warm
    canonical,cost,_,ref = fork.play(field,cat,actors,warm,None,s,key,"natural",evidence=True)
    arms, costs = {"canonical":canonical}, {"canonical":cost}
    for operator in OPERATORS:
        model = None if operator=="warm" else nets[operator].learner
        pair = []
        for action in ("buy","pay"):
            k = operator+"_"+action
            arms[k],costs[k],_,_ = fork.play(field,cat,actors,warm,model,s,key,action,reference=ref,evidence=True)
            fork.verify(canonical,arms[k])
            pair.append(arms[k])
        fork.verify(*pair)
    path = train.RUN/"assessment"/str(s)/f"block-{i:03}.json.gz"
    digest = train.c.gzip_write(path,arms)
    store.freeze(refpath,dict(key=key,path=str(path),sha256=digest,costs=costs))
    return arms


def flatten(panels):
    rows = {k:sum((b[k] for b in panels),[]) for k in panels[0]}
    ids = [g["native_seed"] for g in rows["canonical"]]
    if len(set(ids))!=len(ids) or any([g["native_seed"] for g in games]!=ids for games in rows.values()):
        raise ValueError("Unpaired assessment roots")
    return rows,ids


def compact(arms):
    data = {}
    for role,games in arms.items():
        records = []
        for g in games:
            linked = any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1 for e in g["acquisitions"])
            records.append(dict(native_seed=g["native_seed"],node=g["node"],placement=g["placement"],
                actual_fee=bool(g["first_fee"]),linked=linked,free=any(e["price"]==0 for e in g["upgrades"]),
                tier=max((e["tier"] for e in g["end_turn"]),default=0)))
        data[role] = records
    return data


def vector(node,vocab):
    # Predecision values and train-supported printed card identity only.
    return node["features"]+[float(node["card"]==card) for card in vocab]


def fit(rows):
    nodes = [g["node"] for g in rows["canonical"]]
    counts = Counter(n["card"] for n in nodes if n)
    vocab = sorted(k for k,n in counts.items() if n>=16)
    models = {}
    for name in OPERATORS:
        records = []
        for n,buy,pay in zip(nodes,rows[name+"_buy"],rows[name+"_pay"],strict=True):
            if n:
                records.append((vector(n,vocab),ridge.utility(pay)-ridge.utility(buy)))
        models[name] = ridge.fit(records)
    return dict(models=models,vocab=vocab,origins=len(nodes),opportunities=sum(n is not None for n in nodes))


def use_pay(model,vocab,node):
    if node is None:
        return False
    z = np.clip((np.asarray(vector(node,vocab))-model["mean"])/model["scale"],-4,4)
    est = model["coef"][0]+z@model["coef"][1:]
    if abs(est)<=.10:
        return node["original"]==fork.L.A_UPGRADE
    return bool(est>0)


def interval(v):
    rng = np.random.default_rng(19371073)
    d = np.concatenate([v[rng.integers(len(v),size=(200,len(v)))].mean(1) for _ in range(100)])
    return dict(mean=float(v.mean()),ci=np.quantile(d,[.005,.995]).tolist())


def summarize(by_seed,models):
    gains = {k:[] for k in ("vs_warm","vs_matched","paid_operation","pay_decision","buy_decision")}
    stats, details, guards = {},{},{}
    for s,(rows,origins) in by_seed.items():
        p = models[str(s)]
        canonical = rows["canonical"]
        nodes = [g["node"] for g in canonical]
        natural = np.array([bool(n and n["original"]==fork.L.A_UPGRADE) for n in nodes])
        active = np.array([n is not None for n in nodes])
        ranks, decisions = {},{}
        def save(role,games):
            rank = np.array([g["placement"] for g in games])
            ranks[role] = rank
            stats[f"{s}/{role}"] = dict(n=len(games),rank=float(rank.mean()),first=int((rank==1).sum()),
                top4=int((rank<=4).sum()),eighth=int((rank==8).sum()),paid=sum(g["actual_fee"] for g in games),
                free=sum(g["free"] for g in games),paid_then_higher_tier_fielded=sum(g["linked"] for g in games),
                peak_observed_end_tier=dict(Counter(g["tier"] for g in games)))
        save("canonical",canonical)
        for k in OPERATORS:
            buy,pay = rows[k+"_buy"],rows[k+"_pay"]
            choice = np.array([use_pay(p["models"][k],p["vocab"],n) for n in nodes])
            decisions[k] = choice
            save(k+"_buy",buy)
            save(k+"_pay",pay)
            save(k+"_natural",[pay[j] if q else buy[j] for j,q in enumerate(natural)])
            save(k+"_learned",[pay[j] if q else buy[j] for j,q in enumerate(choice)])
        q = decisions["balanced"]
        selected = ranks["balanced_learned"]
        terms = dict(vs_warm=ranks["canonical"]-selected,vs_matched=ranks["ordinary_learned"]-selected,
            paid_operation=ranks["ordinary_pay"]-ranks["balanced_pay"],
            pay_decision=(ranks["balanced_buy"]-ranks["balanced_pay"])*q,
            buy_decision=(ranks["balanced_pay"]-ranks["balanced_buy"])*(active&~q))
        for k,v in terms.items():
            gains[k].append(v)
        now, old = stats[f"{s}/balanced_learned"],stats[f"{s}/canonical"]
        guards[s] = dict(points=all(v.mean()>0 for v in terms.values()),pay=int(q.sum())>=32,
            hold=int((active&~q).sum())>=32,to_pay=int((q&~natural).sum())>=16,
            to_buy=int((active&~q&natural).sum())>=16,fees=now["paid"]>=32,
            linked=now["paid_then_higher_tier_fielded"]>=16,first=now["first"]>=max(1,old["first"]),
            top4=now["top4"]>=old["top4"]-.02*len(q),eighth=now["eighth"]<=old["eighth"]+.02*len(q))
        details[s] = dict(origins=origins,reached=int(active.sum()),natural_pays=int(natural.sum()),
            model_choices={k:v.tolist() for k,v in decisions.items()},ranks={k:v.tolist() for k,v in ranks.items()},
            paired={k:interval(v) for k,v in terms.items()},natural_recombination_rank_mismatches=int((ranks["warm_natural"]!=ranks["canonical"]).sum()))
    joint = {k:interval(np.mean(v,axis=0)) for k,v in gains.items()}
    threshold = dict(vs_warm=.10,vs_matched=.05,paid_operation=.05,pay_decision=0,buy_decision=0)
    passed = all(all(v.values()) for v in guards.values()) and all(v["mean"]>=threshold[k] and v["ci"][0]>0 for k,v in joint.items())
    store.freeze(OUT/"results.json",dict(qualifies=bool(passed),absolute=stats,gates=guards,by_seed=details,
        equal=joint,gate_models=train.sha(OUT/"models.json"),sealed_sources=0))


def run():
    if (OUT/"results.json").exists():
        return
    locks = {f"{s}/{role}":mix.read(train.index(s,role,train.END))["checkpoint"] for s in train.TRAIN for role in train.ROLES}
    if locks!=mix.read(train.OUT/"locked.json"):
        raise ValueError("Operating models not fixed at the registered budget")
    store.freeze(OUT/"protocol.json",dict(actors=locks,design=train.sha(train.OUT/"protocol.json"),
        features="The full declared pre-funding node in the collector and training-frequent (>=16) printed purchase IDs; fit separately each seed and continuer. Ridge as in the two-offer model. Choose a branch on its signed paired terminal utility; absolute predicted difference <=.10 retains the warm choice. Absent node uses canonical policy. Training and held groups are disjoint full original openings; both seeds and seven complete endpoints stay aligned. Keep warm canonical as actual unforced comparator, and report counterfactual warm reassembly rank differences due to floating-point batch geometry. New live free-running test still required on a pass."))
    field,cat,_,_ = market.order.study.inputs()
    owned = {s:market.mid.actors(cat,s) for s in train.TRAIN}
    nets = {s:{role:train.restore(cat,s,role,train.END)[0] for role in train.ROLES} for s in train.TRAIN}
    models, by_seed = {},{}
    training_ids = set()
    for part,batch_ids in (("fit",range(train.FIT)),("held",range(train.FIT,len(train.KEYS)))):
        common = None
        for s in train.TRAIN:
            panels = []
            for i in batch_ids:
                if train.base.paused():
                    return
                panels.append(compact(block(field,cat,owned[s],nets[s],s,i)))
            rows,ids = flatten(panels)
            if common is not None and ids!=common:
                raise ValueError("Seeds use different assessment openings")
            common = ids
            if part=="fit":
                models[str(s)] = fit(rows)
            else:
                if training_ids.intersection(ids):
                    raise ValueError("Timing holdout overlaps calibration")
                by_seed[s] = rows,ids
        if part=="fit":
            training_ids = set(common)
            store.freeze(OUT/"models.json",dict(design=train.sha(OUT/"protocol.json"),seeds=models))
    summarize(by_seed,models)


if __name__=="__main__":
    market.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),train.base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        train.register()
        run()
