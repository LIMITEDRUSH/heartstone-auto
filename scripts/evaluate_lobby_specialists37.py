"""Evaluate both final midgame specialists and the matched routing control in ordinary native games."""
import argparse
from pathlib import Path

import train_lobby_specialists37 as training

r,store,mix,np=training.r,training.store,training.mix,training.np
OUT=training.OUT/"development"
KEYS=tuple(1349735037+64*i for i in range(32))
ROLES=("warm","coin","tribe")


def register():
    store.freeze(OUT/"execution-protocol.json",dict(code=r.train.sha(Path(__file__)),
        initial_protocol=r.train.sha(OUT/"protocol.json"),training_inputs=r.train.sha(training.INPUTS),
        training=r.train.sha(training.OUT/"protocol.json"),
        roles=ROLES,keys=KEYS,roots=1024,bootstrap_seed=137441,multiplicity="Two prespecified paired rank contrasts, "
        "97.5% intervals each. Both seed models share each opening, so average the two paired differences within root "
        "before resampling. Dragon and other strata reported descriptively, kept in original proportions. Independent "
        "policy coin fixed per normal opening in the capacity-matched sham; all comparisons use real final ranks."))


def interval(delta):
    rng=np.random.default_rng(137441)
    boot=np.concatenate([delta[rng.integers(len(delta),size=(250,len(delta)))].mean(1) for _ in range(80)])
    return dict(mean=float(delta.mean()),ci=np.quantile(boot,[.0125,.9875]).tolist())


def summarize(rows):
    stats=training.exam.assess.summarize([rows])
    stats["same_entity_higher_tier"]=sum(any(
        e["board"] and e["board"][1]<=e["paid"]["turn"]+1 and e["printed"]>e["paid"]["tier"]
        for e in g["acquisitions"]) for g in rows)
    stats["midgame_decisions"]=sum(g["controlled_actions"] for g in rows)
    return stats


def evaluate():
    if (OUT/"results.json").exists():return
    locked=mix.read(training.OUT/"locked.json")
    if locked!={f"{s}/{role}":mix.read(training.index(s,role,training.END))["checkpoint"]
               for s in training.KEYS for role in training.ROLES}:
        raise ValueError("Endpoint differs from the frozen training schedule")
    store.freeze(OUT/"lock.json",dict(weights=locked,design=r.train.sha(OUT/"execution-protocol.json"),inputs=r.train.sha(training.INPUTS)))
    field,cat,_,_=training.order.study.inputs()
    panels={}
    for s in training.KEYS:
        for role in ROLES:
            model,head,_=training.restore(cat,s,"tribe" if role=="warm" else role,0 if role=="warm" else training.END)
            blocks=panels[s,role]=[]
            for key in KEYS:
                if training.base.paused():return
                idx=OUT/str(s)/role/f"{key}.json"
                if not idx.exists():
                    rows,cost,_=training.play(field,cat,model,head,"tribe" if role=="warm" else role,key,s,False)
                    tape=training.RUN/"development"/str(s)/role/f"{key}.json.gz"
                    sha=training.c.gzip_write(tape,dict(rows=rows,cost=cost))
                    store.freeze(idx,dict(path=str(tape),sha256=sha,cost=cost))
                ref=mix.read(idx)
                tape=Path(ref["path"])
                training.fit.offline.checked(tape,ref["sha256"])
                blocks.append(training.c.read_gz(tape)["rows"])
    training.base.source_parity(panels)
    absolute,paired,strata,gates={},{},{},{}
    contrasts={k:[] for k in ROLES[:2]}
    identity=None
    for s in training.KEYS:
        ranks={}
        for role in ROLES:
            rows=sum(panels[s,role],[])
            ids=[(g["native_seed"],g["dragon"]) for g in rows]
            if len(set(i for i,_ in ids))!=1024 or (identity is not None and identity!=ids):
                raise ValueError("Root or visible tribe mismatched across policies")
            identity=ids
            label=f"{s}/{role}"
            absolute[label]=summarize(rows)
            strata[label]={"dragon" if flag else "other":summarize([g for g in rows if g["dragon"]==flag])
                          for flag in (False,True)}
            ranks[role]=np.array([g["placement"] for g in rows])
        new=absolute[f"{s}/tribe"]
        warm=absolute[f"{s}/warm"]
        coin=absolute[f"{s}/coin"]
        gate=gates[str(s)]=dict(first=new["first"]>=max(1,warm["first"],coin["first"]),
            paid=new["paid_games"]>=64,higher=new["same_entity_higher_tier"]>=24,
            top4=new["top4"]>=warm["top4"]-.02*1024,eighth=new["eighth"]<=warm["eighth"]+.02*1024)
        for role in ROLES[:2]:
            gain=ranks[role]-ranks["tribe"]
            contrasts[role].append(gain)
            paired[f"{s}/vs-{role}"]=dict(rank=interval(gain),
                all_metrics=r.compare.interval(r.compare.compare(panels[s,"tribe"],panels[s,role],False)))
            gate["better_than_"+role]=bool(gain.mean()>0)
    equal={k:interval(np.mean(v,axis=0)) for k,v in contrasts.items()}
    qualifies=all(all(v.values()) for v in gates.values()) and all(
        v["mean"]>=(.15 if k=="warm" else .10) and v["ci"][0]>0 for k,v in equal.items())
    store.freeze(OUT/"results.json",dict(absolute=absolute,by_public_lobby=strata,paired=paired,equal=equal,
        checks=gates,qualifies=qualifies,sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    training.torch.set_num_threads(1)
    register()
    if mode=="run":
        with mix.research.run_lock(OUT),training.base.p.replay.recover.deferred_opponent_discover(),training.order.native_support():
            evaluate()
