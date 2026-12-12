"""Lock the upper policies and compare autonomous round-by-round operation in new native openings."""
import argparse
from collections import Counter
from pathlib import Path

import train_native_option_values37 as training

trial, np, r, store, mix, c = training.trial,training.np,training.r,training.store,training.mix,training.c
check,fit,order,base = trial.check,trial.fit,trial.order,trial.base
OUT = trial.OUT/"development"
ROLES = ("clone",*training.METHODS)


def protocol():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),upper=r.train.sha(trial.OUT/"upper-protocol.json"),
        keys=training.FRESH,roles=ROLES,roots_per_seed=512,source_bank=185,
        statistic="Rank difference control minus candidate; same paired native opening/streams across roles and both "
                  "training seeds; paired intervals resample independent synthetic openings within the fixed source library. "
                  "Compare all three controls with the preregistered gates. On each backward actor's actual visible "
                  "trajectory, count origins with a choice different from the fitted state-blind schedule at that same "
                  "turn, rather than merely a difference after one role has died. Retain all 512 including early deaths. "
                  "Log actual voluntary positive/zero-cost upgrades, highest tier, same-entity operations, raw rank and "
                  "actual learnable option selections. No forced payment, overrides or look-ahead in any role."))


def metrics(blocks,schedule):
    score=check.assess.summarize(blocks)
    rows=sum(blocks,[])
    distinct=0
    counts=Counter()
    linked=Counter()
    for g in rows:
        disagreement=False
        for u in g["option_rounds"]:
            a=u["mode"]
            counts[u["turn"],a]+=1
            owned=u["own_events"]
            linked[a,"rounds"]+=1
            linked[a,"paid"]+=owned[0]>0
            linked[a,"sell_and_buy"]+=bool(owned[1] and owned[2])
            disagreement|=a!=training.predict(schedule[u["turn"]],np.asarray(u["features"]))[0]
        distinct+=disagreement
    for t in range(2,7):
        score[f"reached_tier_{t}"]=sum(any(e["tier"]>=t for e in g["end_turn"]) for g in rows)
    score["schedule_disagreement_origins"]=int(distinct)
    score["higher_tier_fielded"]=sum(any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1
                                          for e in g["acquisitions"]) for g in rows)
    score["choices_by_turn"]={str(t):[counts[t,a] for a in trial.OPTIONS] for t in trial.TURNS}
    score["observed_by_option"]={str(a):{k:linked[a,k] for k in ("rounds","paid","sell_and_buy")} for a in trial.OPTIONS}
    return score


def run():
    if (OUT/"results.json").exists():
        return
    locked=mix.read(trial.OUT/"locked.json")
    expected={str(s):mix.read(trial.OUT/str(s)/"fit-128.json")["weights"] for s in trial.SEEDS}
    if locked!=expected:
        raise ValueError("The selected upper weights are not the two fixed 128-block endpoints")
    store.freeze(OUT/"lock.json",dict(upper=locked,lower=mix.read(fit.OUT/"locked.json"),protocol=r.train.sha(OUT/"protocol.json")))
    field,cat,_,_=order.study.inputs()
    runs,absolute,paired,gates={},{},{},{}
    gains={k:[] for k in ROLES[:-1]}
    for s in trial.SEEDS:
        lower=fit.network(cat,s).eval()
        fit.restore(s,fit.EPOCHS,lower)
        models={}
        for role,ref in locked[str(s)].items():
            p=Path(ref["path"])
            fit.offline.checked(p,ref["sha256"])
            models[role]=training.load_arrays(c.read_gz(p))
        for role in ROLES:
            blocks=runs[s,role]=[]
            def choose(h,t,state):
                return -1 if role=="clone" else training.predict(models[role][t],state)[0]
            for k in training.FRESH:
                if base.paused(): return
                path=trial.RUN/"development"/str(s)/role/f"{k}.json.gz"
                idx=OUT/str(s)/role/f"{k}.json"
                if not idx.exists():
                    with check.payment.track_deployments(cat) as units,check.assess.count_native_caps() as caps:
                        rows,cost=trial.play(field,lower,s,k,choose)
                    for g,u,cap in zip(rows,units,caps,strict=True):
                        g.update(acquisitions=list(u.values()),cap_closes=cap)
                    c.gzip_write(path,dict(rows=rows,cost=cost))
                    store.freeze(idx,dict(key=k,role=role,seed=s,count=len(rows),cost=cost,path=str(path),sha256=r.train.sha(path)))
                ref=mix.read(idx)
                fit.offline.checked(path,ref["sha256"])
                blocks.append(c.read_gz(path)["rows"])
            if len({g["native_seed"] for g in sum(blocks,[])})!=512:
                raise ValueError("Incomplete independent opening set")
            absolute[f"{s}/{role}"]=metrics(blocks,models["schedule"])
        main=absolute[f"{s}/backward"]
        clone=absolute[f"{s}/clone"]
        ok=(main["first"]>=max(1,clone["first"]) and (main["top4"]-clone["top4"])/512>=-.02 and
            (main["eighth"]-clone["eighth"])/512<=.02 and main["paid_games"]>=32 and main["higher_tier_fielded"]>=16
            and main["schedule_disagreement_origins"]>=32)
        for other in ROLES[:-1]:
            d=r.compare.compare(runs[s,"backward"],runs[s,other],False)
            p=paired[f"{s}/backward-vs-{other}"]=r.compare.interval(d)
            gains[other].append(d)
            ok &= p["estimate"][0]>0
        gates[str(s)]=bool(ok)
    base.source_parity(runs)
    equal={name:r.compare.interval(np.mean(arr,axis=0)) for name,arr in gains.items()}
    for other in ("clone","schedule"):
        p=equal[other]
        gates[f"equal_vs_{other}"]=bool(p["estimate"][0]>=.10 and p["interval"][0][0]>0)
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,gates=gates,qualifies=all(gates.values()),
        validation_sources=0,sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    protocol()
    if mode=="run":
        trial.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
