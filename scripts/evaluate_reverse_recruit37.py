"""Check progressive prefix-reset PPO on independent normal lobbies with no training reset."""
import argparse
from pathlib import Path

import train_reverse_recruit37 as train
import evaluate_native_iql37 as assess

base, order, mix, store, r, c = train.base, train.order, train.mix, train.store, train.r, train.c
OUT=train.OUT/"development"
KEYS=tuple(921735037+64*i for i in range(16))
ROLES=("clone","sibling","winner")


def register():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),training=r.train.sha(train.OUT/"training-protocol.json"),
        keys=KEYS,roles=ROLES,n=512,source_bank=185,final_update=len(train.PLAN),
        statistic="Every role sees the same ordinary full native opening and seven independently drawn recorded "
                  "seats, matched across both trained seeds. No demonstration, original root, inherited hero, "
                  "forced path, or course is used in evaluation. Signed improvement is comparator minus winner-"
                  "trained rank. Paired normal opening intervals include all roots. Combine the two seed contrasts "
                  "within the same simulated opening before bootstrap. Includes true first/top4/eighth, paid/free "
                  "upgrade, used higher-tier purchased entity and game-native action cap. Use all training-protocol "
                  "entrance requirements unchanged. Protected-source confirmation is a different examination."))


def engineering():
    field,cat,_,_=order.study.inputs()
    for s in train.KEYS:
        dest=OUT/str(s)/"engineering.json"
        if dest.exists(): continue
        model,opt=train.initial(cat,s)
        native_key=train.KEYS[s]+2
        ordinary=base.play(order.study.engine,field,model,native_key,32,True,s)[0]
        reports={}
        arms={}
        last_batch=None
        for role in train.ROLES:
            rows,cost,batch=train.play(field,model,s,0,role,True,key=native_key)
            if any({k:v for k,v in row.items() if k!="start"}!=ref for row,ref in zip(rows[16:],ordinary[16:],strict=True)):
                raise ValueError("Normal lanes changed while separately resetting course lanes")
            guided=batch["lane"]<16
            earliest=batch["turn"][guided].min().item()
            if earliest!=11 or int(guided.sum())==0: raise ValueError("Wrong earliest effective course decision")
            for h,g in enumerate(rows[:16]):
                expected=batch["action"][batch["lane"]==h].tolist()
                accepted=iter(g["actions"])
                if g["start"]["original_actions_excluded"]<=0 or any(a not in accepted for a in expected):
                    raise ValueError("Optimized action missing from the actual post-reset trajectory")
            arms[role]=[rows]
            reports[role]=dict(physical=cost,actual_after_reset_decisions=int(guided.sum()),earliest=int(earliest))
            last_batch=batch
        base.source_parity(arms)
        for a,b in zip(arms["winner"][0][:16],arms["sibling"][0][:16],strict=True):
            if a["start"]["pair"]!=b["start"]["pair"] or a["start"]["future"]!=b["start"]["future"]:
                raise ValueError("Unmatched original lobby or indexed future")
        store.freeze(dest,dict(ordinary_lanes_reproduced_per_arm=16,by_arm=reports,
            fixed_budget_update=train.update(model,opt,last_batch,native_key),original_outcomes_used_as_action_labels=0))


def run():
    if (OUT/"results.json").exists(): return
    weights=mix.read(train.OUT/"locked.json")
    if weights!={f"{s}/{role}":mix.read(train.receipt(s,role,len(train.PLAN)))["checkpoint"] for s in train.KEYS for role in train.ROLES}:
        raise ValueError("Fixed curriculum endpoints are incomplete")
    store.freeze(OUT/"lock.json",dict(weights=weights,protocol=r.train.sha(OUT/"protocol.json")))
    field,cat,_,_=order.study.inputs()
    runs,absolute,paired,gates={}, {}, {}, {}
    diffs={x:[] for x in ROLES[:-1]}
    for s in train.KEYS:
        for role in ROLES:
            model=train.initial(cat,s)[0] if role=="clone" else train.restore(cat,s,role,len(train.PLAN))[0]
            blocks=runs[s,role]=[]
            for k in KEYS:
                if base.paused(): return
                path=train.RUN/"development"/str(s)/role/f"{k}.json.gz"
                dest=OUT/str(s)/role/f"{k}.json"
                if not dest.exists():
                    with assess.pay.track_deployments(cat) as units,assess.assess.count_native_caps() as caps:
                        rows,cost,_=base.play(order.study.engine,field,model,k,32,False,s)
                    for g,u,cap in zip(rows,units,caps,strict=True): g.update(acquisitions=list(u.values()),cap_closes=cap)
                    digest=c.gzip_write(path,dict(rows=rows,cost=cost))
                    store.freeze(dest,dict(path=str(path),sha256=digest,count=len(rows),cost=cost))
                ref=mix.read(dest)
                r.train.old.expect_sha(Path(ref["path"]),ref["sha256"])
                blocks.append(c.read_gz(path)["rows"])
            if len({g["native_seed"] for g in sum(blocks,[])})!=512: raise ValueError("Missing ordinary cohort")
            absolute[f"{s}/{role}"]=assess.summarize(blocks)
        new=absolute[f"{s}/winner"]
        clone=absolute[f"{s}/clone"]
        ok=(new["first"]>=1 and new["paid_games"]>=32 and new.get("paid_then_higher_tier_fielded",0)>=16 and
            (new["top4"]-clone["top4"])/512>=-.02 and (new["eighth"]-clone["eighth"])/512<=.02)
        for other in ROLES[:-1]:
            d=r.compare.compare(runs[s,"winner"],runs[s,other],False)
            diffs[other].append(d)
            paired[f"{s}/winner-vs-{other}"]=r.compare.interval(d)
            ok &= d[:,0].mean()>0 and new["first"]>=absolute[f"{s}/{other}"]["first"]
        gates[str(s)]=bool(ok)
    base.source_parity(runs)
    equal={k:r.compare.interval(train.np.mean(v,axis=0)) for k,v in diffs.items()}
    gates["joint"]=bool(equal["clone"]["estimate"][0]>=.20 and equal["sibling"]["estimate"][0]>=.10
        and all(v["interval"][0][0]>0 for v in equal.values()))
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,equal=equal,gates=gates,
        qualifies=all(gates.values()),validation_sources=0,sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","run"))
    mode=cli.parse_args().mode
    train.torch.set_num_threads(1)
    register()
    if mode!="register":
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            engineering()
            if mode=="run": run()
