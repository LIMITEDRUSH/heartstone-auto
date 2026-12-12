"""Train matched ordinary traders with concentrated or exactly marginal-matched rival cohorts."""
import argparse
import hashlib
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import qualify_source_cohort_market37 as cohorts
import train_routed_market37 as routed

market, base, mix, torch, np = routed.market, routed.base, routed.mix, routed.torch, routed.np
store, c, sha = routed.store, routed.c, market.r.train.sha
OUT, RUN = cohorts.OUT/"learning", cohorts.RUN/"learning"
TRAIN = {19001:1989735037,29003:1999735037}
DEV = {name:tuple(key+64*i for i in range(32)) for name,key in (("normal",2009735037),("regrouped",2019735037))}
ROLES, END = cohorts.MODES, 512


def regroup(raw):
    ordered = sorted(raw["source_games"],key=lambda s:hashlib.sha256(("market-cohort-development-1/"+s).encode()).digest())
    return [ordered[i:i+5] for i in range(0,len(ordered),5)]


def register(raw):
    q = mix.read(cohorts.OUT/"results.json")
    if not q["qualifies"]: raise ValueError("Concentrated field did not meet prospective entry")
    original, test = cohorts.source_groups(raw),regroup(raw)
    if {frozenset(g) for g in original}&{frozenset(g) for g in test}: raise ValueError("Repeated exact source cohort")
    store.freeze(OUT/"protocol.json",dict(driver=sha(Path(__file__)),sampler=sha(Path(cohorts.__file__)),
        optimizer=sha(Path(routed.__file__)),qualification=sha(cohorts.OUT/"results.json"),earlier=sha(routed.OUT/"development/results.json"),
        seed=TRAIN,updates=END,dev=DEV,groups=original,new_groups=test,market=sha(market.OUT/"protocol.json"),
        native=market.order.study.repair.NEW,bank=sha(c.direct.pilot.DATA/"banks/train.json"),
        hypothesis="At identical pre-survival roster marginals, concentrated groups shifted warm rank by +1.028/+0.998 worse, and both first and eighth became more common than with the same rows shuffled. This supplies naturally different terminal credit at full strength. Test practice on coherent lobbies vs matched marginal practice. Earlier six-group mixed/native-script and temporal within-seat strength-correlation studies changed other factors and used different policies. Recent original-field PPO on this same investor/trader did not improve both seeds.",
        training="Each seed and arm begins with its own mature 1536 trader inside the same full-native investor, prompt and revisit policy. Matched identical optimizer reset, same eligible public market actions, fresh 32 cold openings per update, same normal-start seeds and actor-noise keys across arms within seed. Odd updates original seven-seat mixed 185-source field for both. Even updates cohort vs shuffled; whole true roster multiset equal per seat/turn before survival. No group IDs or opponents' hidden zones given to the actor or critic. All 512 updates per arm, full terminal, original warm first-premium rank utility. Original PPO recipe inherited from routed-market-ppo-v1, 1024 draws per update, save distinct count, late and postpayment draws, all placements and debited games. No added fees, entitlements or labels and no reward for crowding or source-group survival.",
        evaluation="Lock both seeds and both arms before 1024 fresh ordinary original-bank openings per seed/policy and another 1024 independent keys using new 37x5 group composition from the SAME 185 sources. Under each regime compare trained cohort with same-seed warm and equal-budget shuffled. Grouped test uses the concentrated schedule. Positive rank point in each seed and each contrast. BOTH fields must show equal gain >=.08 vs warm and >=.05 vs matched shuffle, with positive 98.75% lower for each of four contrasts. Bootstrap matched roots on original field and 32 whole schedules on regrouped, carrying both training seeds together. Each field and seed >=1 first and >=warm first, top4 and eighth protection 2pp vs warm, >=32 actual paid and >=16 same higher-tier entities timely fielded. Publish raw ranks, first/top4/eighth and debit/operations; development success requires independent subsequent timing, both original parents and normally configured 40-source transfer before any final look. Stop this recipe at fixed endpoint even if only regrouped improves."))


@contextmanager
def field_for(full, layout, role):
    if role=="normal":
        yield full
    else:
        with patch.object(mix.games,"SourceSeats",partial(cohorts.CohortSeats,layout=layout,mode=role)):
            yield layout.bank,layout.ids


def index(s,role,i): return OUT/str(s)/role/f"update-{i:03}.json"


def restore(cat,s,role,i):
    model = market.order.study.restore(cat,"ordinary",s,1536)[0].eval()
    net = routed.Trader(model,"whole").eval()
    opt = torch.optim.AdamW(net.learner.parameters(),lr=.00012,weight_decay=.0002)
    if i:
        ref = mix.read(index(s,role,i))["checkpoint"]
        path = Path(ref["path"])
        market.fit.offline.checked(path,ref["sha256"])
        state = torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["role"],state["i"],state["next_key"],state["design"])!=(s,role,i,TRAIN[s]+128*(i+1),sha(OUT/"protocol.json")):
            raise ValueError("Wrong grouped practice recovery")
        net.learner.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
    return net,opt


def engineering(full,layout,cat,actors,s):
    dst = OUT/str(s)/"engineering.json"
    if dst.exists(): return
    checks = {}
    for role in ROLES:
        key = cohorts.KEYS[0]
        net,opt = restore(cat,s,role,0)
        ref = mix.read(cohorts.OUT/str(s)/role/f"{key}.json")
        expected = market.archive(Path(ref["path"]),ref["sha256"])
        with field_for(full,layout,role) as field:
            rows,_ = market.play(field,cat,actors,net,"early1536",s,key)
            if any(any(g[k]!=e[k] for k in ("native_seed","actions","first_fee","acquisitions","sources","placement")) for g,e in zip(rows,expected,strict=True)):
                raise ValueError("Untrained policy failed to reproduce the qualified lineup field")
            sampled,cost,data = routed.collect(field,actors,net,s,TRAIN[s])
            metrics = routed.update(net,opt,data,TRAIN[s])
            if not metrics["gradient"]>0 or any(not g["sources"] for g in sampled):
                raise ValueError("No real terminal gradient or opponent provenance")
        checks[role] = dict(reference=ref["sha256"],parity=len(rows),discarded_step=metrics,cost=cost)
    store.freeze(dst,checks)


def train(mode,full,cat,raw):
    layout = cohorts.Field(full,cohorts.source_groups(raw))
    actors = {s:market.mid.actors(cat,s) for s in TRAIN}
    for s in TRAIN:
        if base.paused(): return
        engineering(full,layout,cat,actors[s],s)
    if mode=="engineering" or (OUT/"locked.json").exists(): return
    nets = {}
    for i in range(1,END+1):
        for s in TRAIN:
            for role in ROLES:
                if base.paused(): return
                dst = index(s,role,i)
                if dst.exists(): continue
                if (s,role) not in nets: nets[s,role] = restore(cat,s,role,i-1)
                net,opt = nets[s,role]
                key = TRAIN[s]+128*i
                schedule = role if i%2==0 else "normal"
                with field_for(full,layout,schedule) as field:
                    rows,cost,data = routed.collect(field,actors[s],net,s,key)
                metrics = routed.update(net,opt,data,key)
                if schedule=="cohort" and any(len({e[2] for e in g["sources"]})>5 for g in rows):
                    raise ValueError("A concentrated lobby used other sources")
                tape = RUN/str(s)/role/f"update-{i:03}.json.gz"
                digest = c.gzip_write(tape,rows)
                path = tape.with_suffix("").with_suffix(".pt")
                store.durable(path,lambda fd:torch.save(dict(s=s,role=role,i=i,next_key=key+128,design=sha(OUT/"protocol.json"),
                    weights=net.learner.state_dict(),optimizer=opt.state_dict()),fd))
                store.freeze(dst,dict(s=s,role=role,i=i,key=key,schedule=schedule,cost=cost,metrics=metrics,
                    ranks=Counter(g["placement"] for g in rows),wallet_paid=sum(bool(g["first_fee"]) for g in rows),
                    trace=dict(path=str(tape),sha256=digest),checkpoint=dict(path=str(path),sha256=sha(path))))
                print(i,s,role,schedule,metrics["available"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}/{k}":mix.read(index(s,k,END))["checkpoint"] for s in TRAIN for k in ROLES})


def assess(full,cat,raw):
    out = OUT/"development"
    if (out/"results.json").exists(): return
    weights = {f"{s}/{k}":mix.read(index(s,k,END))["checkpoint"] for s in TRAIN for k in ROLES}
    if weights!=mix.read(OUT/"locked.json"): raise ValueError("Cohort endpoints changed")
    store.freeze(out/"lock.json",dict(weights=weights,keys=DEV,design=sha(OUT/"protocol.json")))
    layout = cohorts.Field(full,regroup(raw))
    report, passed, cost = {},True,Counter()
    for scenario,keys in DEV.items():
        absolute, paired, guards = {},{},{}
        delta = {k:[] for k in ("warm","shuffled")}
        common = None
        def interval(d):
            rng = np.random.default_rng(19823719)
            samples = np.concatenate([d[rng.integers(len(d),size=(200,len(d)))].mean(1) for _ in range(100)])
            return dict(mean=float(d.mean()),ci=np.quantile(samples,[.025/4,1-.025/4]).tolist())
        for s in TRAIN:
            actors = market.mid.actors(cat,s)
            panels = {k:[] for k in ("warm",*ROLES)}
            for role in panels:
                net = market.order.study.restore(cat,"ordinary",s,1536)[0].eval() if role=="warm" else restore(cat,s,role,END)[0]
                for key in keys:
                    if base.paused(): return
                    dst = out/scenario/str(s)/role/f"{key}.json"
                    if not dst.exists():
                        with field_for(full,layout,"normal" if scenario=="normal" else "cohort") as field:
                            rows,used = market.play(field,cat,actors,net,"early1536",s,key)
                        path = RUN/"development"/scenario/str(s)/role/f"{key}.json.gz"
                        digest = c.gzip_write(path,rows)
                        store.freeze(dst,dict(key=key,path=str(path),sha256=digest,cost=used))
                    ref = mix.read(dst)
                    if ref["key"]!=key: raise ValueError("Wrong opening receipt")
                    panels[role].append(market.archive(Path(ref["path"]),ref["sha256"]))
                    cost.update(ref["cost"])
            base.source_parity(panels)
            ranks = {}
            for k,batches in panels.items():
                games = sum(batches,[])
                ids = [g["native_seed"] for g in games]
                if len(set(ids))!=1024 or common is not None and common!=ids: raise ValueError("Wrong paired roots")
                common = ids
                stats = market.exam.assess.summarize(batches)
                stats["wallet_paid"] = sum(bool(g["first_fee"]) for g in games)
                absolute[f"{s}/{k}"] = stats
                ranks[k] = np.array([g["placement"] for g in games])
            for k in delta:
                d = ranks[k]-ranks["cohort"]
                if scenario=="regrouped": d = d.reshape(-1,32).mean(1)
                delta[k].append(d)
                paired[f"{s}/{k}"] = interval(d)
            a,w = (absolute[f"{s}/{k}"] for k in ("cohort","warm"))
            guards[s] = dict(first=a["first"]>=max(1,w["first"]),top4=a["top4"]>=w["top4"]-.02*1024,
                eighth=a["eighth"]<=w["eighth"]+.02*1024,fee=a["wallet_paid"]>=32,operation=a["paid_then_higher_tier_fielded"]>=16)
        equal = {k:interval(np.mean(v,axis=0)) for k,v in delta.items()}
        ok = all(all(v.values()) for v in guards.values()) and all(v["mean"]>=(.08 if k=="warm" else .05)
             and v["ci"][0]>0 and all(d.mean()>0 for d in delta[k]) for k,v in equal.items())
        report[scenario] = dict(qualifies=bool(ok),absolute=absolute,paired=paired,equal=equal,guards=guards)
        passed = passed and ok
    store.freeze(out/"results.json",dict(by_field=report,qualifies=bool(passed),cost=cost,sealed_sources=0))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","engineering","train","assess"))
    mode = cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT),market.order.native_support(),base.p.replay.recover.deferred_opponent_discover():
        full,cat,_,raw = market.order.study.inputs()
        register(raw)
        if mode=="assess": assess(full,cat,raw)
        elif mode!="register": train(mode,full,cat,raw)
