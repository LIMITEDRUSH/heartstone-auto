"""Learn when to reserve a working board slot for multi-card Battlecry cycles."""
import argparse
from collections import Counter
from pathlib import Path
import time

import hand_cycle_policy37 as cycle
import train_economic_stages37 as study
import evaluate_operating_donor37 as metrics

mix, c, np, store = study.mix, study.c, study.np, study.store
OUT = mix.research.OUT / "hand-cycle-v1"
KEYS = {19001: 641_000_000, 29003: 652_000_000}
CHECK = (12, 36, 84)


def experts(catalog, raw):
    prior=study.donor.war.Composition(catalog,raw)
    w=mix.read(study.donor.ANCHOR)["weights"]
    timing=mix.read(study.opening.OUT/"training-source-timing.json")["median_first_observed_turn"]
    return {s:study.opening.econ.Economy(prior,w,timing,mix.read(study.opening.OUT/str(s)/"gen-024.json")["params"])
            for s in KEYS}


def run(engine,field,net,expert,roles,key,count,**policy):
    actor=cycle.Policy(expert,roles,count,**policy)
    _,_,rows=mix.games.rollout(engine,field[0],net,key,count,actor,trace=True,source_order=field[1])
    for i,r in enumerate(rows):
        if actor.paid[i]!=any(u["price"]>0 for u in r["upgrades"]):
            raise ValueError("Payment tracking differs from accepted positive-fee actions")
        r["hand_cycle"]=dict(counts=dict(actor.counts[i]),mode=int(actor.mode[i]),root=actor.roots.get(i))
    return rows


def collect(engine,field,net,expert,roles,key,count):
    arms=[run(engine,field,net,expert,roles,key,count,fixed=i) for i in range(3)]
    result=[]
    for games in zip(*arms,strict=True):
        ref=games[0]
        root=ref["hand_cycle"]["root"]
        if (len({r["native_seed"] for r in games})!=1 or not all(r["sources"] for r in games)
                or any(r["hand_cycle"]["root"]!=root for r in games)):
            raise ValueError("First operating opportunity changed across arms")
        if root is None:
            if any(r["placement"]!=ref["placement"] or r["actions"]!=ref["actions"] for r in games):
                raise ValueError("Unequal behavior without an eligible opportunity")
        else:
            cut=root["decision"]
            if ref["actions"][cut]!=cycle.L.A_END or not any(u["price"]>0 and u["decision"]<cut for u in ref["upgrades"]):
                raise ValueError("Wrong end-of-recruit or actual payment trigger")
            for r in games[1:]:
                if r["actions"][:cut]!=ref["actions"][:cut] or r["actions"][cut]!=cycle.L.A_SELL+root["weakest"]:
                    raise ValueError("Intervention differed before the first prespecified move")
        result.append(dict(native=ref["native_seed"],root=root,ranks=[r["placement"] for r in games],games=list(games)))
    return result


def fit(folder,level):
    fitrows,held=[],[]
    for i in range(1,level+1):
        data=c.read_gz(folder/f"block-{i:03d}.json.gz")
        dest=held if data["partition"]=="held" else fitrows
        dest.extend(dict(x=row["root"]["x"],ranks=row["ranks"]) for row in data["cases"] if row["root"] is not None)
    if len(fitrows)<16 or not held:
        return dict(model=None,fit_roots=len(fitrows),held_roots=len(held),eligible_models=0)
    model=cycle.stages.fit_stage(fitrows)
    ranks=np.array([r["ranks"] for r in held])
    modes=cycle.stages.predict(model,np.array([r["x"] for r in held]))
    chosen=ranks[np.arange(len(modes)),modes]
    return dict(model=model,fit_roots=len(fitrows),held_roots=len(held),
                held_modes=np.bincount(modes,minlength=3).tolist(),held_ranks=ranks.mean(0).tolist(),
                held_vs_end=float((ranks[:,0]-chosen).mean()),
                held_vs_fit_constant=float((ranks[:,model["constant_option"]]-chosen).mean()))


def evaluate(engine,field,net,expert,roles,s,level,model):
    dest=OUT/"dev"/f"{level}-{s}"
    if (dest/"metrics.json").exists():
        return True
    records=[]
    for k in mix.DEV_BLOCKS:
        if (mix.research.RUN/"pause.requested").exists():
            return False
        path=dest/f"{k}.json.gz"
        if not path.exists():
            c.gzip_write(path,run(engine,field,net,expert,roles,k,32,fitted=model))
        records.extend(c.read_gz(path))
    stats=study.donor.dev.score(records)
    refs={f"parent-{j}":mix.OUT/"dev"/f"parent-{j}" for j in KEYS}
    refs.update(donor=study.donor.INITIAL,economic=study.opening.OUT/"dev"/f"24-{s}")
    stats["vs_parent"]={}
    for name,root in refs.items():
        other=sum((c.read_gz(root/f"{k}.json.gz") for k in mix.DEV_BLOCKS),[])
        delta=metrics.interval(metrics.compare([records],[other],False))
        stats["vs_parent"][name]=dict(gain=delta["estimate"][0],fixed_bank_95=delta["interval"][0],all_metrics=delta)
    tally=Counter()
    for r in records:
        tally.update(r["hand_cycle"]["counts"])
    stats["cycle_events"]=dict(tally)
    stats["first_opportunity_modes"]=dict(Counter(r["hand_cycle"]["mode"] for r in records))
    store.freeze(dest/"metrics.json",stats)
    return True


def main(smoke):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        study.donor.torch.set_num_threads(1)
        study.donor.torch.cuda.set_per_process_memory_fraction(.22)
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw)
        h=mix.read(study.donor.HEAD)
        study.train.old.expect_sha(Path(h["path"]),h["sha256"])
        net=c.load_policy(h["path"],"cuda")
        scorers=experts(catalog,raw)
        roles=cycle.CardRoles(catalog)
        data=mix.research.OUT/"recruit-growth-v1"
        tapes=sum((c.read_gz(f) for f in sorted(data.glob("native-*.json.gz"))),[])
        exposed={r["native"] for r in tapes for e in r["ends"] if 7<=e["turn"]<=13 and e["paid_before"]>0
                 and e["ordinary"] and e["units"]==7 and e["hand_count"]>=3 and roles.battlecry[e["hand"]].any()}
        if len(exposed)<40:
            raise ValueError("Insufficient distinct native normal openings with a full board and stranded Battlecry")
        store.freeze(OUT/"protocol.json",dict(code={p.name:study.train.sha(p) for p in [
            Path(__file__),Path(cycle.__file__),Path(cycle.stages.__file__),Path(mix.games.__file__)]},
            source_measure=study.train.sha(data/"results.json"),source_fit_games=len(tapes),distinct_visible_battlecry_lobbies=len(exposed),
            bank=ref["replay_banks"]["warmstart"],groups=groups,native=engine.build_info()["source_hash"],
            head=h,composition=study.train.sha(study.donor.ANCHOR),
            economic={s:study.train.sha(study.opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            timing=study.train.sha(study.opening.OUT/"training-source-timing.json"),original_parents={s:d for s,(_,d) in parents.items()},
            seeds=KEYS,checkpoints=CHECK,normal_starts_per_block=32,candidates=cycle.LIMITS,
            routes="At the first actual economic-policy end on turn >=7 after voluntary payment, with seven units, >=3 visible held items, a unique unlocked Battlecry minion and a legal sale, choose a route for the remainder of this lobby. Mode 0 keeps the economic policy. Mode 1 opens one slot at an eligible turn-end by selling a low-value legal board slot and playing a held Battlecry. Mode 3 can recycle the newly seen slot up to two more times using a second Battlecry or stronger final body. Every eligible later round can run the selected budget once. Regular buys, upgrades, prompts and moves otherwise use the same original economic scorer. Price, mask, opponents and reward unchanged.",
            identification="All three full-game arms share the entire action prefix through the trigger. Eligibility independent of future rank; nonenrolled normal starts included, no-op must match to terminal. Learn conditional policy from raw rank differences at this multi-turn-route level only, including failed, cancelled and neutral trades. Every fifth block held for training diagnostics. No single-sale or upgrade preference labels.",
            comparison="Normal 192-hall training-bank development at all planned checkpoints, versus own economic initial, both original parents, donor. Only assess 40 development sources if both candidates make actual post-payment deployments, each improves over own economic initial and own original parent, average own-parent placement gain >=.10. Rank/first/top4/eighth and actual economic transfer. No sealed source."))
        if smoke:
            if (OUT/"native-smoke.json").exists():
                return
            tests=collect(engine,fields[0],net,scorers[19001],roles,637_013_520,12)
            counts=Counter()
            for root in tests:
                counts.update(root["games"][2]["hand_cycle"]["counts"])
            k=mix.DEV_BLOCKS[0]
            no_op=run(engine,fields[0],net,scorers[19001],roles,k,32,fixed=0)
            prior=c.read_gz(study.opening.OUT/"dev/24-19001"/f"{k}.json.gz")
            if (not counts["cycled_sale"] or not counts["deployment_seen"]
                    or any(a["actions"]!=b["actions"] or a["placement"]!=b["placement"] for a,b in zip(no_op,prior,strict=True))):
                raise ValueError("Missing a genuine recycled deploy or economic-policy parity")
            store.freeze(OUT/"native-smoke.json",dict(protocol=study.train.sha(OUT/"protocol.json"),
                engineering_terminals=68,exact_baseline_tapes=32,events=dict(counts),
                reached=sum(r["root"] is not None for r in tests),role="Engineering validation; no performance estimate."))
            return
        if mix.read(OUT/"native-smoke.json")["protocol"]!=study.train.sha(OUT/"protocol.json"):
            raise ValueError("Engineering evidence does not match this route")
        for i in range(1,CHECK[-1]+1):
            for s,key in KEYS.items():
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder=OUT/str(s)
                path=folder/f"block-{i:03d}.json.gz"
                if not path.exists():
                    t=time.monotonic()
                    field=0 if i%2 else 1+(i//2-1)%6
                    cases=collect(engine,fields[field],net,scorers[s],roles,key+1000*i,32)
                    c.gzip_write(path,dict(key=key+1000*i,field=field,partition="held" if i%5==0 else "fit",
                        terminals=96,reached=sum(r["root"] is not None for r in cases),cases=cases,seconds=time.monotonic()-t))
                    print(s,i,"complete terminals",96,"eligible",sum(r["root"] is not None for r in cases),flush=True)
                if i in CHECK:
                    p=folder/f"fit-{i:03d}.json"
                    if not p.exists():
                        store.freeze(p,fit(folder,i))
                    if not evaluate(engine,fields[0],net,scorers[s],roles,s,i,mix.read(p)["model"]):
                        return
        store.freeze(OUT/"completed.json",dict(seeds=KEYS,blocks_per_seed=CHECK[-1]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
