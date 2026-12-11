"""Learn an early investment and subsequent shop policy from paired full-game returns."""
from pathlib import Path
import time

import opening_economy37 as econ

donor, np, mix, OUT = econ.donor, econ.np, econ.mix, econ.OUT
c, train, store = donor.c, donor.train, donor.store
BASE = {19001:911_000_000, 29003:921_000_000}
CHECK = (8,24,72)
DIRECTIONS, HALLS = 8,12


def returns(ranks):
    return -ranks.astype(float)+2.1*(ranks==1)


def update(engine, field, net, prior, anchor, timing, s, g, old):
    key = BASE[s]+g*10000
    rng = np.random.default_rng(key)
    noise = rng.normal(size=(DIRECTIONS,len(econ.NAMES)))
    center = np.asarray(old["params"])
    measured = []
    for sign in (1,-1):
        ws = np.repeat(center+sign*noise*econ.SCALE,HALLS,axis=0)
        rule = econ.Economy(prior,anchor,timing,ws)
        rank,paid,_ = mix.games.rollout(engine,field,net,key,len(ws),rule)
        measured.append((rank,paid))
    (a,pa),(b,pb) = measured
    # The two policies for each direction use the identical normal halls and opponent streams.
    paired = (returns(a)-returns(b)).reshape(DIRECTIONS,HALLS).mean(1)
    grad = (paired[:,None]*noise).mean(0)/2
    m = .9*np.asarray(old["m"])+.1*grad
    v = .99*np.asarray(old["v"])+.01*grad**2
    new = center+.12*econ.SCALE*(m/(1-.9**g))/(np.sqrt(v/(1-.99**g))+1e-8)
    if not np.isfinite(new).all():
        raise ValueError("Nonfinite policy parameter")
    return dict(params=new.tolist(),m=m.tolist(),v=v.tolist(),key=key,generation=g,
                matched_raw_ranks=[a.tolist(),b.tolist()],paid_actions=[pa.tolist(),pb.tolist()],
                paired_utility_difference=paired.tolist(),completed_terminals=2*len(a))


def evaluate(engine, bank, net, prior, anchor, timing, params, folder):
    if (folder/"metrics.json").exists():
        return True
    rows=[]
    rule = econ.Economy(prior,anchor,timing,params)
    for key in mix.DEV_BLOCKS:
        if (mix.research.RUN/"pause.requested").exists():
            return False
        path=folder/f"{key}.json.gz"
        if not path.exists():
            *_,records=mix.games.rollout(engine,bank,net,key,32,rule,trace=True)
            c.gzip_write(path,records)
        rows.extend(c.read_gz(path))
    stats=donor.dev.score(rows)
    refs={f"parent-{j}":mix.OUT/"dev"/f"parent-{j}" for j in BASE}
    refs["donor"]=donor.INITIAL
    if folder.name!="initial":
        refs["initial"]=OUT/"dev/initial"
    stats["vs_parent"]={}
    for label,root in refs.items():
        other=sum((c.read_gz(root/f"{k}.json.gz") for k in mix.DEV_BLOCKS),[])
        if [r["native_seed"] for r in other]!=[r["native_seed"] for r in rows]:
            raise ValueError("Not the same normal native evaluation halls")
        diff=np.array([x["placement"]-y["placement"] for x,y in zip(other,rows,strict=True)])
        ci=np.quantile(np.random.default_rng(91112331).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
        stats["vs_parent"][label]=dict(gain=float(diff.mean()),fixed_bank_95=ci.tolist())
    stats["turn_end_tier_histogram"]={}
    for t in range(2,13):
        tiers=[e["tier"] for r in rows for e in r["end_turn"] if e["turn"]==t]
        stats["turn_end_tier_histogram"][t]=np.bincount(tiers,minlength=7)[1:].tolist()
    store.freeze(folder/"metrics.json",stats)
    print(folder.name,"normal rank",stats["rank"],"first",stats["first"],"paid",stats["paid_games"],flush=True)
    return True


def main(smoke):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        donor.torch.set_num_threads(2)
        donor.torch.cuda.set_per_process_memory_fraction(.22)
        engine,bank,catalog,parents,ref=train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,groups=mix.fields(bank,raw)
        prior=donor.war.Composition(catalog,raw)
        head=mix.read(donor.HEAD)
        train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda")
        anchor=mix.read(donor.ANCHOR)["weights"]
        source_file=OUT/"training-source-timing.json"
        if not source_file.exists():
            store.freeze(source_file,econ.training_examples())
        timing=mix.read(source_file)["median_first_observed_turn"]
        store.freeze(OUT/"protocol.json",dict(train_seeds=BASE,checkpoints=CHECK,head=head,
            composition=train.sha(donor.ANCHOR),timing=train.sha(source_file),native=engine.build_info()["source_hash"],
            train_bank=ref["replay_banks"]["warmstart"],groups=groups,parents={s:h for s,(_,h) in parents.items()},
            code={p.name:train.sha(p) for p in [Path(__file__),Path(econ.__file__),Path(donor.war.__file__),Path(mix.games.__file__)]},
            parameters=econ.NAMES,initial=econ.CENTER.tolist(),scale=econ.SCALE.tolist(),
            investment="Trainable positive-cost logit margin vs strongest legal alternative, conditioned on tier, turn relative to recorded median, reserve, HP, board power and offers. No action masked or forced. Free/passive upgrades use the existing engine and donor. Historical prices and optimal actions unknown.",
            operations="Jointly adapt high-tier shop selection, recurring and historically frequent cards, spells, selling for stronger offers, refreshing outdated shops and deploying held minions. Only public information at inference. No trajectory or recording accessed at deployment.",
            fit="8 antithetic model perturbation pairs, 12 common native starts per direction, rotate whole and six source groups, utility -rank + 2.1*first. Adam update on paired utility differences. Zero paid or tier rewards. Sources of timing are the original 129 training-only recordings; no use of historic internal dev/test.",
            dev="Evaluate timing initialization separately, then each learned seed on the same 192 normal training-bank halls against both parents, donor and initialization. 40-source comparison only if both show paid, improve vs own parent, and mean gain >=.10. Initialization and training are separately attributed. Existing formal gates unchanged."))
        if smoke:
            if (OUT/"native-smoke.json").exists():
                return
            *_,rows=mix.games.rollout(engine,bank,net,904_010_000,12,
                econ.Economy(prior,anchor,timing,econ.CENTER),trace=True)
            rawpaid=sum(any(u["price"]>0 and u["turn"]<=5 for u in r["upgrades"]) for r in rows)
            if not rawpaid or not all(1<=r["placement"]<=8 for r in rows):
                raise ValueError("Training policy failed to reach an early paid branch")
            store.freeze(OUT/"native-smoke.json",dict(normal_lobbies=len(rows),early_positive_cost_games=rawpaid,
                rows=rows,role="Engineering smoke of learned-policy initialization; no qualification or independent evidence."))
            return
        if not evaluate(engine,bank,net,prior,anchor,timing,econ.CENTER,OUT/"dev/initial"):
            return
        for g in range(1,CHECK[-1]+1):
            for s in BASE:
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder=OUT/str(s)
                path=folder/f"gen-{g:03d}.json"
                if not path.exists():
                    z=np.zeros_like(econ.CENTER).tolist()
                    prev=mix.read(folder/f"gen-{g-1:03d}.json") if g>1 else dict(params=econ.CENTER.tolist(),m=z,v=z)
                    i=0 if g%2 else 1+(g//2-1)%6
                    start=time.monotonic()
                    state=update(engine,pools[i][0],net,prior,anchor,timing,s,g,prev)
                    store.freeze(path,dict(**state,field=i,seconds=time.monotonic()-start))
                    print(s,g,"paired training terminals",state["completed_terminals"],flush=True)
                if g in CHECK and not evaluate(engine,bank,net,prior,anchor,timing,
                                                mix.read(path)["params"],OUT/"dev"/f"{g}-{s}"):
                    return
        store.freeze(OUT/"completed.json",dict(training_seeds=list(BASE),generations=CHECK[-1]))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
