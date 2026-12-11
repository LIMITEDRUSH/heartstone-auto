"""Learn how strongly to pursue whole-warband archetypes from paired complete native games."""
import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
import train_hand_cycle37 as previous
import warband_patterns37 as pattern

study,mix,c,np,store=previous.study,previous.mix,previous.c,previous.np,previous.store
OUT=mix.research.OUT/"warband-patterns-v1"
KEYS={19001:621_700_000,29003:682_700_000}
CHECK=(8,24,64)
DIRECTIONS,HALLS=8,12


def generation(engine,field,net,expert,prior,s,g,old):
    key=KEYS[s]+10000*g
    noise=np.random.default_rng(key).normal(size=(DIRECTIONS,len(pattern.NAMES)))
    p=np.asarray(old["params"])
    ranks=[];paid=[]
    for sign in (1,-1):
        w=np.repeat(p+sign*noise*pattern.SCALE,HALLS,axis=0)
        a,b,_=mix.games.rollout(engine,field,net,key,len(w),pattern.Policy(expert,prior,w))
        ranks.append(a);paid.append(b.tolist())
    paired=(study.opening.returns(ranks[0])-study.opening.returns(ranks[1])).reshape(DIRECTIONS,HALLS).mean(1)
    grad=np.mean(noise*paired[:,None],axis=0)/2
    m=.9*np.asarray(old["m"])+.1*grad
    v=.99*np.asarray(old["v"])+.01*grad**2
    params=p+.16*pattern.SCALE*(m/(1-.9**g))/(np.sqrt(v/(1-.99**g))+1e-8)
    if not np.isfinite(params).all():
        raise ValueError("Nonfinite gradient")
    return dict(key=key,params=params.tolist(),m=m.tolist(),v=v.tolist(),raw_ranks=[a.tolist() for a in ranks],
                paid=paid,terminal_pairs=len(ranks[0]),directions=paired.tolist(),generation=g)


def dev(engine,field,net,expert,prior,s,g,params):
    dest=OUT/"dev"/f"{g}-{s}"
    if (dest/"metrics.json").exists():
        return True
    tests=[];changes=0
    for key in mix.DEV_BLOCKS:
        if (mix.research.RUN/"pause.requested").exists():
            return False
        path=dest/f"{key}.json.gz"
        if not path.exists():
            policy=pattern.Policy(expert,prior,params,record=True)
            *_,rows=mix.games.rollout(engine,field[0],net,key,32,policy,trace=True,source_order=field[1])
            c.gzip_write(path,dict(rows=rows,changed_actions=dict(policy.changes)))
        a=c.read_gz(path)
        tests.append(a["rows"]);changes+=sum(a["changed_actions"].values())
    absolute=mix.dev.score(sum(tests,[]))
    refs={f"parent-{j}":mix.OUT/"dev"/f"parent-{j}" for j in KEYS}
    refs.update(donor=study.donor.INITIAL,economic=study.opening.OUT/"dev"/f"24-{s}")
    comparisons={}
    for label,folder in refs.items():
        controls=[c.read_gz(folder/f"{key}.json.gz") for key in mix.DEV_BLOCKS]
        comparisons[label]=previous.metrics.interval(previous.metrics.compare(tests,controls,False))
    store.freeze(dest/"metrics.json",dict(**absolute,changes_against_economic_at_same_state=changes,paired=comparisons))
    print("normal",s,g,absolute["rank"],comparisons["economic"]["estimate"][0],flush=True)
    return True


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        study.donor.torch.set_num_threads(1)
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw)
        head=mix.read(study.donor.HEAD)
        zeros=np.zeros(len(pattern.NAMES))
        store.freeze(OUT/"protocol.json",dict(keys=KEYS,checkpoints=CHECK,directions=DIRECTIONS,halls=HALLS,
            code={p.name:study.train.sha(p) for p in (Path(__file__),Path(pattern.__file__),Path(mix.games.__file__),
                Path(study.opening.econ.__file__),Path(study.donor.war.__file__))},engine=engine.build_info()["source_hash"],
            bank=ref["replay_banks"]["warmstart"],fields=groups,head=head,composition=study.train.sha(study.donor.ANCHOR),
            timing=study.train.sha(study.opening.OUT/"training-source-timing.json"),
            economic={s:study.train.sha(study.opening.OUT/str(s)/"gen-024.json") for s in parents},
            parents={s:d for s,(_,d) in parents.items()},names=pattern.NAMES,scale=pattern.SCALE.tolist(),initial=zeros.tolist(),
            question="Historical pair affinity improved at least one early donor, but late native boards remain much smaller than recorded compositions. Does accounting for an entire board archetype during purchasing, deploying, selling and when allocating gold yield better terminal choices than the existing pairwise economic policy?",
            source_learning="Use each combat-start row as an unordered set of distinct base identities. Do not concatenate opponents from successive rounds of a recording. Twelve source-balanced multinomial mixture components fitted to T7..14 boards at training sources only. Vocabulary needs three fitting sources; unknown cards neutral. Exclude each fifth source in fixed hash order from pattern fitting; whole held board member prediction vs frequency and pair affinity is a representation check only. Seed-specific fits. No exact human action or next shop inferred.",
            native_learning="Both independent seeds start with zero corrections to their own economic Gen24 model. Actual legal actions, fresh normal openings, seven original recorded seats, no strength discounts. Antithetic parameter perturbations with matched native openings and opponent draws, optimize -rank +2.1 first, same objective as original economic adapter. Each update uses a new stream. Original tier, purchase and board count give no reward. Alternate complete training library and six disjoint subsets. No selected-start curriculum.",
            decision="Check 8/24, reserve 64 only if at 24 each has a true action rewrite and positive warm gain over actual own economic initialization with average >=.05. For 40-source development require positive own economic and own parent gains in each, mean original-parent gain >=.10, voluntary paid and actual changed actions. No final promotion from these comparisons."))
        fits={}
        for s in KEYS:
            path=OUT/str(s)/"mixture.json"
            if not path.exists():
                store.freeze(path,pattern.train_prior(raw,catalog,s))
            fits[s]=pattern.Patterns(mix.read(path),catalog)
        store.freeze(OUT/"prior-identities.json",{s:study.train.sha(OUT/str(s)/"mixture.json") for s in KEYS})
        if mode=="register":
            return
        study.donor.torch.cuda.set_per_process_memory_fraction(.18)
        study.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda")
        experts=previous.experts(catalog,raw)
        if not (OUT/"zero-parity.json").exists():
            chk={}
            for s in KEYS:
                key=mix.DEV_BLOCKS[0]
                actor=pattern.Policy(experts[s],fits[s],zeros,True)
                *_,rows=mix.games.rollout(engine,fields[0][0],net,key,32,actor,trace=True,source_order=fields[0][1])
                original=c.read_gz(study.opening.OUT/"dev"/f"24-{s}"/f"{key}.json.gz")
                if actor.changes or any((r["native_seed"],r["actions"],r["placement"])!=(d["native_seed"],d["actions"],d["placement"])
                    for r,d in zip(rows,original,strict=True)):
                    raise ValueError("Zero pattern coefficients changed the starting policy")
                chk[s]=dict(games=len(rows),decisions=sum(len(r["actions"]) for r in rows))
            store.freeze(OUT/"zero-parity.json",chk)
        for g in range(1,CHECK[-1]+1):
            if g>24 and not (OUT/"continue-after-24.json").exists():
                return
            for s in KEYS:
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder=OUT/str(s)
                path=folder/f"gen-{g:03d}.json"
                if not path.exists():
                    old=mix.read(folder/f"gen-{g-1:03d}.json") if g>1 else dict(params=zeros,m=zeros,v=zeros)
                    ix=0 if g%2 else 1+(g//2-1)%6
                    store.freeze(path,dict(field=ix,**generation(engine,fields[ix][0],net,experts[s],fits[s],s,g,old)))
                    print(s,g,"complete pairs",DIRECTIONS*HALLS,flush=True)
                if g in CHECK and not dev(engine,fields[0],net,experts[s],fits[s],s,g,mix.read(path)["params"]):
                    return
            if g==24:
                states=[mix.read(OUT/"dev"/f"{g}-{s}"/"metrics.json") for s in KEYS]
                gains=[v["paired"]["economic"]["estimate"][0] for v in states]
                go=all(v["changes_against_economic_at_same_state"] for v in states) and min(gains)>0 and np.mean(gains)>=.05
                store.freeze(OUT/("continue-after-24.json" if go else "retired.json"),dict(warm_gains=gains,continue_training=bool(go)))
        store.freeze(OUT/"completed.json",dict(generations=CHECK[-1],seeds=list(KEYS)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","train"))
    main(parser.parse_args().mode)
