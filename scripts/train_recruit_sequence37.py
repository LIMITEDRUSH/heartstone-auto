"""Learn when to use a human within-turn operation prior by paired native terminal return."""
import argparse
from pathlib import Path
import train_warband_patterns37 as previous
import recruit_sequence_prior37 as sequence

study,mix,c,np,store=previous.study,previous.mix,previous.c,previous.np,previous.store
OUT=mix.research.OUT/"operation-sequence-v1"
KEYS={19001:624_410_000,29003:684_410_000}
G=12
DIRS,HALLS=6,12
KINDS=("ordered","sham")


def generation(engine,field,net,expert,ratio,seed,i,old):
    key=KEYS[seed]+10000*i
    z=np.random.default_rng(key).normal(size=(DIRS,3))
    p=np.asarray(old["params"])
    results=[]; supported=[]; changes=[]
    for sign in (1,-1):
        w=np.repeat(p+sign*.8*z,HALLS,axis=0)
        policy=sequence.Policy(expert,ratio,w,len(w))
        ranks,_,_=mix.games.rollout(engine,field,net,key,len(w),policy)
        results.append(ranks)
        supported.append(policy.support.tolist());changes.append(policy.changed.tolist())
    delta=(study.opening.returns(results[0])-study.opening.returns(results[1])).reshape(DIRS,HALLS).mean(1)
    grad=np.mean(delta[:,None]*z,axis=0)/2
    m=.9*np.asarray(old["m"])+.1*grad
    v=.99*np.asarray(old["v"])+.01*grad**2
    next_p=p+.15*(m/(1-.9**i))/(np.sqrt(v/(1-.99**i))+1e-8)
    if not np.isfinite(next_p).all():
        raise ValueError("Nonfinite sequence policy")
    return dict(key=key,params=next_p.tolist(),m=m.tolist(),v=v.tolist(),
                ranks=[a.tolist() for a in results],supported=supported,changes=changes)


def close(engine,field,net,experts,ratios):
    dest=OUT/"normal"
    runs={};absolute={};by_seed={}
    for s in KEYS:
        refs={f"parent-{j}":mix.OUT/"dev"/f"parent-{j}" for j in KEYS}
        refs["economic"]=study.opening.OUT/"dev"/f"24-{s}"
        controls={k:[c.read_gz(path/f"{key}.json.gz") for key in mix.DEV_BLOCKS] for k,path in refs.items()}
        runs[s]={}
        for kind in KINDS:
            params=mix.read(OUT/str(s)/kind/f"gen-{G:03d}.json")["params"]
            blocks=[]
            for key in mix.DEV_BLOCKS:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                file=dest/f"{s}-{kind}"/f"{key}.json.gz"
                if not file.exists():
                    policy=sequence.Policy(experts[s],ratios[kind],params,32)
                    *_,rows=mix.games.rollout(engine,field[0],net,key,32,policy,trace=True,source_order=field[1])
                    for r,n,x in zip(rows,policy.support,policy.changed,strict=True):
                        r.update(sequence_opportunities=int(n),changed_actions=int(x))
                    c.gzip_write(file,rows)
                blocks.append(c.read_gz(file))
            runs[s][kind]=blocks
            all_rows=sum(blocks,[])
            absolute[f"{s}-{kind}"]=dict(**mix.dev.score(all_rows),
                changed=sum(r["changed_actions"] for r in all_rows),supported=sum(r["sequence_opportunities"] for r in all_rows))
        controls["sham"]=runs[s]["sham"]
        by_seed[s]={key:previous.previous.metrics.interval(previous.previous.metrics.compare(runs[s]["ordered"],block,False))
                    for key,block in controls.items()}
    own=[by_seed[s][f"parent-{s}"]["estimate"][0] for s in KEYS]
    go=(min(own)>0 and np.mean(own)>=.10 and all(by_seed[s]["sham"]["estimate"][0]>0 and
        by_seed[s]["economic"]["estimate"][0]>0 and absolute[f"{s}-ordered"]["changed"] and
        absolute[f"{s}-ordered"]["paid_games"] for s in KEYS))
    store.freeze(OUT/"results.json",dict(absolute=absolute,paired=by_seed,eligible_for_40=bool(go),generations=G))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw)
        head=mix.read(study.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(implementation={p.name:study.train.sha(p) for p in (Path(__file__),Path(sequence.__file__),Path(mix.games.__file__))},
            human_inputs={k:study.train.sha(sequence.DATA/k) for k in ("train-rows.json","train-tensors.npz")},
            native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],field_groups=groups,
            economic={s:study.train.sha(study.opening.OUT/str(s)/"gen-024.json") for s in KEYS},head=head,
            seeds=KEYS,generations=G,directions=DIRS,halls=HALLS,turns=sequence.TURNS,families=sequence.FAMILIES,
            learning="Only the 129-source fitting partition of the old XML benchmark. Use adjacent validator-linked previous and current operations within a turn. Exclude special turns, missing tier, unsupported operations and histories crossing any gap. Six ordinary buy, play/cast, sell and refresh families; no entity, gold, upgrade, end, reward or hidden-state supervision. Source-balanced smoothed conditional probabilities compared to turn+tier. Hold every fifth source in fixed new hash order within the original 129. A matched sham shuffles predecessor within source, turn and tier. Require >=50 fitting and >=16 withheld training sources, real sequence beats both blind and shuffled held source-equal NLL, before native training. Original internal dev/test rows or GRU weights never opened.",
            transfer="Native scalar log odds corrections only on currently legal and mapped alternatives, conditioned on the last submitted ordinary operation in the same turn. After choices, upgrades, rearrangements and other unmapped events reset context. Keep conditional entity and position odds unchanged, preserve total covered-family stochastic mass at temperature .5, leave logits for upgrade, END and all unsupported actions exactly unchanged. Greedy winner may still change. No assertion of human optimality. Use original public 245-action policy. Learn three strengths (intercept, T>=7, full board) from raw matched native terminal utility -rank + 2.1*first. Same initial zero weights, Adam-style ES, field schedule, antithetic directions and native futures in true and sham training. No human family is ever forced.",
            evaluation="Fixed generation 12 for both fits and seeds. Each on 192 ordinary training-library development openings; compare original parents, actual Gen24 initialization and independently terminal-trained shuffled-order model. Both correct-order models must voluntarily pay, actually change decisions, improve versus own parent, economic and sham, and equal-seed mean parent gain >=.10 for 40-source development. No admission from imitation metrics."))
        prior=OUT/"sequence-model.json"
        if not prior.exists():
            store.freeze(prior,sequence.fit_prior())
        spec=mix.read(prior)
        if not spec["enough"]:
            store.freeze(OUT/"retired.json",dict(reason="Sequence prior failed training-partition source-held prediction gate",nll=spec["source_equal_nll"]))
            return
        if mode=="register":
            return
        study.donor.torch.set_num_threads(1);study.donor.torch.cuda.set_per_process_memory_fraction(.19)
        study.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda")
        experts=previous.previous.experts(catalog,raw)
        ratios={k:np.asarray(v) for k,v in spec["ratios"].items()}
        if not (OUT/"native-fixture.json").exists():
            checks={}
            key=mix.DEV_BLOCKS[0]
            for s in KEYS:
                pol=sequence.Policy(experts[s],ratios["ordered"],np.zeros(3),32)
                *_,rows=mix.games.rollout(engine,fields[0][0],net,key,32,pol,trace=True,source_order=fields[0][1])
                old=c.read_gz(study.opening.OUT/"dev"/f"24-{s}"/f"{key}.json.gz")
                if (pol.changed.any() or not pol.support.sum() or any((a["native_seed"],a["actions"],a["placement"])!=
                       (b["native_seed"],b["actions"],b["placement"]) for a,b in zip(rows,old,strict=True))):
                    raise ValueError("Missing native coverage or changed zero-weight baseline")
                checks[s]=dict(reproduced_games=32,decisions=sum(len(r["actions"]) for r in rows),eligible=int(pol.support.sum()))
            store.freeze(OUT/"native-fixture.json",checks)
        for i in range(1,G+1):
            for s in KEYS:
                for kind in KINDS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    directory=OUT/str(s)/kind
                    path=directory/f"gen-{i:03d}.json"
                    if path.exists():
                        continue
                    old=mix.read(directory/f"gen-{i-1:03d}.json") if i>1 else dict(params=[0.]*3,m=[0.]*3,v=[0.]*3)
                    field=0 if i%2 else 1+(i//2-1)%6
                    store.freeze(path,dict(field=field,**generation(engine,fields[field][0],net,experts[s],ratios[kind],s,i,old)))
                    print(s,kind,i,"terminal games",DIRS*HALLS*2,flush=True)
        close(engine,fields[0],net,experts,ratios)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","train"))
    main(parser.parse_args().mode)
