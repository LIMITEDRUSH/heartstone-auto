"""Fit and check public route choices using completed paired native economic-stage games."""
from pathlib import Path
import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import check_recorded_close37 as source
import deferred_economy_routes37 as route

study,mix,c,np = source.study,source.mix,source.c,source.np
OUT = mix.research.OUT/"deferred-economy-v1"
CHECK = (16,48)
DEV = tuple(883_200_000 + i*64 for i in range(6))


def reconstruct(engine,field,b,growth):
    key,cases = b["key"],b["cases"]
    roots = []
    wanted = {}
    for lane,r in enumerate(cases):
        nodes = route.tree(r["games"])
        roots.append(dict(native=r["native"],ranks=r["ranks"],nodes=nodes))
        for node in nodes:
            for arm in node["members"]:
                wanted[arm,lane,node["decision"]] = node
    for arm in route.ALL:
        n=len(cases)
        env=mix.dev.exam.fnd.env_at(engine,n,key)
        seats=mix.games.SourceSeats(env,field[0],key,field[1])
        live=np.ones(n,bool);cursor=np.zeros(n,int)
        for _ in range(4000):
            obs,own,acts=c.observation(env,seats,live)
            for slot in own:
                lane=int(slot)//8; j=int(cursor[lane])
                a=cases[lane]["games"][arm]["actions"][j]
                cursor[lane]+=1
                node=wanted.get((arm,lane,j))
                if node is not None:
                    f,ids,mask=(obs[k][slot] for k in ("features","cards","action_mask"))
                    t=round(20*float(f[0]))
                    if np.searchsorted(route.stage.STARTS,t,side="right")-1!=b["stage"]:
                        raise ValueError("Sibling trajectories first branched outside their assigned intervention stage")
                    if not mask[node["choices"]].all():
                        raise ValueError("Archived sibling proposed a natively illegal action")
                    identity = [c.array_sha(v) for v in (f,ids,mask)]
                    if "public_hashes" in node:
                        if identity!=node["public_hashes"]:
                            raise ValueError("Sibling divergences do not share an identical public observation")
                    else:
                        node.update(turn=t,public_hashes=identity,
                            features=route.inputs(f,ids,node["choices"],node["children"],growth).tolist())
                acts[slot]=a
            done,info=c.step(env,live,acts,obs)
            for lane in done:
                tape=cases[lane]["games"][arm]
                if (len(tape["actions"])!=cursor[lane] or tape["placement"]!=int(info["placement"][lane*8])
                        or tape["sources"]!=seats.exposures[lane]):
                    raise ValueError("Native reconstruction disagrees with recorded source draws, actions or final rank")
            if not live.any():
                break
        if live.any():
            raise ValueError("Incomplete replay")
    return roots


def replay_choices(model, roots):
    gains=[]; modes=[]; forks=0; changed=0
    for r in roots:
        members=list(route.ALL)
        for node in r["nodes"]:
            if node["members"]!=members:
                continue
            k=route.pick(model,node["features"],node["children"])
            forks+=1;changed+=int(k!=0)
            members=node["children"][k]
        rank=np.array(r["ranks"])[members]
        if len(set(rank))!=1:
            raise ValueError("Identical final route has inconsistent rank")
        modes.append(members[0])
        gains.append(r["ranks"][0]-int(rank[0]))
    d=np.asarray(gains);rng=np.random.default_rng(88319861)
    return dict(roots=len(d),forks=forks,changed=changed,final_routes=np.bincount(modes,minlength=4).tolist(),
                gain=float(d.mean()),conditional_simulation_95=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975]).tolist())


def main(register=False):
    engine,bank,catalog,parents,ref=study.train.field.inputs()
    raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
    fields,_=mix.fields(bank,raw)
    files={(s,i):study.OUT/str(s)/f"block-{i:03d}.json.gz" for s in study.KEYS for i in range(1,CHECK[-1]+1)}
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        study.store.freeze(OUT/"protocol.json",dict(driver=study.train.sha(Path(__file__)),policy=study.train.sha(Path(route.__file__)),
            original_stage=study.train.sha(study.OUT/"protocol.json"),seeds=list(study.KEYS),checkpoints=CHECK,
            data={f"{s}/{i}":study.train.sha(p) for (s,i),p in files.items()},bank=ref["replay_banks"]["warmstart"],
            engine=engine.build_info()["source_hash"],original_baselines={s:h for s,(_,h) in parents.items()},
            dataset="First 48 pre-existing paired economic-stage blocks per independent training seed, separate fits, every fifth block held. Four complete games per original opening and probe stage. Construct the common-prefix action trie independently of returns. Recover original observations and verify every native action, source draw, terminal rank and identical observation of siblings at each divergence. Ineligible, equal paths and tied ranks count in holdback. No new value labels for individual upgrade decisions.",
            estimator="At each real split, child target is mean final rank across all recorded modes in that child, not the best future or best route. Fit comparable children with symmetric ridge on public candidate feature differences, using equal total weight per branched root and equal splits/pairs within root. Fixed ridge .18, scale floor .15, predicted gain over lowest remaining mode must exceed .10. Initial full set resets only at T2/5/8/11. After each action retain all and only routes consistent with it, so no unobserved intra-stage action sequence can be created from a common root. T1 uses donor. Multiple stages can be chosen in new combinations.",
            eval="At 16 and 48 fit before inspecting held outcomes. Report complete offline held root results. If both fits actually switch and have nonnegative held gain versus donor, deploy on 192 fresh normal openings at fixed keys with four frozen references: both original 6M parents, common donor and the exact same-data upfront stage ridge for each seed (refit at identical block count). Record practical gain versus both parents, donor and upfront version. No improvement claimed from held conditional route returns alone.",
            future_keys=DEV,scope="Training-source field only. Existing 40-source development used later only if both change actual actions, beat own original and upfront counterpart and average gain over originals at least .10. Original formal gates still apply."))
        if register:
            return
        for i in range(1,CHECK[-1]+1):
            for s in study.KEYS:
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                path=OUT/str(s)/f"nodes-{i:03d}.json.gz"
                if not path.exists():
                    b=c.read_gz(files[s,i])
                    if b["partition"]!=("held" if i%5==0 else "fit"):
                        raise ValueError("Original fitting partition changed")
                    roots=reconstruct(engine,fields[b["field"]],b,catalog.growth)
                    c.gzip_write(path,dict(stage=b["stage"],partition=b["partition"],roots=roots))
                    print(s,i,"verified forks",sum(len(r["nodes"]) for r in roots),flush=True)
                if i in CHECK:
                    data=[c.read_gz(OUT/str(s)/f"nodes-{j:03d}.json.gz") for j in range(1,i+1)]
                    fit=sum((b["roots"] for b in data if b["partition"]=="fit"),[])
                    held=sum((b["roots"] for b in data if b["partition"]=="held"),[])
                    if len({r["native"] for r in fit+held})!=len(fit)+len(held):
                        raise ValueError("Non-independent paired openings")
                    dest=OUT/str(s)/f"fit-{i:03d}.json"
                    model=route.fit(fit)
                    study.store.freeze(dest,dict(model=model,fit_roots=len(fit),holdout_roots=len(held)))
                    study.store.freeze(OUT/str(s)/f"held-{i:03d}.json",replay_choices(mix.read(dest)["model"],held))
        study.store.freeze(OUT/"completed.json",dict(blocks_per_seed=CHECK[-1],seeds=list(study.KEYS)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
