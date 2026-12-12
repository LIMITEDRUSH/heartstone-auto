"""Prospectively select viable paid endgames from before-outcome public state, and test both operating seeds."""
import argparse
from pathlib import Path

import qualify_native_first_prefix37 as first

order,base,c,study,r,mix,store,np,torch=first.order,first.base,first.c,first.study,first.r,first.mix,first.store,first.np,first.torch
OUT=order.OUT.parent/"paid-contender-curriculum-v1"
RUN=order.RUN.parent/OUT.name
STOPS=range(129,161)
OPERATORS=tuple(order.KEYS)


def features(p):
    size=sorted((max(0,a)+max(0,h) for _,a,h in p["board"]),reverse=True)
    return [np.log1p(sum(size)),np.log1p(sum(size[:2])),(p["health"]+p["armor"])/40.,
            len(size)/7.,p["tier"]/6.]


def register():
    pair_results=first.OUT/"results.json"
    prior=mix.read(pair_results)
    if prior["qualifies"] or not (prior["seeds"]["29003"]["qualifies"] and not prior["seeds"]["19001"]["qualifies"]):
        raise ValueError("This transfer question requires the documented seed asymmetry")
    files={f"{s}-{i}":order.receipt(s,"whole",i).with_suffix(".json.gz") for s in OPERATORS for i in STOPS}
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),prior=r.train.sha(pair_results),
        origin_recovery=r.train.sha(Path(first.__file__)),tapes={k:r.train.sha(p) for k,p in files.items()},
        question="Can a shared paid-endgame course supply actionable first-place outcomes to TWO independently "
        "trained continuers when each factory's own first-place prefixes were too scarce for that gate? Previous "
        "winner-selected qualification failed overall and remains failed. This is a new prospective before-outcome "
        "curriculum selector; no claim that paying produced the strong state.",
        fit="Use the previously exposed 28/26 paired historical origins from the preceding study, all live T11 "
        "siblings and their eight stochastic fresh ranks each. Regress observed first fraction on own log(1+body), "
        "log(1+two largest bodies), health+armor, number of bodies and tavern tier. Fit only these five public "
        "columns, center/scale in fit, scale floor .15, ridge 8, intercept empirical mean, equal total mass per "
        "factory and equal mass per origin. No outcome conditional removal among live states; coefficients are "
        "for prioritization, not calibrated probabilities in the ordinary population. Freeze before new selection.",
        selection="Previously unselected single whole-policy path at updates 129..160 per factory, 1024 normal "
        "training openings each. No overlap with paid/winner qualification at 1..128. In each pair of consecutive "
        "updates keep all live T11 states with an actual unforced sampled positive-price upgrade earlier. Neither "
        "original terminal rank nor any original suffix used to select or rank. Preselect two highest scoring "
        "origins and two uniformly from remaining eligible origins per factory/block (if <4 eligible, take "
        "floor(n/2) per arm up to 2). Keep all eligibility counts. All candidate/control state hashes are locked "
        "before simulating new outcomes. Membership is identical for both continuers.",
        test="Each selected/control position used by BOTH frozen whole64 models with eight new paired futures "
        "under greedy and sampled choices. New native and source streams keyed by original opening; same streams "
        "for the two models, no repeated terminal as independent root. Primary sampled suffix, report separately "
        "per factory and operator. Pair blocks within factory, bootstrap entire blocks separately by factory, "
        "equal factories and operators. Require each operator >=6 distinct selected origins with an independent "
        "first in both halves, >=8% selected first rate, >=4 selected origins with differing first indicators "
        "between greedy and stochastic choices at same future, positive raw rank vs random controls in each "
        "operator. At least 24 selected states per factory, >=2 independently replicated selected first origins "
        "from EACH factory for EACH operator, combined gain >=.20 and lower 95% >0. This qualifies supervised "
        "sampling of native starting states only; their original actions/placements are never training labels. "
        "Future training uses new RNG and ordinary cold starts; exact tests of raw rank and autonomous timing "
        "remain separate. Failure ends this course, without revising this gate."))


def fit_selector():
    path=OUT/"selector.json"
    if path.exists():
        return mix.read(path)
    xs,ys,mass=[],[],[]
    for s in OPERATORS:
        paths=sorted((first.OUT/str(s)).glob("futures-*.json.gz"))
        expected=mix.read(first.OUT/"pairs.json")["counts"][str(s)]["discordant"]
        if len(paths)!=expected:
            raise ValueError("Incomplete independent-future fit records")
        for fp in paths:
            z=c.read_gz(fp)
            live=[p for p in z["origins"] if p["reached"]]
            for p in live:
                xs.append(features(p))
                ys.append(z["results"][p["role"]+"-sample"].count(1)/first.FUTURES)
                mass.append(1/(len(paths)*len(live)))
    x,y,w=np.array(xs),np.array(ys),np.array(mass)
    w=w/w.sum()*len(x)
    mean=np.average(x,axis=0,weights=w)
    sd=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=w)),.15)
    intercept=np.average(y,weights=w)
    f=(x-mean)/sd
    coef=np.linalg.solve(f.T@(w[:,None]*f)+8*np.eye(f.shape[1]),f.T@(w*(y-intercept)))
    result=dict(mean=mean.tolist(),sd=sd.tolist(),intercept=float(intercept),coef=coef.tolist(),fit_states=len(x))
    store.freeze(path,result)
    return result


def capture_block(field,s,block,est,design):
    population=[]
    register={}
    for i in (129+2*block,130+2*block):
        path=order.receipt(s,"whole",i).with_suffix(".json.gz")
        sha=design["tapes"][f"{s}-{i}"]
        r.train.old.expect_sha(path,sha)
        register[f"{s}-{i}"]=[None,sha]
        # The previous collector verifies final ranks internally; its live return only contains cutoff data.
        headers=[dict(h=h,i=i,native=row["native_seed"]) for h,row in enumerate(c.read_gz(path))]
        if len(headers)!=32:
            raise ValueError("Missing original development opening")
        population.extend(first.capture(field,s,i,"whole",headers,dict(tapes=register)))
    if len({p["pair"]["native"] for p in population})!=64:
        raise ValueError("Repeated native origin")
    valid=[p for p in population if p["reached"] and p["paid"]]
    for p in valid:
        p["score"]=float(est["intercept"]+np.dot((np.array(features(p))-est["mean"])/est["sd"],est["coef"]))
    ordered=sorted(valid,key=lambda p:(-p["score"],p["pair"]["native"]))
    n=min(len(ordered)//2,2)
    chosen=ordered[:n]
    pool=ordered[n:]
    rng=np.random.default_rng([s,block,791735037])
    random=[pool[i] for i in rng.choice(len(pool),n,replace=False)] if n else []
    result=[]
    for name,group in (("selected",chosen),("random",random)):
        for p in group:
            p.update(group=name,block=block,factory=s)
            result.append(p)
    return result,dict(factory=s,block=block,origins=64,live=sum(p["reached"] for p in population),eligible=len(valid),
        per_group=n,origins_and_scores=[dict(native=p["pair"]["native"],score=p["score"]) for p in ordered],
        all_native=[p["pair"]["native"] for p in population],chosen=[dict(native=p["pair"]["native"],
        group=p["group"],state_sha256=p["hash"],score=p["score"]) for p in result])


def captures(field,est):
    locks={}
    design=mix.read(OUT/"protocol.json")
    prev=mix.read(first.OUT/"pairs.json")
    exposed=set()
    for s in OPERATORS:
        # Ensure disjointness against ALL original paired openings, not just positive cases.
        for i in range(1,129):
            exposed.update(g["native_seed"] for g in c.read_gz(order.receipt(s,"whole",i).with_suffix(".json.gz")))
    new=set()
    for s in OPERATORS:
        for b in range(16):
            if base.paused():
                return False
            rec=OUT/str(s)/f"selection-{b:02}.json"
            if not rec.exists():
                states,info=capture_block(field,s,b,est,design)
                path=RUN/str(s)/f"states-{b:02}.json.gz"
                digest=c.gzip_write(path,states)
                store.freeze(rec,dict(**info,snapshots=dict(path=str(path),sha256=digest)))
            z=mix.read(rec)
            ids=set(z["all_native"])
            if len(ids)!=64 or ids & (exposed | new):
                raise ValueError("Overlapping old or new native roots")
            new.update(ids)
            locks[f"{s}-{b}"]=r.train.sha(rec)
    store.freeze(OUT/"selection-locked.json",dict(blocks=locks,selector=r.train.sha(OUT/"selector.json"),
        disjoint_from_original=sum(v["openings"] for v in prev["counts"].values()),new_origins=len(new)))
    return True


def summarize(records):
    stats,points,boots={},{},{}
    rng=np.random.default_rng(795735037)
    for factory in OPERATORS:
        section=[z for z in records if z["factory"]==factory]
        controls={z["block"] for z in section if z["group"]=="random"}
        if controls!=set(range(16)):
            return dict(qualifies=False,reason="Missing candidate/control blocks",factory=factory)
        pattern=rng.integers(0,16,(10000,16))
        for operator in OPERATORS:
            table={}
            for group in ("selected","random"):
                rows=[z for z in section if z["group"]==group]
                matrix=np.array([z["outcomes"][str(operator)]["sample"] for z in rows])
                greedy=np.array([z["outcomes"][str(operator)]["greedy"] for z in rows])
                yes=matrix==1
                table[group]=dict(n=len(rows),firsts=int(yes.sum()),slots=int(matrix.size),first_rate=float(yes.mean()),
                    rank=float(matrix.mean()),top4=int((matrix<=4).sum()),eighth=int((matrix==8).sum()),
                    both_halves=int((yes[:,:4].any(1)&yes[:,4:].any(1)).sum()),
                    different_continuation_first=int(np.any(yes!=(greedy==1),axis=1).sum()),
                    greedy_rank=float(greedy.mean()),greedy_first=int((greedy==1).sum()))
            block_gains=[]
            for b in range(16):
                arm=[np.mean([q["outcomes"][str(operator)]["sample"] for q in section if q["block"]==b and q["group"]==g])
                     for g in ("random","selected")]
                block_gains.append(arm[0]-arm[1])
            x=np.array(block_gains)
            boots[factory,operator]=x[pattern].mean(1)
            points[factory,operator]=float(x.mean())
            stats[factory,operator]=dict(**table,raw_gain=points[factory,operator],
                                        interval=np.quantile(boots[factory,operator],[.025,.975]).tolist())
    gates={}
    for op in OPERATORS:
        a=[stats[f,op]["selected"] for f in OPERATORS]
        gates[str(op)]=all(v["n"]>=24 and v["both_halves"]>=2 for v in a) and sum(v["both_halves"] for v in a)>=6 and (
            np.mean([v["first_rate"] for v in a])>=.08 and sum(v["different_continuation_first"] for v in a)>=4
            and np.mean([points[f,op] for f in OPERATORS])>0)
    ci=np.quantile(np.mean(list(boots.values()),axis=0),[.025,.975]).tolist()
    gain=float(np.mean(list(points.values())))
    gates["pooled"]=gain>=.20 and ci[0]>0
    gates={k:bool(v) for k,v in gates.items()}
    return dict(by_factory_and_operator={f"{s}-{o}":v for (s,o),v in stats.items()},
                equal_gain=gain,interval=ci,gates=gates,qualifies=all(gates.values()),sealed_exposures=0)


def run():
    if (OUT/"results.json").exists():
        return
    est=fit_selector()
    field,cat,_,_=study.inputs()
    if not captures(field,est):
        return
    models={s:order.restore(cat,s,"whole",64)[0].eval() for s in OPERATORS}
    records=[]
    for factory in OPERATORS:
        for b in range(16):
            if base.paused():
                return
            dest=OUT/str(factory)/f"new-futures-{b:02}.json.gz"
            if not dest.exists():
                ref=mix.read(OUT/str(factory)/f"selection-{b:02}.json")["snapshots"]
                path=Path(ref["path"])
                r.train.old.expect_sha(path,ref["sha256"])
                rows=[]
                for p in c.read_gz(path):
                    result={}
                    sources={}
                    for op,model in models.items():
                        v=first.branches(field,model,factory,p["pair"],[p])
                        result[str(op)]={k:v["results"][f"whole-{k}"] for k in ("sample","greedy")}
                        sources[str(op)]=v["future_sources"]
                    rows.append(dict(factory=factory,block=b,group=p["group"],native=p["pair"]["native"],
                        score=p["score"],state=p["hash"],outcomes=result,source_streams=sources))
                c.gzip_write(dest,rows)
            records.extend(c.read_gz(dest))
    store.freeze(OUT/"results.json",summarize(records))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    register()
    if mode=="run":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
