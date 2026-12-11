"""Fit correlated two-turn operating policies by exact trajectory likelihood ratios."""
import argparse
from pathlib import Path

import recruit_mode37 as mode

d,np,L=mode.data,mode.np,mode.L
r,c,mix,store=d.r,d.c,d.mix,d.store
OUT=mix.research.OUT/"correlated-recruit-modes-v1"
FRESH=tuple(103_411_000+i*64 for i in range(8))


def extract(s,i):
    path=d.OUT/str(s)/f"block-{i:03d}.json"
    rec=mix.read(path);arrays=Path(rec["arrays"])
    r.train.old.expect_sha(arrays,rec["sha256"])
    r.train.old.expect_sha(path.with_suffix(".json.gz"),rec["tapes_sha256"])
    games=c.read_gz(path.with_suffix(".json.gz"))["games"]
    with np.load(arrays) as a:
        actions,keys,side=a["act"],a["tag"],a["side"]
        f,ref=a["f"],a["reference"]
    tau,eligible=mode.contrasts(ref,actions)
    eligible &= (f[:,1]==0)&(f[:,L.F["pending"][0]]>0)
    rows=[]
    for arm,tapes in enumerate(games):
        for lane,game in enumerate(tapes):
            idx=np.flatnonzero((side==arm)&(keys[:,0]==lane))
            if not np.array_equal(np.asarray(game["actions"])[keys[idx,2]],actions[idx]):
                raise ValueError("Accepted native action and recorded stochastic policy are misaligned")
            idx=idx[eligible[idx]]
            hits={t:idx[keys[idx,1]==t][:mode.LIMIT] for t in range(min(mode.TURNS),max(mode.TURNS)+2)}
            for turn in mode.TURNS:
                first=hits[turn]
                selected=np.r_[first,hits[turn+1]] if len(first) else first
                ratios=mode.ratios(tau[selected])
                if not np.allclose(ratios[1,[2,5]],1.) or not np.isfinite(ratios).all() or np.min(ratios)<=0:
                    raise ValueError("Neutral independent mixture or weight failed")
                rows.append(dict(root=game["native_seed"],side=arm,turn=turn,rank=game["placement"],
                    x=mode.context(f[first[0]]) if len(first) else [0.]*13,
                    steps=keys[selected,2].tolist(),counts=[len(first),len(selected)-len(first)],ratio=ratios.tolist()))
    return rows


def ridge(x,y,intercept=3.,penalty=28.):
    reg=np.full(x.shape[1],penalty);reg[0]=intercept
    return np.linalg.solve(x.T@x+np.diag(reg),x.T@y)


def data(blocks):
    rows=sum(blocks,[])
    return (np.asarray([z["x"] for z in rows]),np.asarray([z["rank"] for z in rows],float),
        np.asarray([z["ratio"] for z in rows]),np.repeat(np.arange(len(blocks)),[len(b) for b in blocks]))


def fit(blocks):
    x,rank,w,b=data(blocks)
    y=-rank+2.1*(rank==1)
    centered=y.copy()
    for fold in range(4):
        test=b%4==fold
        centered[test]-=x[test]@ridge(x[~test],y[~test])
    return dict(baseline_rank=ridge(x,-rank).tolist(),
        policies={role:ridge(x,(w[:,j,1:]-1)*centered[:,None]).tolist() for j,role in enumerate(mode.ROLES)})


def held(blocks,model):
    x,rank,w,_=data(blocks)
    rows=sum(blocks,[]);n=len(rows)
    root_ids=np.array([z["root"] for z in rows],dtype=np.uint64)
    unique,ix=np.unique(root_ids,return_inverse=True)
    sizes=np.bincount(ix)
    if not np.all(sizes==2*len(mode.TURNS)):raise ValueError("Root lost a sibling or assigned turn")
    before=x@np.asarray(model["baseline_rank"]);residual=-rank-before
    estimate=[];stats={}
    for j,role in enumerate(mode.ROLES):
        weights=np.asarray(model["policies"][role])
        pred=x@weights
        choice=np.where(pred.max(1)>.08,pred.argmax(1)+1,0)
        ratio=w[np.arange(n),j,choice]
        individual=(ratio-1)*residual
        estimate.append(np.bincount(ix,weights=individual)/sizes)
        eligible=np.array([bool(z["steps"]) for z in rows])
        pairs=np.array([len(z["steps"])>=2 for z in rows])
        later=np.array([z["counts"][1]>0 for z in rows])
        support=ratio[eligible]
        stats[role]=dict(roots=len(unique),windows=n,eligible=int(eligible.sum()),
            chosen=int((choice!=0).sum()),multiple_step_chosen_roots=len(set(root_ids[pairs&(choice!=0)])),
            both_turns_chosen_roots=len(set(root_ids[later&(choice!=0)])),
            ess_fraction_on_eligible=float(support.mean()**2/np.mean(support**2)),
            mean_weight=float(ratio.mean()),maximum_weight=float(ratio.max()),root_equal_gain=float(estimate[-1].mean()),
            raw_importance_gain=float(np.mean((ratio-1)*(-rank))))
    matrix=np.column_stack([*estimate,estimate[0]-estimate[1]])
    rng=np.random.default_rng(821150)
    boots=matrix[rng.integers(0,len(matrix),(8000,len(matrix)))].mean(1)
    return dict(roles=stats,estimate=matrix.mean(0).tolist(),root_ci=np.quantile(boots,[.025,.975],axis=0).T.tolist(),
        columns=["persistent_vs_behavior","stepwise_vs_behavior","persistent_vs_stepwise"])


def main(task):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        source=mix.read(d.OUT/"data-protocol.json")
        store.freeze(OUT/"training-protocol.json",dict(code={p.name:r.train.sha(p) for p in (Path(__file__),Path(mode.__file__))},
            archive=r.train.sha(d.OUT/"data-protocol.json"),native=source["native"],turns=mode.TURNS,steps_per_turn=mode.LIMIT,
            slope=mode.TILT,settings=mode.MIX,init_seeds=list(d.SEEDS),normal_keys=FRESH,
            question="Independent per-action sampling and earlier switches between entire fixed experts did not establish reliable two-seed improvements. Train a controller that can keep a direction of legal economic exploration across several actual decisions without changing the first-step action distribution relative to its matched independent-switching alternative.",
            modes="At cold start assign one turn uniformly T5..10 via an independent policy RNG. On the first ordinary elective action in that turn with variation on at least one axis, read only owner state to select a route or abstain. One axis contrasts pay/refresh against buy, the other sale/play/magnetize against buying/ending. Null score for other actions. For up to the first three such decisions in each of that turn and the next, let p=original stochastic Gen24 T=.5; u(action)=.80*(axis-mean_p_axis)/(1+abs(mean_p_axis)). Positive and negative modes are p*(1+u), p*(1-u); full support preserved. Persistent draws one sign with probability .20,.50 or .80 and retains it. The independent control averages those same sign distributions separately each decision with the same initial sign probability. Both have identical one-decision marginal probabilities; neutral independent mixture recovers p exactly. No forced upgrades or operator, no hidden features. After the window, use the same stochastic economic policy.",
            train="Use both recorded stochastic siblings on all original windows T5..10 averaged uniformly including skipped turns. Exact realized per-window joint likelihood under each sign, including causal later observations and unchanged steps, without multiplying ratios across separate assignments. Prespecified 36 fit archive blocks/seed. Fourfold root-block-disjoint utility baseline, fit paired contrast (w-1)*(U-baseline), U=-rank+2.1 first. Ridge intercept 3 other columns 28 for own-state menu heads; abstain if largest predicted improvement <=.08. Same features, training data and regularization in both arms. Fit and lock both before reserved assessment.",
            held="12 reserved whole blocks/seed (384 natural roots). Score native raw rank using ordinary (not self-normalized) importance differences, subtract frozen pre-root rank regression as zero-mean control variate. Each root gets equal weight over its two siblings and six possible uniform assignments. Also report uncentered importance difference, eligible-only ESS, support and 95% paired root bootstrap conditional on this library. Require persistent beats behavior AND matched independent in both seeds, equally weighted rank gain vs behavior >=.025, >=32 chosen multi-step roots per seed and eligible ESS fraction >=.5 for both roles. Otherwise stop this recipe. These logged-policy estimates are not fresh normal-play causal confirmation.",
            new_games="If qualified, 256 new ungraded cold starts/role per seed. Original two greedy 6M parents, both true greedy Gen24 starts, ordinary stochastic economic matched control, stepwise and persistent stochastic actor. Reproduce shared stochastic baseline when option disabled. Require persistent improves real rank vs own original, greedy economic, stochastic control and stepwise in both seeds, own-parent average >=.10, actual paid-then-operated, and >=16 games/seed with multi-decision opportunities and an actual changed action. Only then consider 40-source development."))
        if task=="register":return
        for i in range(d.BLOCKS):
            for s in d.SEEDS:
                if (mix.research.RUN/"pause.requested").exists():return
                file=OUT/str(s)/f"windows-{i:03d}.json.gz"
                if not file.exists():
                    rows=extract(s,i);c.gzip_write(file,rows)
                    print(s,i,len(rows),"logged assignment windows",flush=True)
        def load(s,reserved):
            return [c.read_gz(OUT/str(s)/f"windows-{i:03d}.json.gz") for i in range(d.BLOCKS) if (i%4==3)==reserved]
        models={};fit_roots={}
        for s in d.SEEDS:
            blocks=load(s,False);fit_roots[s]={z["root"] for b in blocks for z in b}
            if len(fit_roots[s])!=36*d.N:raise ValueError("Duplicate fitting origin")
            models[s]=fit(blocks)
        store.freeze(OUT/"locked.json",models)
        res={};gains=[];ok=[]
        for s in d.SEEDS:
            blocks=load(s,True);unique={z["root"] for b in blocks for z in b}
            if len(unique)!=12*d.N or not unique.isdisjoint(fit_roots[s]):raise ValueError("Reserved origin overlap")
            z=res[s]=held(blocks,models[s]);g=z["estimate"];gains.append(g[0])
            ok.append(g[0]>0 and g[2]>0 and z["roles"]["persistent"]["multiple_step_chosen_roots"]>=32 and
                min(v["ess_fraction_on_eligible"] for v in z["roles"].values())>=.5)
        qualifies=bool(all(ok) and np.mean(gains)>=.025)
        store.freeze(OUT/"held.json",dict(by_seed=res,qualifies=qualifies))
        if not qualifies:store.freeze(OUT/"normal/skipped.json",dict(reason="Two-seed off-policy entry condition was not met"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("task",choices=("register","train"))
    main(p.parse_args().task)
