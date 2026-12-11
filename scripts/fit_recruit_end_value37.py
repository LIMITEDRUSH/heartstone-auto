"""Test whether within-opening differences in attained public warbands predict eventual rank differences."""
from itertools import combinations
from pathlib import Path

import check_recorded_close37 as source

study,mix,c,np = source.study,source.mix,source.c,source.np
OUT=mix.research.OUT/"recruit-end-value-v1"
TURNS=(4,7,10,12)


def features(end):
    power=np.log1p(end["total_atk_hp"])/5
    tier=end["tier"]/6
    fill=end["size"]/7
    return [power,power**2,tier,fill,tier*power,fill*power,tier**2,fill**2]


def cases(block):
    stage=block["stage"]
    turn=TURNS[stage]
    data=[]
    for r in block["cases"]:
        boards=[]
        for g in r["games"]:
            matches=[e for e in g["end_turn"] if e["turn"]==turn]
            if len(matches)>1:
                raise ValueError("Repeated recruit closure")
            boards.append(matches[0] if matches else None)
        if not all(boards):
            data.append(dict(native=r["native"],stage=stage,available=[b is not None for b in boards]))
            continue
        data.append(dict(native=r["native"],stage=stage,available=[True]*4,
                         features=[features(b) for b in boards],ranks=r["ranks"]))
    return data


def comparisons(r):
    x=np.array(r["features"]);rank=np.array(r["ranks"])
    a,b=np.array(list(combinations(range(4),2))).T
    return x[a]-x[b],rank[b]-rank[a]


def train(rows,dim):
    params={}
    for stage in range(4):
        vals=[comparisons(r) for r in rows if "features" in r and r["stage"]==stage]
        x=np.concatenate([p[0][:,:dim] for p in vals])
        y=np.concatenate([p[1] for p in vals])
        scale=np.maximum(.03,np.sqrt((x*x).mean(0)))
        z=x/scale
        theta=np.linalg.solve(z.T@z+np.eye(dim)*len(x)*.05,z.T@y)
        params[stage]=(theta/scale).tolist()
    return params


def evaluate(rows,models):
    delta=[]; stages=[]; coverage={}
    for st in range(4):
        rr=[r for r in rows if r["stage"]==st]
        coverage[st]=dict(planned=len(rr),all_four=sum("features" in r for r in rr),
                          individually_observed=np.sum([r["available"] for r in rr],axis=0).tolist())
    for r in rows:
        if "features" not in r:
            continue
        x,y=comparisons(r)
        losses=[float((y*y).mean())]
        for model in models:
            w=model[r["stage"]]
            losses.append(float(((x[:,:len(w)]@w-y)**2).mean()))
        delta.append(losses);stages.append(r["stage"])
    loss=np.asarray(delta)
    rng=np.random.default_rng(88365131)
    # Preserve target-stage composition; resample independent native histories, not six comparisons.
    boot=np.zeros((5000,3))
    for stage in range(4):
        sub=loss[np.asarray(stages)==stage]
        if len(sub):
            boot+=sub[rng.integers(0,len(sub),(len(boot),len(sub)))].sum(1)/len(loss)
    out={}
    for name,i,j in [("body_over_zero",0,1),("joint_over_zero",0,2),("joint_over_body",1,2)]:
        out[name]=dict(error_reduction=float((loss[:,i]-loss[:,j]).mean()),
            proportion=float(1-loss[:,j].mean()/loss[:,i].mean()),
            interval=np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist())
    return dict(coverage=coverage,matched_held_roots=len(loss),mse=loss.mean(0).tolist(),comparisons=out)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    files={(s,i):study.OUT/str(s)/f"block-{i:03d}.json.gz" for s in study.KEYS for i in range(1,49)}
    with mix.research.run_lock(OUT):
        study.store.freeze(OUT/"protocol.json",dict(code=study.train.sha(Path(__file__)),
            inputs={f"{s}/{i}":study.train.sha(p) for (s,i),p in files.items()},turns=TURNS,
            source=study.train.sha(study.OUT/"protocol.json"), held="Every fifth original block held as a whole; separate fits by training seed.",
            target="For four assigned routes within the same natural training opening, predict eventual raw rank differences using only achieved pre-END visible board summaries at T4,7,10,12 for probes starting T2,5,8,11. Require all four routes still have an explicit END at the common target; report conditional population and missingness. Use all six paired differences of the four assignments, equal mass per root including ties. No future, rank, source, odds or action label in features. No selection of unusually successful paths.",
            models="Always-zero difference, raw power-only (linear and quadratic log1p total visible attack+HP), and joint (adds public own tier and filled slots with interactions). Separate per-stage linear ridge fixed .05*n, RMS feature scale floor .03, no intercept on differences.",
            gate="Each seed: out-of-block root-equal MSE decreases by at least 2% over zero and the paired stratified root 95% lower bound exceeds zero. Prefer joint only if it independently lowers error vs body-only with positive lower bounds in both fits. A positive diagnostic supports a subsequent training-only auxiliary signal check; a postdecision predictor is unavailable when choosing the prior action without forecasting. This analysis provides no upgrade label, human calibration or policy rank improvement."))
        results={}
        for s in study.KEYS:
            parts={"fit":[],"held":[]}
            for i in range(1,49):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                b=c.read_gz(files[s,i]); parts[b["partition"]].extend(cases(b))
            rows=parts["fit"]+parts["held"]
            if len({r["native"] for r in rows})!=len(rows):
                raise ValueError("A native source opening crossed partitions")
            models=[train(parts["fit"],n) for n in (2,8)]
            dest=OUT/f"fit-{s}.json"
            study.store.freeze(dest,dict(body=models[0],joint=models[1],fit_roots=len(parts["fit"])))
            results[s]=evaluate(parts["held"],models)
        def passes(k):
            return all(r["comparisons"][k]["proportion"]>=.02 and r["comparisons"][k]["interval"][0]>0 for r in results.values())
        richer=all(r["comparisons"]["joint_over_body"]["interval"][0]>0 for r in results.values())
        selected="joint" if richer and passes("joint_over_zero") else "body" if passes("body_over_zero") else None
        study.store.freeze(OUT/"results.json",dict(by_seed=results,qualified_auxiliary=selected))
        print("qualified auxiliary",selected,{s:r["mse"] for s,r in results.items()},flush=True)


if __name__=="__main__":
    main()
