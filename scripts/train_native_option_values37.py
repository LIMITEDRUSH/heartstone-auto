"""Fit autonomous round choices to prospectively paired terminal branches with backward value correction."""
import argparse
from pathlib import Path

import collect_native_option_values37 as trial

np, mix, store, r, c = trial.np, trial.mix, trial.store, trial.r, trial.c
OUT,RUN = trial.OUT,trial.RUN
METHODS = ("terminal","schedule","backward")
LEVELS = (32,64,128)
FRESH = tuple(881735037+64*i for i in range(16))


def protocol():
    store.freeze(OUT/"upper-protocol.json",dict(code=r.train.sha(Path(__file__)),collection=r.train.sha(OUT/"collection-protocol.json"),
        lower=r.train.sha(trial.fit.OUT/"locked.json"),milestones=LEVELS,methods=METHODS,evaluation_keys=FRESH,
        inference="All five actions on T2..14 (or just keep unconditioned clone); route once on first elective visible "
                  "observation, execute selected lower actor for the full round. No mode selection by hidden data or RNG "
                  "at deployment. Equal unconditional legal support. Only own first elective round state is needed. "
                  "Fixed lower actor and heads never see labels for which investment is optimal.",
        regression="Each root contributes only its nominated turn to regression. Fit two independent alternating block "
                   "halves of the nonheld blocks; paired targets are 4 differences to the neutral arm. Fit intercept "
                   "shrunk by n/(n+24), feature scales floor .15, clip standardized inputs at 4; ridge penalty .25*n. "
                   "The fifth output estimates the expected downstream uplift averaged under the actual background "
                   "mixture. Select maximum of mean predicted contrast minus half the between-half range minus .08; "
                   "neutral score zero. Use mean predictions for value evaluation and clip uplift to +/-2 raw utility. "
                   "At each stage fit backward from T14. Terminal method targets just complete -rank+2.1*first. "
                   "Backward adds the subsequent estimated policy uplift at each observed arm's next elective round "
                   "before subtraction. This is the difference relative to the prospectively randomized background "
                   "continuation, not the realized future at deployment. Expected improvement for the selected policy "
                   "is its chosen contrast minus the background-probability average contrast plus predicted common "
                   "downstream uplift. Schedule uses the same recursive targets and penalties, intercepts alone. "
                   "Unreached roots remain in overall reports, never create artificial zero-reward transitions.",
        exposure="Each eighth whole block held out of all fits. Report direct paired future outcomes when the learned "
                 "choice is applied only once at the assigned turn. This retrospective held estimate concerns subsequent "
                 "random background, not repeating the learned policy. Fit all three methods at 32/64/128, fixed 128 "
                 "endpoints only for a new independent development screen. Never choose by intermediate scores.",
        screen="512 new paired normal full-native openings, same keys across both training seeds, 185 sources. "
               "Autonomous backward policy vs unchanged clone, same-data terminal-only and state-blind schedule. "
               "Require each seed better in raw rank than all three, >=1 first and no fewer firsts than unchanged clone, "
               "top4/eighth no worse than 2pp vs clone, >=32 autonomous paid origins, >=16 paid and higher-tier subsequently "
               "fielded by next round, and >=32 roots with at least one mode different from fitted schedule. Joint paired "
               "gain vs both unchanged clone and schedule >=.10 with 95% lower>0. Always retain ranks, alternative policies "
               "and full trajectories. This is development only; formal two-original comparisons, causality of timing, "
               "40-source transfer, protected stage 5/6 rules and single sealed evaluation remain further requirements."))


def design(x,mean,scale):
    return np.clip((x-mean)/scale,-4.,4.)


def regress(xs,ys,static):
    x,y = np.asarray(xs),np.asarray(ys)
    if not len(x):
        return None
    n = len(x)
    ma = y.mean(0)
    intercept = ma*n/(n+24)
    if static:
        return dict(intercept=intercept.tolist())
    mean = x.mean(0)
    scale = np.maximum(.15,x.std(0))
    d = design(x,mean,scale)
    centered = d-d.mean(0)
    coef = np.linalg.solve(centered.T@centered + .25*n*np.eye(d.shape[1]),centered.T@(y-ma))
    return dict(intercept=(intercept-d.mean(0)@coef).tolist(),mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist())


def load_arrays(model):
    return {int(t):[None if m is None else {k:np.asarray(v) for k,v in m.items()} for m in pair]
            for t,pair in model.items()}


def predict(pair,state):
    values=[]
    for m in pair:
        if m is None:
            values.append(np.zeros(5))
        elif "coef" in m:
            values.append(m["intercept"]+design(state,m["mean"],m["scale"])@m["coef"])
        else:
            values.append(m["intercept"])
    left,right=values
    estimate=(left+right)*.5
    lower=estimate[:4]-.5*np.abs(left[:4]-right[:4])-.08
    mode=int(np.argmax(np.r_[0.,lower]))-1
    contrasts=np.r_[0.,estimate[:4]]
    uplift=contrasts[mode+1]-trial.MASS@contrasts+estimate[4]
    return mode,float(np.clip(uplift,-2.,2.))


def samples(s,level):
    arms_path=OUT/str(s)
    result=[]
    for i in trial.BLOCKS[:level]:
        receipt=mix.read(trial.receipt(s,i))
        arms={}
        for a in trial.OPTIONS:
            ref=receipt["archives"][str(a)]
            path=Path(ref["path"])
            trial.fit.offline.checked(path,ref["sha256"])
            arms[a]=c.read_gz(path)["rows"]
        for h,t in enumerate(receipt["assigned"]):
            rows=[arms[a][h] for a in trial.OPTIONS]
            q=next((v for v in rows[0]["option_rounds"] if v["turn"]==t),None)
            following=[]
            if q is not None:
                for row in rows:
                    v=next((o for o in row["option_rounds"] if o["turn"]>t),None)
                    following.append((v["turn"],np.array(v["features"])) if v else None)
            rank=np.asarray([g["placement"] for g in rows])
            result.append(dict(block=i,turn=t,features=np.array(q["features"]) if q else None,
                next=following,ranks=rank,utility=-rank+2.1*(rank==1)))
    if len(result)!=32*level or not arms_path.is_dir():
        raise ValueError("Incomplete option learning cohort")
    return result


def fit_method(rows,method):
    trained,arrays={},{}
    for t in reversed(trial.TURNS):
        features=[[],[]]
        targets=[[],[]]
        for z in rows:
            if z["turn"]!=t or z["features"] is None or z["block"]%8==0:
                continue
            fold=(z["block"]-1)%2
            gain=np.zeros(5)
            if method!="terminal":
                for k,nxt in enumerate(z["next"]):
                    if nxt is not None:
                        gain[k]=predict(arrays[nxt[0]],nxt[1])[1]
            outcome=z["utility"]+gain
            targets[fold].append(np.r_[outcome[1:]-outcome[0],trial.MASS@gain])
            features[fold].append(z["features"])
        trained[t]=[regress(x,y,method=="schedule") for x,y in zip(features,targets,strict=True)]
        arrays.update(load_arrays({t:trained[t]}))
    return trained,arrays


def held_probe(rows,model):
    choices,delta,eligible=[],[],0
    for z in rows:
        if z["block"]%8: continue
        mode=-1
        if z["features"] is not None:
            mode=predict(model[z["turn"]],z["features"])[0]
            eligible+=1
        choices.append(mode)
        delta.append(z["ranks"][0]-z["ranks"][mode+1])
    d=np.asarray(delta)
    draws=np.random.default_rng(857002).integers(len(d),size=(10000,len(d)))
    return dict(total=len(d),eligible=eligible,selected=[choices.count(a) for a in trial.OPTIONS],
                mean_single_intervention=float(d.mean()),ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist())


def fit_level(s,level):
    p=OUT/str(s)/f"fit-{level:03}.json"
    if p.exists():
        return
    rows=samples(s,level)
    files,checks={},{}
    for method in METHODS:
        model,arrays=fit_method(rows,method)
        weight=RUN/str(s)/f"upper-{method}-{level:03}.json.gz"
        c.gzip_write(weight,{str(k):v for k,v in model.items()})
        files[method]=dict(path=str(weight),sha256=r.train.sha(weight))
        checks[method]=held_probe(rows,arrays)
    store.freeze(p,dict(seed=s,level=level,weights=files,held=checks,fitting_turns=sum(
        z["features"] is not None and z["block"]%8!=0 for z in rows),protocol=r.train.sha(OUT/"upper-protocol.json")))


def fixture():
    pair=load_arrays({2:[dict(intercept=[.82,-.1,.3,-.2,.23])]*2})[2]
    action,uplift=predict(pair,np.zeros(3))
    assert action==0 and np.isclose(uplift,.82-np.dot(trial.MASS,[0,.82,-.1,.3,-.2])+.23)
    assert predict([None,None],np.zeros(3))==(-1,0.)
    rng=np.random.default_rng(91)
    x=rng.normal(size=(40,3))
    y=np.zeros((40,5));y[:,0]=x[:,0]
    fitted=load_arrays({2:[regress(x,y,False)]*2})[2]
    assert predict(fitted,np.array([3.,0.,0.]))[0]==0 and predict(fitted,np.array([-3.,0.,0.]))[0]==-1


def run():
    for level in LEVELS:
        for s in trial.SEEDS:
            if trial.base.paused(): return
            if all(trial.receipt(s,i).exists() for i in trial.BLOCKS[:level]):
                fit_level(s,level)
    final={s:OUT/str(s)/"fit-128.json" for s in trial.SEEDS}
    if all(p.exists() for p in final.values()):
        store.freeze(OUT/"locked.json",{str(s):mix.read(p)["weights"] for s,p in final.items()})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","fit"))
    mode=cli.parse_args().mode
    fixture()
    protocol()
    if mode=="fit":
        with mix.research.run_lock(OUT):
            run()
