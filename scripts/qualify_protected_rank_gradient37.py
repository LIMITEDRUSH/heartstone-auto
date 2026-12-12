"""Test an outcome-constrained local policy update on stored randomized normal-game scores."""
import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze

OUT=BASE/"protected-rank-gradient-v1"
ARCHIVE=BASE/"outcome-batch-support-v1"
SEEDS=(19001,29003)
NAMES=("rank_utility","better_rank","top_four","avoid_eighth","first")


def load(seed,idx):
    record=json.loads(gzip.decompress((ARCHIVE/str(seed)/f"gradient-{idx:03d}.json.gz").read_bytes()))
    score=np.asarray(record["score_difference"])
    a,b=np.asarray(record["ranks"])
    def utility(rank):
        return np.stack((-rank+2.1*(rank==1),-rank,rank<=4,rank!=8,rank==1),axis=1)
    outcome=utility(a)-utility(b)
    gradient=.5*outcome[:,:,None]*score[:,None,:]
    if score.shape!=(32,18) or len(set(record["roots"]))!=32 or not np.allclose(gradient[:,0],np.asarray(record["gradient"])[:,0],atol=1e-10):
        raise ValueError("Mismatch with the recorded likelihood-ratio estimator")
    return score,gradient,np.count_nonzero(outcome,axis=0)


def unit(x):
    n=np.linalg.norm(x)
    return x/n if n>1.e-10 else np.zeros_like(x)


def protected(g):
    # On the unit ball, the maximizer is in the target direction, on either
    # active constraint plane, or at their intersection (including zero).
    target=g[2];guards=g[[0,3]]
    choices=[np.zeros_like(target)]
    for n in (0,1,2):
        for combination in itertools.combinations(range(2),n):
            active=guards[list(combination)]
            projected=target if not n else target-active.T@np.linalg.lstsq(active.T,target,rcond=None)[0]
            candidate=unit(projected)
            if np.all(guards@candidate>=-1.e-10):choices.append(candidate)
    return max(choices,key=lambda x:float(target@x))


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((ARCHIVE/"protocol.json").read_bytes())
    fit,held=old["parts"]
    if set(fit)&set(held) or sorted(fit+held)!=list(range(48)):raise ValueError("Overlapping fit and held blocks")
    freeze(OUT/"protocol.json",dict(code=digest(Path(__file__)),archive=digest(ARCHIVE/"protocol.json"),
        sources={s:[digest(ARCHIVE/str(s)/f"gradient-{i:03d}.json.gz") for i in range(48)] for s in SEEDS},
        fit=fit,held=held,targets=NAMES,keys=SEEDS,
        question="Can emphasizing top four while protecting original utility and eighth-place risk yield a reproducible direction for a natural investment and operating policy? Current normal working reference is below the 50% top-four criterion. Earlier gradient comparison varied batch size at fixed outcome; survival splitting focused on crowns. Here the outcome objective changes.",
        data="Fixed stochastic Gen24, two independent action streams per ordinary start. 48 blocks of 32 pairs per seed on the 185-source bank and its fixed training subsets. Public action-score derivatives for six action families in three turn bands. Retain all roots including ties and no paid upgrade. Original archive already used for development; only a local gradient diagnostic. No new source, game, or claim about actual finite policy improvement.",
        fit_rule="Use original balanced first half to fit score-axis RMS (floor .1) and two unit directions. Original maximizes -rank+2.1*first. Protected maximizes top4 with nonnegative first-order original utility and avoid-eighth gradients. Euclidean unit ball after RMS preconditioning, exact active-plane solution, no tuned penalties. Never reward investment frequency.",
        screen="Use the original second half once without refit. For both seeds, held protected directional derivatives better-rank>0, top4>0, avoid-eighth>=0; protected-minus-original top4 must be positive in both and have a positive lower 95% held-block interval in at least one seed. No evidence requirement on sparse first wins here; retain them and the downstream original rank/crown/guard requirements. If failed, no full PPO run with this protection objective on that evidence.",
        stats="Mean of independent root score products then equal independent sampling blocks, stratified bootstrap across held blocks within fixed training field, 10000 resamples seed 186915. These are derivatives per unit small logit movement, not rank points from actually deployed candidates."))
    if mode=="register":return
    results={}; eligible=[]; supported=[]
    for s in SEEDS:
        archive=[load(s,i) for i in range(48)]
        scale=np.maximum(np.sqrt(np.mean(np.concatenate([archive[i][0] for i in fit])**2,axis=0)),.1)
        g=np.concatenate([archive[i][1] for i in fit]).mean(0)/scale
        baseline=unit(g[0]); constrained=protected(g)
        vectors=np.stack((baseline,constrained,constrained-baseline),axis=1)
        units=np.stack([archive[i][1].mean(0)/scale@vectors for i in held])
        rng=np.random.default_rng(186915)
        fields=np.array([0 if i%2==0 else 1+(i//2)%6 for i in held])
        draws=np.zeros((10000,5,3))
        for field in np.unique(fields):
            subset=units[fields==field]
            draws+=subset[rng.integers(len(subset),size=(10000,len(subset)))].sum(1)
        estimate=units.mean(0);interval=np.quantile(draws/len(held),[.025,.975],axis=0).transpose(1,2,0)
        eligible.append(bool(estimate[1,1]>0 and estimate[2,1]>0 and estimate[3,1]>=0 and estimate[2,2]>0))
        supported.append(bool(interval[2,2,0]>0))
        results[s]=dict(axes=old["axes"],rms=scale.tolist(),original=(baseline/scale).tolist(),
            protected=(constrained/scale).tolist(),direction_cosine=float(baseline@constrained),
            discordant_fit=np.sum([archive[i][2] for i in fit],0).tolist(),
            discordant_held=np.sum([archive[i][2] for i in held],0).tolist(),held_derivative=estimate.tolist(),
            interval=interval.tolist(),positive_point_screen=eligible[-1],positive_gain_lower_bound=supported[-1])
    freeze(OUT/"results.json",dict(columns=["original","protected","protected_minus_original"],rows=NAMES,
                                   by_seed=results,supports_new_training=all(eligible) and any(supported)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","run"))
    main(p.parse_args().mode)
