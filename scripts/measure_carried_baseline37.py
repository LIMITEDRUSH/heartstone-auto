"""Measure the frozen training baseline on entire affected recruit windows of held native trajectories."""
import gzip
import json
from pathlib import Path

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze


def read(path):
    return json.loads(path.read_bytes())


def block(seed,i,models):
    qualified=BASE/"central-critic-qualification-v1"/str(seed)/f"block-{i:03d}.json.gz"
    games=json.loads(gzip.decompress(qualified.read_bytes()))
    src=BASE/"goal-conditioned-recruit-v1"/str(seed)/f"block-{i:03d}.json"
    meta=read(src);arrays=Path(meta["arrays"])
    if digest(arrays)!=meta["sha256"]:raise ValueError("Archived probabilities changed")
    with np.load(arrays) as data:
        tag=data["tag"];use=(data["side"]==0)&(tag[:,1]>=6)&(tag[:,1]<=13)
        lane,turn,step=tag[use].T;action=data["act"][use].astype(int)
        logits=data["reference"][use].astype(np.float64)
    prob=np.exp(logits-logits.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    score=-prob
    score[np.arange(len(score)),action]+=1.
    norm=(score*score).sum(1)
    result=[];roots=[]
    for j,g in enumerate(games):
        u=-g["rank"]+2.1*(g["rank"]==1)
        contrib=np.zeros((2,score.shape[1]))
        sums=np.zeros((3,2));counts=np.zeros(3,int)
        for anchor in g["states"]:
            t,k=anchor["turn"],anchor["index"]
            at=(lane==j)&(turn==t)&(step==k)
            if at.sum()!=1 or not np.isclose(norm[at][0],anchor["score_norm2"]):
                raise ValueError("Anchor and flat score disagree")
            bins=[at,(lane==j)&(turn==t)&(step>k),(lane==j)&(turn==t+1)]
            errors=[]
            for role in ("public","central"):
                v=np.array(anchor["public"]+(anchor["private"] if role=="central" else [0.]*len(anchor["private"])))
                x=np.r_[1.,v,v*v]
                w=models[role].reshape(4,len(x))[(t-6)//2]
                errors.append(u-float(np.clip(x@w,-8.,1.1)))
            errors=np.array(errors)
            for n,mask in enumerate(bins):
                counts[n]+=int(mask.sum())
                sums[n]+=norm[mask].sum()*errors**2
                contrib+=errors[:,None]*score[mask].sum(0)
        # These blocked windows are disjoint. A missed new anchor expires by the end of its predecessor's T+1.
        if counts.sum()>(lane==j).sum():raise ValueError("Counted a decision twice")
        result.append((sums,counts,contrib))
        roots.append(g["root"])
    return roots,result


def metrics(studies):
    items=[x for block in studies for x in block]
    sums,counts,grad=map(np.stack,zip(*items,strict=True))
    # The reference observations within a given source block share a fixed field.
    # Use a separate within-block mean for the shared action-bias score estimator.
    chunks=[slice(i*32,(i+1)*32) for i in range(len(studies))]
    if any(len(x)!=32 for x in studies):raise ValueError("Unbalanced held field")
    group=np.arange(len(items)).reshape(-1,32)
    def statistic(ix):
        m=ix.ravel()
        parts=[]
        for j in range(4):
            num=sums[m].sum(1) if j==3 else sums[m,j]
            den=counts[m].sum(1) if j==3 else counts[m,j]
            ok=den>0
            parts.append(np.mean(num[ok]/den[ok,None],axis=0))
        # Trace of the within-block sample covariance, per full assigned origin.
        # This measures only the affected additive flat action-bias coordinates.
        vectors=grad[ix];delta=vectors-vectors.mean(1,keepdims=True)
        parts.append((delta**2).sum((0,1,3))/(len(chunks)*31))
        return np.array(parts)
    # Bootstrap sufficient statistics instead of copying large root x action matrices on each draw.
    raw=statistic(group)
    rng=np.random.default_rng(732915)
    ci=[]
    norm=np.einsum("nra,nra->nr",grad,grad)
    per=[]
    for j in range(4):
        num=sums.sum(1) if j==3 else sums[:,j]
        den=counts.sum(1) if j==3 else counts[:,j]
        per.append(np.divide(num,den[:,None],out=np.zeros_like(num),where=(den>0)[:,None]))
    per=np.stack(per,axis=1)
    mask=np.column_stack((counts>0,counts.sum(1)>0))
    for _ in range(800):
        weights=np.stack([rng.multinomial(32,np.repeat(1/32,32)) for _ in chunks])
        w=weights.ravel()
        scored=np.einsum("n,njk->jk",w,per)/np.maximum(w@mask,1)[:,None]
        means=np.einsum("bn,bnra->bra",weights,grad.reshape(len(chunks),32,2,-1))/32
        var=(w@norm-32*(means**2).sum((0,2)))/(len(chunks)*31)
        scored=np.vstack((scored,var))
        ci.append(1-scored[:,1]/scored[:,0])
    return dict(assigned=len(items),represented=mask.sum(0).tolist(),decisions=counts.sum(0).tolist(),
        public=raw[:,0].tolist(),central=raw[:,1].tolist(),reduction=(1-raw[:,1]/raw[:,0]).tolist(),
        interval=np.quantile(ci,[.025,.975],axis=0).T.tolist())


def main():
    original=BASE/"central-critic-qualification-v1"
    out=BASE/"asymmetric-baseline-ppo-v1"/"carry-evidence"
    out.mkdir(parents=True,exist_ok=True)
    parts=read(original/"protocol.json")["parts"][1];locked=read(original/"locked.json")
    freeze(out/"protocol.json",dict(code=digest(Path(__file__)),training=digest(out.parent/"protocol.json"),
        estimates=digest(original/"locked.json"),held=parts,columns=["anchor","later_same_turn","following_turn",
        "all_affected","sum_action_bias_within_block_covariance_trace"],interpretation="Side 0 ordinary Gen24 held games. Score the already fixed PPO carry rule, without fitting or choosing interventions. Single-step statistics are root-equal weighted residual second moments. The last statistic is the variance trace of the sum of affected-turn contributions in 245 shared native action-bias coordinates, centered within original blocks. Omits cross terms with unaffected decisions and full-network gradients. Intervals resample roots within blocks. Development diagnostics only; no change to training or acceptance."))
    result={}
    for seed in (19001,29003):
        models={role:np.array(w)[:,0] for role,w in locked[str(seed)].items()}
        figures=[];origins=set()
        for i in parts:
            roots,values=block(seed,i,models)
            if origins.intersection(roots) or len(set(roots))!=32:raise ValueError("Repeated origin")
            origins.update(roots);figures.append(values)
        result[seed]=metrics(figures)
    freeze(out/"results.json",result)


if __name__=="__main__":main()
