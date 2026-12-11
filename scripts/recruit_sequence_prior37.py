"""Fit conditional operation sequences only from already-admitted training demonstrations."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from bgagent import layout as L

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/curriculum-37.2/partial-behavior-offline-2026-12-11/prepared"
FAMILIES = ("buy_minion","buy_spell","play_minion","cast_spell","sell","refresh")
TURNS = (2,3,4,5,7,8,10)


def pairs():
    rows = json.loads((DATA/"train-rows.json").read_bytes())
    with np.load(DATA/"train-tensors.npz") as arrays:
        states, history, lengths = (arrays[k] for k in ("step_ids","history","lengths"))
    if len(set(r["decision_id"] for r in rows)) != len(rows) or len(rows) != len(lengths):
        raise ValueError("Invalid original training partition")
    result = []
    for j, (r,ids,n) in enumerate(zip(rows,history,lengths,strict=True)):
        if (r["turn"] not in TURNS or n<2 or r["family"] not in FAMILIES or r["previous_family"] not in FAMILIES):
            continue
        prev, cur = ids[n-2:n]
        if cur!=j+1 or rows[prev-1]["decision_id"]!=r["history"][-2] or rows[prev-1]["family"]!=r["previous_family"] or rows[prev-1]["source_game"]!=r["source_game"]:
            raise ValueError("Previous operation alignment or source mismatch")
        t,tier=map(int,states[cur,:2])
        if t!=r["turn"] or states[prev,0]!=t or not 1<=tier<=6:
            continue
        result.append((r["source_game"],t,tier,FAMILIES.index(r["previous_family"]),FAMILIES.index(r["family"])))
    return result


def estimate(fit, scrambled, seed):
    fit=list(fit)
    if scrambled:
        # Keep source, turn, tier, both marginals and current label in place.
        groups=defaultdict(list)
        for j,row in enumerate(fit):
            groups[row[:3]].append(j)
        rng=np.random.default_rng(seed)
        for indices in groups.values():
            previous=rng.permutation([fit[j][3] for j in indices])
            for j,p in zip(indices,previous,strict=True):
                fit[j]=(*fit[j][:3],int(p),fit[j][4])
    counts=Counter(row[0] for row in fit)
    cells=np.zeros((11,7,6,6))
    for s,t,tier,p,a in fit:
        cells[t,tier,p,a]+=len(fit)/(len(counts)*counts[s])
    marginal=cells.sum(axis=2)
    # Turn+tier falls back through turn to the global family distribution.
    global_prior=(1+marginal.sum(axis=(0,1)))/(6+marginal.sum())
    by_turn=marginal.sum(axis=1)+12*global_prior
    by_turn/=by_turn.sum(1,keepdims=True)
    base=marginal+12*by_turn[:,None,:]
    base/=base.sum(2,keepdims=True)
    cond=cells+12*base[:,:,None,:]
    cond/=cond.sum(3,keepdims=True)
    return base,cond


def fit_prior():
    rows=pairs()
    sources=sorted({r[0] for r in rows},key=lambda s:sha256(("sequence-transfer37/"+s).encode()).digest())
    held=set(sources[::5])
    train=[r for r in rows if r[0] not in held]
    test=[r for r in rows if r[0] in held]
    base,cond=estimate(train,False,0)
    sham_base,sham=estimate(train,True,919837)
    if not np.allclose(base,sham_base):
        raise ValueError("Sham changed current operation marginals")
    nll=defaultdict(list)
    for s,t,tier,p,a in test:
        nll[s].append(-np.log([base[t,tier,a],cond[t,tier,p,a],sham[t,tier,p,a]]))
    source_values={s:np.mean(v,axis=0).tolist() for s,v in nll.items()}
    scores=np.mean(list(source_values.values()),axis=0)
    ratios={key:np.clip(np.log(table/base[:,:,None,:]),-2,2).tolist() for key,table in (("ordered",cond),("sham",sham))}
    return dict(fit_sources=sorted(set(sources)-held),held_sources=sorted(held),fit_pairs=len(train),held_pairs=len(test),
                source_nll=source_values,nll_order=["turn_and_tier","ordered","sham"],source_equal_nll=scores.tolist(),
                enough=len(sources)-len(held)>=50 and len(held)>=16 and bool(scores[1]<min(scores[0],scores[2])),ratios=ratios)


def family_table(f):
    n=len(f)
    k=np.full((n,L.A_MOVE+L.N_BOARD*L.N_BOARD),-1,dtype=np.int8)
    shop=f[:,slice(*L.F["shop"])].reshape(n,L.N_SHOP,L.ITEM_F)
    hand=f[:,slice(*L.F["hand"])].reshape(n,L.N_HAND,L.ITEM_F)
    k[:,L.A_REFRESH]=5
    k[:,L.A_BUY:L.A_SELL]=np.where(shop[:,:,1]>0,0,1)
    k[:,L.A_SELL:L.A_ACTIVATE]=4
    k[:,L.A_PLAY:L.A_MAGNETIZE]=np.repeat(np.where(hand[:,:,1]>0,2,3),L.N_POS,axis=1)
    # Separate native Magnetize/activate/target/choices have no verified match.
    return k


class Policy:
    def __init__(self,economic,ratio,params,size):
        self.economic=economic
        self.ratio=np.asarray(ratio)
        self.weights=np.atleast_2d(params)
        self.current_turn=np.full(size,-1)
        self.previous=np.full(size,-1)
        self.changed=np.zeros(size,int)
        self.support=np.zeros(size,int)

    def __call__(self,f,cards,raw,lanes):
        scores=self.economic(f,cards,raw,lanes)
        before=scores.argmax(1)
        table=family_table(f)
        if table.shape!=scores.shape:
            raise ValueError("Native action layout differs from the documented 245 actions")
        turn=np.rint(f[:,0]*20).astype(int)
        tier=np.rint(f[:,10]*6).astype(int)
        old=self.previous[lanes]
        ordinary=f[:,L.F["pending"][0]]>0
        active=np.flatnonzero(np.isin(turn,TURNS)&(self.current_turn[lanes]==turn)&(old>=0)&ordinary)
        if len(active):
            legal=np.isfinite(scores[active])&(table[active]>=0)
            groups=np.stack([(legal&(table[active]==j)).any(1) for j in range(6)],axis=1)
            active=active[groups.sum(1)>=2]
        if len(active):
            g=table[active]
            chosen_lanes=lanes[active]
            w=np.broadcast_to(self.weights,(len(active),self.weights.shape[1])) if len(self.weights)==1 else self.weights[chosen_lanes]
            board=f[active,slice(*L.F["board"])].reshape(len(active),L.N_BOARD,L.MINION_F)
            strength=w[:,0]+w[:,1]*(turn[active]>=7)+w[:,2]*(board[:,:,0].sum(1)>=7)
            delta=self.ratio[turn[active],tier[active],old[active]]
            adjustment=strength[:,None]*np.take_along_axis(delta,g.clip(min=0),axis=1)
            # Preserve total stochastic mass of the eligible actions at the
            # economic actor's sampling temperature. Preserve every unsupported
            # logit and every within-family entity/placement logit difference.
            legal=(g>=0)&np.isfinite(scores[active])
            old_logits=np.where(legal,scores[active]/.5,-np.inf)
            new_logits=old_logits+adjustment
            def norm(z):
                m=z.max(1,keepdims=True)
                return m+np.log(np.exp(z-m).sum(1,keepdims=True))
            shift=norm(new_logits)-norm(old_logits)
            scores[active]+=np.where(legal,.5*(adjustment-shift),0.).astype(scores.dtype)
            self.support[chosen_lanes]+=1
        chosen=scores.argmax(1)
        self.changed[lanes]+=(before!=chosen)
        self.current_turn[lanes]=turn
        self.previous[lanes]=np.where(ordinary,table[np.arange(len(f)),chosen],-1)
        return scores
