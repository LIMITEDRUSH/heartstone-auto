"""Fit source-balanced late warband archetypes and score legal recruitment from public cards."""
from collections import Counter
from hashlib import sha256

import numpy as np
import economic_stage_policy37 as stage

L = stage.L
NAMES = ("buy_fit", "keep_fit", "play_fit", "discover_fit", "refresh_if_no_fit", "make_space", "invest_if_no_fit")
SCALE = np.array([1.25, 1., 1., 1., .8, .75, .65])


def posterior(logits):
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def train_prior(raw, catalog, seed):
    sources = sorted(raw["source_games"], key=lambda s: sha256(("warband-patterns-37/"+s).encode()).digest())
    held = set(sources[::5])
    rows = []
    coverage = Counter()
    normal = {k:(v.get("normal_id") or k) for k,v in catalog.by_id.items()}
    for r in raw["rows"]:
        if 7 <= r["turn"] <= 14:
            cards = sorted({normal[m["card"]] for m in r["minions"]})
            if len(cards) >= 2:
                rows.append((r["game"],cards))
                if r["game"] not in held:
                    coverage.update((r["game"],card) for card in cards)
    count = Counter(card for _,card in coverage)
    vocab = {card:i+1 for i,card in enumerate(sorted(card for card in count if count[card]>=3))}
    fit = [(s,[vocab[k] for k in cards if k in vocab]) for s,cards in rows if s not in held]
    fit = [(s,ids) for s,ids in fit if ids]
    x = np.zeros((len(fit),len(vocab)+1))
    for i,(_,ids) in enumerate(fit):
        x[i,ids] = 1
    sizes = Counter(s for s,_ in fit)
    w = np.array([1/sizes[s] for s,_ in fit]); w *= len(w)/w.sum()
    marginal = (w@x)+.5
    marginal /= marginal.sum()
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x),12,replace=False)] + 5*marginal
    dist = centers/centers.sum(axis=1,keepdims=True)
    pi = np.ones(12)/12
    for _ in range(60):
        membership = posterior(np.log(pi) + x @ np.log(dist).T)*w[:,None]
        centers = membership.T @ x + 30*marginal
        dist = centers/centers.sum(axis=1,keepdims=True)
        pi = membership.sum(0)+1
        pi /= pi.sum()
    # A held source contributes once to the average. An unseen target is reported as unsupported.
    per_source = {}
    skipped = 0
    joint = (x*w[:,None]).T@x
    freq = (w@x)
    assoc = np.clip(np.log((joint+2)/(np.outer(freq,freq)/w.sum()+2)),-2.,2.)*joint/(joint+5)
    for s,cards in rows:
        if s not in held:
            continue
        ids = [vocab[k] for k in cards if k in vocab]
        skipped += len(cards)-len(ids)
        if len(ids)<2:
            skipped += len(ids)
            continue
        for k in ids:
            context = [j for j in ids if j!=k]
            pred = posterior(np.log(pi)+np.log(dist[:,context]).sum(axis=1))@dist
            pair = posterior(np.log(marginal)+assoc[context].sum(0))
            probs = np.stack((marginal,pair,pred,(pred+pair)/2))
            probs[:,[0,*context]] = 0
            probs /= probs.sum(1,keepdims=True)
            per_source.setdefault(s,[]).append((-np.log(probs[:,k])).tolist())
    nll = np.mean([np.mean(v,axis=0) for v in per_source.values()],axis=0)
    return dict(seed=seed,fit_sources=sorted(sizes),held_sources=sorted(held),vocab=vocab,
                probabilities=dist.tolist(),prior=pi.tolist(),marginal=marginal.tolist(),
                evidence=dict(held_scored_sources=len(per_source),held_targets=sum(map(len,per_source.values())),
                    excluded_held_targets=skipped,columns=["marginal","pair","mixture","blend"],held_source_equal_nll=nll.tolist()))


class Patterns:
    def __init__(self, fit, catalog):
        self.index = np.zeros(max(catalog.cards)+1,int)
        for k,r in catalog.cards.items():
            self.index[k] = fit["vocab"].get(r.get("normal_id") or r["id"],0)
        self.log_prior = np.log(fit["prior"])
        self.ratio = np.asarray(fit["probabilities"]).T / np.asarray(fit["marginal"])[:,None]
        self.ratio[0] = 1.
        self.log_ratio = np.log(self.ratio)

    def values(self, cards):
        def ids(zone):
            return self.index[cards[:,slice(*L.C[zone])]]
        b = ids("board")
        # Contribute each supported identity once, as in the training boards.
        unique = (b[:,:,None]==b[:,None,:]) & np.tril(np.ones((L.N_BOARD,L.N_BOARD),bool),-1)
        context = self.log_prior + (self.log_ratio[b]*(~unique.any(2))[:,:,None]).sum(axis=1)
        post = posterior(context)
        def values(zone):
            return np.clip(np.log(np.einsum("bik,bk->bi",self.ratio[ids(zone)],post)),-2.,2.)
        # A unit's sale score must not use its own presence as evidence for retaining it.
        leave = posterior(context[:,None,:]-self.log_ratio[b])
        board = np.clip(np.log((self.ratio[b]*leave).sum(axis=2)),-2.,2.)
        return board,values("shop"),values("hand"),values("choice")


class Policy:
    def __init__(self, economic, patterns, params, record=False):
        self.economic = economic
        self.patterns = patterns
        self.params = np.atleast_2d(params)
        self.record = record
        self.changes = Counter()

    def __call__(self, f, cards, logits, lanes):
        scores = self.economic(f,cards,logits,lanes)
        active = np.flatnonzero((f[:,0]>=.249)&(f[:,10]>=.32))
        if not len(active):
            return scores
        q = scores[active].copy()
        default = q.argmax(1) if self.record else None
        n = len(active)
        w = np.broadcast_to(self.params,(n,len(NAMES))) if len(self.params)==1 else self.params[lanes[active]]
        board,shop,hand,choice = self.patterns.values(cards[active])
        def zone(k,size):
            return f[active,slice(*L.F[k])].reshape(n,-1,size)
        offer,held = zone("shop",L.ITEM_F),zone("hand",L.ITEM_F)
        full = (zone("board",L.MINION_F)[:,:,0]>0).all(1)
        # Potential openings after one sale use only public price, occupancy, and visible hand/offer.
        possible = (offer[:,:,1]>0)&(offer[:,:,3]==0)&(5*offer[:,:,2]<=10*f[active,7,None]+full[:,None]+.0001)
        fit = np.maximum(0,np.where(possible,shop,-2).max(1))
        in_hand = np.maximum(0,np.where(held[:,:,1]>0,hand,-2).max(1))
        margin = np.clip(np.maximum(fit,in_hand)[:,None]-board,0,2)
        q[:,L.A_BUY:L.A_SELL] += shop*w[:,0,None]
        q[:,L.A_SELL:L.A_ACTIVATE] += -board*w[:,1,None]+full[:,None]*margin*w[:,5,None]
        q[:,L.A_PLAY:L.A_MAGNETIZE] += np.repeat(hand*w[:,2,None],L.N_POS,axis=1)
        q[:,L.A_CHOOSE:L.A_PLAY] += choice*w[:,3,None]
        scarce = np.maximum(0,.75-fit)
        q[:,L.A_REFRESH] += w[:,4]*scarce*(f[active,7]>=.399)
        q[:,L.A_UPGRADE] += w[:,6]*scarce*(f[active,11]>0)
        if not np.array_equal(np.isfinite(scores[active]),np.isfinite(q)):
            raise ValueError("Archetype advice changed legality")
        scores[active] = q
        if self.record:
            chosen = q.argmax(1)
            self.changes.update(map(int,chosen[chosen!=default]))
        return scores
