"""Fit a public warband-strength potential to previously measured native combat outcomes."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]/"results/curriculum-37.2/policy-research"
DATA = BASE/"sale-combat-v1"
OUT = BASE/"warband-combat-potential-v1"
SEEDS = (19001,29003)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(path, obj):
    blob = json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode()+b"\n"
    if path.exists():
        if json.loads(path.read_bytes())!=json.loads(blob):
            raise ValueError(f"Frozen file differs: {path}")
        return
    temp = path.with_suffix(".partial")
    temp.write_bytes(blob)
    temp.replace(path)


def vectors(turn, body, minions, cards, vocabulary):
    n = len(body)
    power = np.log1p(body.sum())
    largest = np.log1p(body.max(initial=0))
    # Both models get a nonlinear raw-stat curve and an independent turn intercept.
    simple = [n/7,power,largest,power**2/15,power*turn/10]
    simple.extend(float(turn==t) for t in range(5,14))
    # Existing row encoder put encoded ATK and HP first, then tier and slot.
    # The stored encoder concatenates seven equally sized blocks after its six scalars.
    flag_width, remainder = divmod(minions.shape[1]-6,7)
    if remainder or flag_width<1:
        raise ValueError("Unexpected stored minion feature contract")
    flags = minions[:,6:6+flag_width]
    bounded_power = np.log1p(body)[:,None]/5
    both = np.minimum(minions[:,0],minions[:,1])
    detail = np.r_[simple, minions[:,4].sum(), both.mean(), both.max(),
                   flags.sum(0), (flags*bounded_power).sum(0), (flags*bounded_power).max(0)]
    counts = Counter(cards)
    return np.asarray(simple), np.r_[detail,[counts.get(k,0) for k in vocabulary]]


def fit(x, y, weights, ridge):
    weights = weights/weights.mean()
    mu = np.average(x,axis=0,weights=weights)
    sd = np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=weights)),0.25)
    z = np.column_stack((np.ones(len(x)),np.clip((x-mu)/sd,-6,6)))
    w = np.zeros(z.shape[1])
    penalty = ridge*weights.sum()*np.eye(len(w))
    penalty[0,0] = 0.
    for _ in range(16):
        q = 1/(1+np.exp(-np.clip(z@w,-25,25)))
        grad = z.T@(weights*(q-y))+penalty@w
        h = (z.T*(weights*q*(1-q)))@z+penalty
        step = np.linalg.solve(h,grad)
        w -= step
        if np.max(np.abs(step))<1e-7:
            break
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=w.tolist())


def predict(x, model):
    z = np.clip((x-model["mean"])/model["scale"],-6,6)
    w = np.asarray(model["weights"])
    return 1/(1+np.exp(-np.clip(w[0]+z@w[1:],-25,25)))


def read_rows(seed, roster):
    pools = {"fit":[], "held":[]}
    for i in range(1,61):
        path = DATA/str(seed)/f"block-{i:03d}.json.gz"
        with gzip.open(path) as f:
            part = json.load(f)
        key = part["partition"]
        for r in part["rows"]:
            if not all(roster[s]==key for s in (r["own_source"],r["opposing_source"])):
                raise ValueError("Train/held source mismatch")
            pools[key].append(r)
    return pools


def train(seed,roster):
    pools = read_rows(seed,roster)
    seen = defaultdict(set)
    for r in pools["fit"]:
        for k in r["cards"]:
            seen[k].add(r["own_source"])
    vocab = sorted(k for k,sources in seen.items() if len(sources)>=5)
    design = [[],[]]
    y,weights = [],[]
    source_roots = Counter(r["own_source"] for r in pools["fit"])
    for r in pools["fit"]:
        full = np.asarray(r["body"]),np.asarray(r["x"]),np.asarray(r["cards"])
        n = len(full[0])
        for i,target in enumerate([r["full"],*r["leave_one_out"]]):
            keep = np.arange(n)!=i-1
            features = vectors(r["turn"],*(v[keep] for v in full),vocab)
            for a,v in zip(design,features,strict=True):
                a.append(v)
            y.append(target)
            weights.append(1/(source_roots[r["own_source"]]*(n+1)))
    models = [fit(np.asarray(x),np.asarray(y),np.asarray(weights),.012) for x in design]
    held = []
    for r in pools["held"]:
        xx = vectors(r["turn"],np.asarray(r["body"]),np.asarray(r["x"]),np.asarray(r["cards"]),vocab)
        q = [float(predict(x,m)) for x,m in zip(xx,models,strict=True)]
        held.append(dict(own=r["own_source"],opponent=r["opposing_source"],key=r["key"],
                         turn=r["turn"],target=r["full"],simple=q[0],full=q[1]))
    grouped = defaultdict(list)
    for h in held:
        grouped[h["own"]].append([(h[m]-h["target"])**2 for m in ("simple","full")])
    score = np.array([np.mean(x,axis=0) for x in grouped.values()])
    gain = score[:,0]-score[:,1]
    ci = np.quantile(np.random.default_rng(seed).choice(gain,(10000,len(gain))).mean(1),[.025,.975])
    return dict(seed=seed,fit_sources=len(source_roots),held_sources=len(grouped),fit_roots=len(pools["fit"]),
                held_full_boards=len(held),simple_mse=float(score[:,0].mean()),full_mse=float(score[:,1].mean()),
                source_equal_error_reduction=float(gain.mean()),own_source_95=ci.tolist(),
                fit_members=len(y),vocab=vocab,models=models,held_predictions=held)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parent = json.loads((DATA/"protocol.json").read_bytes())
    files = [DATA/str(s)/f"block-{i:03d}.json.gz" for s in SEEDS for i in range(1,61)]
    freeze(OUT/"protocol.json",dict(source=digest(DATA/"protocol.json"),code=digest(Path(__file__)),
        archives={str(f.relative_to(DATA)):digest(f) for f in files},seeds=list(SEEDS),
        question="Can an entire board's public cards and combat attributes predict its native win plus half-tie score against an independently sampled training opponent better than a nonlinear attack/health, board size and turn predictor?",
        design="Reuse only the previous 102 fit and 27 held training sources. Both physical sides belong to their respective partition. Training includes full and leave-one-out outcomes with equal aggregate weight per source and root. Test once on full held rosters only, equal own source, conditional on opposing sample. Two independent fits. Ridge binomial model on fractional combat outcome; same regularization .012 and preprocessing for both. Card vocabulary from >=5 fit sources. Zero new native combats or full games.",
        contract="No enemy features, future, player identity, file IDs or recorded placement in the predictor. Target approximates board-only combat performance in the prior neutral synthetic context. No purchase, sale, upgrade or whole-game value label.",
        gate="Advance only if both full models lower held own-source equal mean squared error vs simple model. Before using any new potential for training, verify it on natural native policy boards and independent combat streams. Nothing from the previous sale proxy is deployed."))
    results = {}
    for s in SEEDS:
        f = OUT/f"fit-{s}.json"
        if not f.exists():
            freeze(f,train(s,parent["original_training_only_source_split"]))
        r=json.loads(f.read_bytes())
        results[s]={k:v for k,v in r.items() if k not in ("vocab","models","held_predictions")}
        print(s,results[s],flush=True)
    freeze(OUT/"results.json",dict(by_seed=results,passed_first_screen=all(v["source_equal_error_reduction"]>0 for v in results.values()),
        native_combat_simulations=0,full_games=0,ppo_updates=0))


if __name__=="__main__":
    main()
