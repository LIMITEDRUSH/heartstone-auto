"""Learn which earlier unit identities reappear in the same verified rival's later board."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import learn_native_play_effects37 as effects
import qualify_rival_persistence37 as linkage

r,np,c,mix,store=effects.r,effects.np,effects.c,effects.mix,effects.store
OUT=mix.research.OUT/"linked-unit-retention-v1"


def load(bank,cat,raw,halves):
    boards=defaultdict(dict);index=Counter()
    for row in raw["rows"]:
        t=row["turn"];entry=bank[t][index[t]];index[t]+=1
        if entry["source_hero"]!=row["hero"] or len(entry["board"])!=len(row["minions"]):
            raise ValueError("Catalog roster mapping changed")
        src=row["source_game"]
        lineup=[]
        for m in entry["board"]:
            card=m["card"]+1
            base=cat.cards[card].get("normal_id") or cat.cards[card]["id"]
            lineup.append(dict(base=base,card=card,tier=cat.cards[card]["tier"],gold=m["golden"],
                atk=m["atk"],hp=m["hp"]))
        if t in boards[src]:raise ValueError("Duplicate bank row at a source turn")
        boards[src][t]=lineup
    pairs={}
    for s in sum(halves,[]):
        linked=mix.read(linkage.OUT/"links"/(s+".json"))
        pairs[s]=[(a["turn"],b["turn"]) for i,a in enumerate(linked) for b in linked[i+1:]
            if isinstance(a["seat_or_reason"],int) and a["seat_or_reason"]==b["seat_or_reason"] and 2<=b["turn"]-a["turn"]<=6]
    return boards,pairs


def marginal(boards,sources):
    counts=[Counter() for _ in range(3)];totals=[0,0,0]
    for s in sources:
        for t,rows in boards[s].items():
            if 5<=t<=14:
                band=int(np.digitize(t,[8,11]));totals[band]+=1
                counts[band].update({m["base"] for m in rows})
    return counts,totals


def features(board,enc,prior,turn):
    ids=np.array([m["card"] for m in board])
    words=enc.words[ids];races=enc.tribes[ids]
    body=np.array([m["atk"]+m["hp"] for m in board])
    out={}
    for i,m in enumerate(board):
        base=m["base"]
        # Multiple copies form one identity. Use the highest-body earlier copy,
        # then its earlier board order on a tie; the later roster is unavailable.
        if base in out and out[base][0]>=body[i]:continue
        matching=(races*races[i]).any(1)
        p=[(counts[base]+.5)/(n+1) for counts,n in zip(*prior,strict=True)]
        common=[np.log1p(m["atk"])/5,np.log1p(m["hp"])/5,body[i]/max(1,body.sum()),
            body[i]/max(1,body.max()),float(m["gold"]),m["tier"]/6,
            sum(x["base"]==base for x in board)/3, (matching.sum()-int(matching[i]))/6,
            *[np.log(v)/5 for v in p],np.log(p[2]/p[0])/4]
        peers=(words.sum(0)-words[i])/6
        # Same current board available to both fits. New channels ask whether
        # the candidate's printed role changes its retention relative to peers.
        cross=np.outer(words[i][[0,1,2,3,4,5,7,9,10,15,16]],peers[[0,2,3,4,5,9,10,15,16]])
        rich=np.r_[common,words[i],words[i]*(turn-9)/5,cross.ravel()]
        out[base]=(body[i],np.asarray(common),rich)
    return out


def examples(boards,pairs,sources,enc,prior,role):
    out={}
    for s in sources:
        matches=[]
        for a,b in pairs[s]:
            fs=features(boards[s][a],enc,prior,a)
            present={m["base"] for m in boards[s][b]}
            yes=[v[role] for k,v in fs.items() if k in present]
            no=[v[role] for k,v in fs.items() if k not in present]
            if yes and no:matches.append(np.asarray([x-y for x in yes for y in no]))
        if matches:out[s]=matches
    return out


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))


def fit(groups):
    matrices=[];ws=[]
    for matches in groups.values():
        for x in matches:
            matrices.append(x)
            ws.extend([1/(len(groups)*len(matches)*len(x))]*len(x))
    x=np.concatenate(matrices);w=np.asarray(ws)
    coef=np.zeros(x.shape[1]);ridge=.025
    for _ in range(12):
        prob=sigmoid(x@coef)
        gradient=x.T@(w*(prob-1))+ridge*coef
        hessian=x.T@((w*prob*(1-prob))[:,None]*x)+ridge*np.eye(len(coef))
        coef-=np.linalg.solve(hessian,gradient)
    if not np.all(np.isfinite(coef)):raise ValueError("Invalid retention coefficients")
    return coef


def evaluate(groups,coef):
    return {s:np.mean([np.array([np.logaddexp(0,-(x@coef)).mean(),
        ((x@coef>0).astype(float)+.5*(x@coef==0)).mean()]) for x in matches],axis=0) for s,matches in groups.items()}


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if not mix.read(linkage.OUT/"results.json")["qualified"]:raise ValueError("Opponent linkage not qualified")
        halves=mix.read(linkage.OUT/"protocol.json")["halves"]
        engine,bank,cat,_,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),encoder=r.train.sha(Path(effects.__file__)),
            evidence=r.train.sha(linkage.OUT/"results.json"),bank=ref["replay_banks"]["warmstart"],halves=halves,
            question="Economic and recurrent policies actually buy, deploy and replace after investing, yet terminal gains remain mixed. Can verified paired snapshots of the same opposing seat provide a source-held public signal about which earlier units persist in a developing composition, beyond simple size, premium, tier, tribal fit and per-period population frequencies?",
            sample="Fixed prior halves excluding two engineering recordings. 144 available same-seat pairs across 86 sources, 2..6 rounds apart at T5..14. Compare each earlier distinct normalized card identity represented later with each absent one; all-present/all-absent transitions have no within-board comparison and remain counted. Goldens share a base identity, reappearance does not prove original instance retention, a sale, purchase, optimality or reward. Both snapshots at admitted combat setup, other game components unobserved.",
            models="Source, then transition, then candidate pair equal weight. Pairwise logistic no intercept, ridge .025, 12 Newton updates. SIMPLE uses only earlier atk, hp, body shares, premium, printed tier, copies, tribemates and train-only time-band appearance frequencies. RICH adds existing printed mechanic features, mechanics by turn and interactions with earlier peers' mechanics. Neither reads later board, opponent ID, human identity, future rank or strength at inference. Two reciprocal source-held fits; lock both before assessment.",
            gate="Each half >=24 sources with informative pairs; mechanics must improve source-equal held pair NLL by >=.01 in each and attain pair accuracy >=.55 in both. Combined paired source bootstrap (stratified by half, 6000) lower 95% bound on NLL improvement >0. A pass only qualifies checking the score against real existing native replacement interventions before proposing policy learning. Do not produce sell/upgrade labels from the recordings." ))
        if mode=="register":return
        boards,pairs=load(bank,cat,raw,halves);enc=effects.Encoder(cat)
        locks={};priors=[]
        for i,train in enumerate(halves):
            prior=marginal(boards,train);priors.append(prior)
            locks[str(i)]={str(role):fit(examples(boards,pairs,train,enc,prior,role)).tolist() for role in (1,2)}
        store.freeze(OUT/"locked.json",locks)
        results=[];vectors=[]
        for i,train in enumerate(halves):
            held=halves[1-i];metrics=[]
            for role in (1,2):
                groups=examples(boards,pairs,held,enc,priors[i],role)
                metrics.append(evaluate(groups,np.asarray(locks[str(i)][str(role)])))
            if metrics[0].keys()!=metrics[1].keys():raise ValueError("Test source mismatch")
            x=np.array([[a[s] for a in metrics] for s in metrics[0]])
            delta=x[:,0,0]-x[:,1,0];vectors.append(delta)
            results.append(dict(fit_half=i,held_sources=len(x),transitions=sum(len(pairs[s]) for s in held),
                informative_transitions=sum(map(len,groups.values())),compared_pairs=sum(len(x) for g in groups.values() for x in g),
                simple_nll_accuracy=x[:,0].mean(0).tolist(),rich_nll_accuracy=x[:,1].mean(0).tolist(),
                nll_improvement=float(delta.mean()),rows={s:x[j].tolist() for j,s in enumerate(groups)}))
        rng=np.random.default_rng(428711);n=sum(map(len,vectors))
        boot=sum(v[rng.integers(len(v),size=(6000,len(v)))].sum(1) for v in vectors)/n
        ci=np.quantile(boot,[.025,.975]).tolist()
        passed=all(x["held_sources"]>=24 and x["nll_improvement"]>=.01 and x["rich_nll_accuracy"][1]>=.55 for x in results) and ci[0]>0
        store.freeze(OUT/"results.json",dict(folds=results,source_pooled_nll_improvement=float(np.concatenate(vectors).mean()),
            pooled_source_ci=ci,qualifies=bool(passed)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","run"))
    main(cli.parse_args().mode)
