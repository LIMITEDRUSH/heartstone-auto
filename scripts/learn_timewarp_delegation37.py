"""Fit successive public Timewarp delegation decisions from the completed four-way factorial."""
from collections import Counter, defaultdict
from pathlib import Path

import check_routed_timewarp37 as visits
from fit_observed_acquisitions37 import CardFeatures

market, store, mix, np = visits.market,visits.store,visits.mix,visits.np
OUT = visits.OUT.parent/"learned-timewarp-visits-v1"
FRESH = tuple(1879735037+64*i for i in range(64))
BRANCH = {(False,False):"current",(False,True):"major",(True,False):"minor",(True,True):"both"}


def register():
    old=mix.read(visits.OUT/"results.json")
    if old["selected"] or old["equal"]["both"]["ci"][0]<=0:
        raise ValueError("Frozen evidence for conditional seasonal transfer not present")
    store.freeze(OUT/"protocol.json",dict(driver=market.r.train.sha(Path(__file__)),
        outcomes=market.r.train.sha(visits.OUT/"results.json"), source_design=market.r.train.sha(visits.OUT/"protocol.json"),
        seeds=market.SEEDS,fresh=FRESH,
        reason="Always delegating to the stronger ordinary trader at both visits had a positive 97.5% lower placement bound and positive points in both seeds, but missed .08 and lost firsts in 29003. Reuse the completed crossed native outcomes to learn when the current menu actually warrants delegation. Existing exposed outcomes now become development/fitting material. Results on these same roots cannot establish independent improvement.",
        action="At the first real disagreement in each visit, select which of the two trained shopping policies finishes the visit. Before then both agree. May select a different operator at T9 given the offers then visible and whether delegation actually changed a T6 action. Uses legal options, posted Chronum costs, printed card identities and abilities and the two public policy recommendations. No future offers, terminal, RNG, source ID or hidden rival at deployment. All other moves use the locked early1536 package.",
        fit="Use all archived 1024 roots/seed. Modulo four on the original block index: 0,1 fit T9, 2 fits T6, 3 is exposed internal validation. Keep all four endpoints of a root together. Fit T9 on observed continuation differences after both minor histories, with equal total weight per contributing origin. T6 target is the realized terminal difference between its two paths when T9 uses the previously fitted rule on each own later observation. U=4.5-rank+2.1*first. Difference always donor minus current. Ridge .06*total weight, intercept penalty 1, fit-only means/scales, floor .15, clip at 4. Signed per-card identity contrasts only for cards in disagreements in at least 8 different fitting roots. Delegate when predicted utility gain >.05; else keep. Need >=128 different T9 fit origins and >=64 T6 fit origins per seed; stop unsupported otherwise. Freeze both seeds and best fixed policy by fitting openings' mean U before internal scoring. No tuning on the internal scores.",
        matching="Require paired accepted native prefix and same visible options/cost/Chronum/current/donor through each first disagreement on a given history. A later history can differ legitimately after the minor choice. Report every rejected whole tree by split and reason. On internal validation report complete-case results and all-root worst/best bounds (-7,+7 per unavailable placement difference) rather than assigning an unknown result zero.",
        entry="Each seed 256 exposed internal-validation roots. Require at least 12 real delegations and 12 decisions to keep current across distinct roots in each seed, >=96% usable trees each, no per-seed raw gain vs current below -.05 after conservative missing-root bound. Joint root-equal worst-bound mean must be positive relative to each of current, always-both and fit-best fixed schedule. No strong evidence claim from this entry screen. Only on pass evaluate the fixed rules by actual free play, no prefix override, on the 2048 NEW train-bank openings per seed below.",
        live="Primary free-play gains vs current >=.08 and vs always-both AND training-best fixed each >=.03; require positive per-seed points and positive equal-seed 98.33% paired opening lower bounds for all three. >=32 actual delegate and keep roots, >=32 real fees, >=16 timely higher-tier deployments each seed, no first-count loss vs current and top4/eighth point protection 2pp. Report complete distributions and both seeds; no 40 or sealed here. No automatic change to fee actions."))


def paired_menu(a,b,t):
    left=[x for x in a["visits"] if x["turn"]==t]
    right=[x for x in b["visits"] if x["turn"]==t]
    for x,y in zip(left,right):
        if any(x[k]!=y[k] for k in ("at","turn","chronum","legal","current","donor")):
            raise ValueError("different public offer histories")
        if a["actions"][:x["at"]]!=b["actions"][:y["at"]]:
            raise ValueError("different accepted prefix")
        if x["current"]!=x["donor"]:
            if x["executed"]!=x["current"] or y["executed"]!=y["donor"]:
                raise ValueError("wrong actual treatment action")
            return x
    if len(left)!=len(right): raise ValueError("different visit lengths before disagreement")
    return None


class Offers:
    def __init__(self,catalog):
        printed=CardFeatures(catalog)
        self.values={}
        for cid,card in catalog.cards.items():
            self.values[cid]=np.r_[card["kind"]=="minion",printed.tags[card["id"]]]
        self.values[0]=np.zeros_like(next(iter(self.values.values())))

    def describe(self,e,changed_minor):
        offers={a:(card,cost) for a,card,cost in e["legal"]}
        left,old_price=offers[e["current"]]
        right,new_price=offers[e["donor"]]
        cash=e["chronum"]
        live=[(cid,cost) for cid,cost in offers.values() if cid]
        def remaining(card,price):
            return sum(cost<=cash-price for cid,cost in live)-int(bool(card) and price<=cash-price)
        x=np.r_[cash/4,len(live)/5,sum(self.values[k][0] for k,_ in live)/5,changed_minor,
                old_price/3,new_price/3,left==0,right==0,remaining(left,old_price)/4,remaining(right,new_price)/4,
                self.values[right]-self.values[left]]
        return x,left,right


def tree(arms,h,offers):
    a,b,c,d=[arms[k][h] for k in ("current","minor","major","both")]
    origin=a["native_seed"]
    if len({g["native_seed"] for g in (a,b,c,d)})!=1: raise ValueError("unmatched native roots")
    first=paired_menu(a,b,6)
    late0=paired_menu(a,c,9)
    late1=paired_menu(b,d,9)
    ranks={k:g[h]["placement"] for k,g in arms.items()}
    nodes={6:offers.describe(first,False) if first else None,
           90:offers.describe(late0,False) if late0 else None,
           91:offers.describe(late1,first is not None) if late1 else None}
    return dict(root=origin,node=nodes,rank=ranks,u={k:4.5-v+2.1*(v==1) for k,v in ranks.items()})


def fit(records):
    owners=defaultdict(set)
    for origin,(_,a,b),_,_ in records:
        owners[a].add(origin)
        owners[b].add(origin)
    vocab=sorted(k for k,v in owners.items() if k and len(v)>=8)
    x=np.stack([vector(node,vocab) for _,node,_,_ in records])
    y=np.array([y for _,_,y,_ in records])
    weight=np.array([w for _,_,_,w in records])
    mean=np.average(x,axis=0,weights=weight)
    scale=np.maximum(.15,np.sqrt(np.average((x-mean)**2,axis=0,weights=weight)))
    z=np.column_stack((np.ones(len(x)),np.clip((x-mean)/scale,-4,4)))
    p=np.full(z.shape[1],.06*weight.sum())
    p[0]=1
    coef=np.linalg.solve(z.T@(weight[:,None]*z)+np.diag(p),z.T@(weight*y))
    if not np.isfinite(coef).all(): raise ValueError("Nonfinite seasonal coefficients")
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),vocab=vocab)


def vector(node,vocab):
    x,a,b=node
    return np.r_[x,[int(k==b)-int(k==a) for k in vocab]]


def choose(params,node):
    if node is None: return False
    x=vector(node,params["vocab"])
    z=np.clip((x-params["mean"])/params["scale"],-4,4)
    return bool(params["coef"][0]+z@params["coef"][1:]>.05)


def cohort(s,offers,residues):
    records=[]
    reasons=Counter()
    for i in range(len(visits.KEYS)):
        if i%4 not in residues: continue
        ix=mix.read(visits.OUT/str(s)/f"block-{i:03}.json")
        arms=market.archive(Path(ix["path"]),ix["sha256"])
        if ix["key"]!=visits.KEYS[i] or any(len(arms[k])!=32 for k in BRANCH.values()):
            raise ValueError("Incomplete seasonal block")
        for h in range(32):
            try:
                records.append(tree(arms,h,offers))
            except ValueError as error:
                reasons[str(error)]+=1
    if len({v["root"] for v in records})!=len(records): raise ValueError("Duplicate fitting root")
    return records,dict(reasons)


def train(offers):
    dest=OUT/"models.json"
    if dest.exists(): return mix.read(dest)
    models,coverage={},{}
    for s in market.SEEDS:
        stage9,err9=cohort(s,offers,{0,1})
        stage6,err6=cohort(s,offers,{2})
        late=[]
        for row in stage9:
            values=[]
            for state,hold,grant in ((90,"current","major"),(91,"minor","both")):
                node=row["node"][state]
                if node is not None:
                    values.append((row["root"],node,row["u"][grant]-row["u"][hold]))
            late.extend((*v,1/len(values)) for v in values)
        n9=len({r for r,_,_,_ in late})
        n6=sum(g["node"][6] is not None for g in stage6)
        coverage[s]=dict(late_fit_origins=n9,early_fit_origins=n6,unmatched_late=err9,unmatched_early=err6)
        if n9<128 or n6<64: continue
        last=fit(late)
        early=[]
        for row in stage6:
            if row["node"][6] is None: continue
            follow=[BRANCH[minor,choose(last,row["node"][90+int(minor)])] for minor in (False,True)]
            early.append((row["root"],row["node"][6],row["u"][follow[1]]-row["u"][follow[0]],1.))
        utilities={k:sum(row["u"][k] for row in stage6+stage9)/(len(stage6)+len(stage9)) for k in visits.WINDOWS}
        models[s]=dict(minor=fit(early),major=last,best_fixed=max(utilities,key=utilities.get),fit_utility=utilities)
    if len(models)!=2:
        store.freeze(OUT/"insufficient.json",dict(coverage=coverage,live_openings=0))
        return None
    store.freeze(dest,dict(protocol=market.r.train.sha(OUT/"protocol.json"),by_seed=models,coverage=coverage))
    return mix.read(dest)


def evaluate(offers,saved):
    results={}
    for s in market.SEEDS:
        p=saved["by_seed"][str(s)]
        rows,errors=cohort(s,offers,{3})
        if len(rows)+sum(errors.values())!=256: raise ValueError("Missing validation origins")
        gains={k:[] for k in ("current","both","best_fixed")}
        selected=Counter()
        counts=Counter()
        for row in rows:
            n=row["node"]
            m=choose(p["minor"],n[6])
            l=choose(p["major"],n[90+int(m)])
            decision=BRANCH[m,l]
            selected[decision]+=1
            counts["explicit_grant"]+=m or l
            counts["explicit_keep"]+=(n[6] is not None and not m) or (n[90+int(m)] is not None and not l)
            for k in gains:
                control=p["best_fixed"] if k=="best_fixed" else k
                gains[k].append(row["rank"][control]-row["rank"][decision])
        missing=256-len(rows)
        stats={k:dict(complete_mean=float(np.mean(v)) if v else None,
                      all_root_bounds=[(sum(v)-7*missing)/256,(sum(v)+7*missing)/256]) for k,v in gains.items()}
        results[s]=dict(usable=len(rows),errors=errors,choices=selected,counts=counts,gains=stats)
    conservative={k:float(np.mean([row["gains"][k]["all_root_bounds"][0] for row in results.values()])) for k in gains}
    entry=all(g["usable"]>=.96*256 and min(g["counts"]["explicit_grant"],g["counts"]["explicit_keep"])>=12
              and g["gains"]["current"]["all_root_bounds"][0]>=-.05 for g in results.values()) and min(conservative.values())>0
    store.freeze(OUT/"internal.json",dict(models=market.r.train.sha(OUT/"models.json"),previously_exposed=True,
                 results=results,pooled_conservative=conservative,enter_live=bool(entry),new_games=0,sealed_sources=0))


if __name__=="__main__":
    market.torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        register()
        _,cat,_,_=visits.study.inputs()
        offers=Offers(cat)
        saved=train(offers)
        if saved and not (OUT/"internal.json").exists(): evaluate(offers,saved)
