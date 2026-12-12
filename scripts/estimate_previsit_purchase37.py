"""Estimate the value of an earlier composition choice using verified historical randomized purchases."""
from pathlib import Path

import train_native_iql37 as old
from measure_previsit_composition37 import DATA, OUT as PARENT, WINDOW, choices
from describe_reverse_warbands37 import ROOT, digest, frozen, read

np,torch,L=old.np,old.torch,old.L
OUT=PARENT/"randomized"
FIT=[i for i in old.FIT if i<=64]


def register():
    frozen(OUT/"protocol.json",dict(code=digest(Path(__file__)),support=digest(PARENT/"coverage.json"),
        archive=digest(DATA/"data-lock.json"),features=digest(Path(__file__).with_name("measure_previsit_composition37.py")),
        population="Previously exposed fitting blocks from the first 64 ordinary whole-board updates only; 1792 "
        "normal training openings per generator. Exclude the purposefully shifted second training regime. Actual "
        "behavior checkpoint before each update and original independent action Gumbels checked. No new game, "
        "optimization, protected source or hidden actor field.",
        assignment="Analyze each scheduled visit separately. At each earlier eligible native menu choose the "
        "highest total behavior-probability pair of same-posted-price minion purchases satisfying the existing "
        "nominal tribe-count comparison. Require within-pair Dragon propensity between .15 and .85 inclusive. "
        "Ties prefer lower non-dragon then dragon slot. The pair is determined without the realized action. At "
        "the first time the sampled action is a member, compare moving all pair mass to Dragon versus to its "
        "counterpart; otherwise leave every earlier and all later choices at historical behavior. Choosing from "
        "this pair is a random intermediate event whose total probability is unchanged before treatment. Retain "
        "untriggered openings in the all-opening effect. As a shortcut only menus with a realized purchase need "
        "pair computation; a nonpurchase cannot be a member of any candidate pair.",
        estimator="For each triggered opening use centered Horvitz-Thompson with verified conditional propensity. "
        "Metrics are legal visibility of the specified special card AT the scheduled elective visit (missing visit "
        "is no realized offer), 4.5 minus raw terminal rank, first, top four, eighth, and actual later elective "
        "positive-cost upgrade. Centers .20,0,.02,.50,.125,.50. Conditional denominator all triggered openings; "
        "all-opening denominator all fitting roots. No conditioning on future survival or later card acceptance. "
        "Bootstrap whole original update blocks within generator independently, equal two generator weights, "
        "20000 draws seed 139739; 97.5% intervals for the two visit comparisons in each metric. Exploratory "
        "uncertainty in a fixed training library under evolving behavior. No independent causal confirmation.",
        followup="Only consider a fresh live study of a visit if each generator has >=40 triggers, >=12 actual "
        "choices and effective sample size >=12 each way, positive offer and raw-rank gains in both, joint offer "
        "lower >0 and conditional joint rank gain >=.10 with lower >=-.10. No cherry-picking among other scores."))


def pick(f,mask,logp):
    pairs=[]
    for a in np.flatnonzero(mask[L.A_BUY:L.A_SELL])+L.A_BUY:
        for b in choices(f,mask,a):
            mass=float(np.logaddexp(logp[a],logp[b]))
            prob=float(np.exp(logp[b]-mass))
            if .15<=prob<=.85:
                pairs.append((-mass,int(a),b,prob))
    return min(pairs) if pairs else None


def block(cat,s,i,lookup):
    idx=old.dataset.receipt(s,i)
    record=read(idx)
    if not record["fit"] or digest(idx)!=read(DATA/"data-lock.json")["data"][f"{s}-{i}"]: raise ValueError("Wrong fitting block")
    rec,tape,trace_hash=old.dataset.original(s,i)
    info=read(rec)
    if (s,i,info["role"])!=(info["s"],info["i"],"whole"): raise ValueError("Wrong whole-board behavior")
    old.checked(tape,trace_hash)
    with old.shard(s,i,"actor") as shard:
        f,ids,hero,lanes,act,at=[shard[k] for k in ("f","ids","hero","lane","action","at")]
        mask=np.unpackbits(shard["mask"],axis=1,count=L.N_ACTIONS).astype(bool)
    turns=np.rint(20*f[:,0]).astype(int)
    take=np.flatnonzero(np.isin(turns,list(WINDOW))&(act>=L.A_BUY)&(act<L.A_SELL))
    agent=old.order.restore(cat,s,"whole",i-1)[0].eval()
    with torch.inference_mode():
        lp=np.concatenate([agent(*(torch.from_numpy(v[part]) for v in (f,ids,mask,hero))).log_softmax(1).numpy()
                           for part in np.array_split(take,max(1,(len(take)+127)//128))])
    logs={int(j):v for j,v in zip(take,lp,strict=True)}
    lo,hi=L.C["choice"]
    ci=ids[:,lo-L.C["board"][0]:hi-L.C["board"][0]]
    roots=[]
    for h,game in enumerate(old.c.read_gz(tape)):
        positions=np.flatnonzero(lanes==h)
        rng=np.random.default_rng(np.random.SeedSequence([29337,s,info["key"],h]))
        noise=rng.gumbel(size=(len(positions),L.N_ACTIONS))
        found={}
        tested=0
        for q,j in enumerate(positions):
            if j not in logs:continue
            if (logs[j]+noise[q]).argmax()!=act[j] or game["actions"][at[j]]!=act[j]:
                raise ValueError("Historical Gumbel choice/likelihood did not reproduce")
            tested+=1
            visit=WINDOW[turns[j]]
            if visit in found:continue
            pair=pick(f[j],mask[j],logs[j])
            if pair is None:continue
            _,a,b,p=pair
            if act[j] not in (a,b):continue
            eligible=(turns[positions]==visit)&(f[positions,L.F["pending"][0]+8]>0)
            shown=np.isin(ci[positions][eligible],lookup[visit])&mask[positions][eligible,L.A_CHOOSE:L.A_PLAY]
            # A later upgrade entering the metric must itself have been an elective decision.
            later=positions[positions>j]
            paid=bool(((act[later]==L.A_UPGRADE)&(f[later,11]>0)).any())
            found[str(visit)]=dict(at=int(at[j]),turn=int(turns[j]),a=a,b=b,dragon=bool(act[j]==b),p=p,
                offer=bool(shown.any()),later_paid=paid)
        if game["native_seed"]!=record["ids"][h] or game["placement"]!=record["ranks"][h]:
            raise ValueError("Wrong terminal outcome")
        roots.append(dict(root=game["native_seed"],rank=game["placement"],events=found,checked=tested))
    return roots


NAMES=("offer","placement_gain","first","top4","eighth","later_paid")


def aggregate(rows,visit,rng):
    units,choices_seen,weights=[],[0,0],[[],[]]
    for group in rows:
        numer=np.zeros(len(NAMES))
        support=0
        for row in group:
            e=row["events"].get(str(visit))
            if e is None:continue
            arm=int(e["dragon"])
            weight=1/(e["p"] if arm else 1-e["p"])
            rank=row["rank"]
            values=np.array([e["offer"]-.20,4.5-rank,(rank==1)-.02,(rank<=4)-.50,(rank==8)-.125,e["later_paid"]-.50])
            numer+=(1 if arm else -1)*weight*values
            choices_seen[arm]+=1
            weights[arm].append(weight)
            support+=1
        units.append([len(group),support,*numer])
    raw=np.array(units)
    totals=raw.sum(0)
    if not totals[1]: return dict(triggers=0,origins=int(totals[0]),choices=choices_seen),None
    rep=raw[rng.integers(len(raw),size=(20000,len(raw)))].sum(1)
    boots=np.divide(rep[:,2:],rep[:,1,None],out=np.full_like(rep[:,2:],np.nan),where=rep[:,1,None]>0)
    estimates=dict(zip(NAMES,(totals[2:]/totals[1]).tolist(),strict=True))
    ess=[float(sum(w)**2/sum(v*v for v in w)) if w else 0. for w in weights]
    return dict(conditional=estimates,conditional_ci=np.nanquantile(boots,[.0125,.9875],axis=0).T.tolist(),
        all_opening=dict(zip(NAMES,(totals[2:]/totals[0]).tolist(),strict=True)),triggers=int(totals[1]),
        origins=int(totals[0]),choices=choices_seen,ess=ess),boots


def run():
    register()
    if (OUT/"results.json").exists():return
    refs=read(ROOT/"reverse-recruit-v1/historical-offers/results.json")["visible_card_indices"]
    lookup={6:refs["BG37_Giant_306"],9:refs["BG34_PreMadeChamp_022"]}
    cat=old.order.study.inputs()[1]
    records={}
    for s in old.dataset.SEEDS:
        groups=records[s]=[]
        for i in FIT:
            if old.base.paused():return
            path=OUT/str(s)/f"data-{i:03}.json"
            if not path.exists():frozen(path,dict(block=i,games=block(cat,s,i,lookup)))
            groups.append(read(path)["games"])
        ids=[r["root"] for g in groups for r in g]
        if len(ids)!=len(set(ids)) or len(ids)!=32*len(FIT): raise ValueError("Duplicate or missing fitting roots")
    results={}
    for visit in (6,9):
        rng=np.random.default_rng(139739)
        estimates,replications={},[]
        for s,groups in records.items():
            report,reps=aggregate(groups,visit,rng)
            estimates[str(s)]=report
            if reps is not None:replications.append(reps)
        joint={}
        if len(replications)==2:
            bounds=np.nanquantile(np.mean(replications,axis=0),[.0125,.9875],axis=0).T
            for k,ci in zip(NAMES,bounds,strict=True):
                joint[k]=dict(mean=float(np.mean([v["conditional"][k] for v in estimates.values()])),ci=ci.tolist())
        ok=bool(joint) and all(v["triggers"]>=40 and min(v["choices"])>=12 and min(v["ess"])>=12 and
            v["conditional"]["offer"]>0 and v["conditional"]["placement_gain"]>0 for v in estimates.values())
        ok=ok and joint["offer"]["ci"][0]>0 and joint["placement_gain"]["mean"]>=.1 and joint["placement_gain"]["ci"][0]>=-.10
        results[str(visit)]=dict(seeds=estimates,joint=joint,qualifies=ok)
    frozen(OUT/"results.json",dict(windows=results,checked={str(s):sum(r["checked"] for g in v for r in g) for s,v in records.items()},
        metric_order=NAMES,protocol=digest(OUT/"protocol.json")))


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with old.mix.research.run_lock(OUT):
        run()
