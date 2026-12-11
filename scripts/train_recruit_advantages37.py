"""Estimate action-family effects using the known behavior distribution in ordinary recruit phases."""
import argparse
from pathlib import Path

import collect_goal_recruit37 as data

np,r,mix,c,store,L=data.np,data.r,data.mix,data.c,data.store,data.L
OUT=mix.research.OUT/"recruit-action-effects-v1"
TURNS=(7,8,10,11)
NAMES=("end","refresh","paid_upgrade","buy","sell","play","magnetize","other")
FEATURES=("intercept","turn","own_health","own_armor","gold","tier","fee","reserve","board_fill",
          "relative_body","hand_fill","shop_minions","strongest_offer","living_seats")


def distribution(f,ref):
    log=ref.astype(float)
    p=np.exp(log-log.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    groups=np.full(p.shape,7,np.int8)
    groups[:,0]=0;groups[:,1]=1
    groups[f[:,11]>0,L.A_UPGRADE]=2
    groups[:,L.A_BUY:L.A_SELL]=3;groups[:,L.A_SELL:L.A_ACTIVATE]=4
    groups[:,L.A_PLAY:L.A_MAGNETIZE]=5;groups[:,L.A_MAGNETIZE:L.A_MOVE]=6
    mass=np.column_stack([(p*(groups==i)).sum(1) for i in range(len(NAMES))])
    if not np.allclose(mass.sum(1),1):raise ValueError("Economic probabilities do not cover every legal action")
    return groups,mass


def context(f):
    n=len(f)
    board=f[:,slice(*L.F["board"])].reshape(n,L.N_BOARD,L.MINION_F)
    hand=f[:,slice(*L.F["hand"])].reshape(n,L.N_HAND,L.ITEM_F)
    shop=f[:,slice(*L.F["shop"])].reshape(n,L.N_SHOP,L.ITEM_F)
    t=np.rint(20*f[:,0]);body=np.maximum(0,10*board[:,:,1:3].sum((1,2)))
    x=np.column_stack((np.ones(n),(t-9)/2,f[:,5],f[:,6],f[:,7],f[:,10],f[:,11],
        f[:,7]-f[:,11],board[:,:,0].mean(1),np.log1p(body)-np.log1p(3*np.maximum(1,t)**1.5),
        hand[:,:,0].mean(1),(shop[:,:,1]>0).mean(1),np.where(shop[:,:,1]>0,shop[:,:,13],0).max(1),f[:,3]))
    return np.clip(x,-3,3)


def eligible(mass):
    return ((mass[:,:-1]>=.12).sum(1)>=2)


def scores(x,weights):
    return .25*np.tanh((x@weights)/.5)


def block(s,i):
    rec=data.OUT/str(s)/f"block-{i:03d}.json";meta=mix.read(rec)
    r.train.old.expect_sha(Path(meta["arrays"]),meta["sha256"])
    tape=rec.with_suffix(".json.gz");r.train.old.expect_sha(tape,meta["tapes_sha256"])
    games=c.read_gz(tape)["games"]
    with np.load(meta["arrays"],allow_pickle=False) as pack:
        tag=pack["tag"];side=pack["side"]
        rows=np.flatnonzero(np.isin(tag[:,1],TURNS))
        f=pack["f"][rows];ref=pack["reference"][rows];act=pack["act"][rows]
        group,mass=distribution(f,ref)
        # At most once per scheduled turn. Eligibility uses the pre-action distribution.
        valid=np.flatnonzero(eligible(mass))
        seen=set();keep=[]
        for j in valid:
            size=int(rows[j]);lane,t,step=map(int,tag[size]);key=(int(side[size]),lane,t)
            if key in seen:continue
            seen.add(key);keep.append(j)
            if games[key[0]][lane]["actions"][step]!=act[j]:raise ValueError("Archived action is not aligned")
        j=np.array(keep,dtype=int);ix=rows[j]
        if not np.isfinite(ref[j,act[j]]).all():raise ValueError("Illegal logged choice")
        x=context(f[j]);taken=group[j,act[j]];mass=mass[j]
        hall=data.N*side[ix].astype(int)+tag[ix,0]
    ranks=np.array([[b["placement"] for b in g] for g in games],dtype=float)
    if ranks.shape!=(2,data.N) or any(a["native_seed"]!=b["native_seed"] for a,b in zip(*games,strict=True)):
        raise ValueError("Broken paired opening")
    return dict(x=x,action=taken,mass=mass,hall=hall,ranks=ranks,key=meta["key"],
                turn=tag[ix,1],ids=[g["native_seed"] for g in games[0]])


def fit(blocks,role):
    designs=[];outcomes=[]
    for b in blocks:
        x,p,ac=b["x"],b["mass"],b["action"]
        z=np.eye(len(NAMES))[ac]-p
        w=x if role=="context" else x[:,:1]
        # The centered residual has zero mean under the known decision-specific behavior.
        # The other family's correction is fixed at zero for identifiability.
        designs.append(np.column_stack((x,p[:,:-1],(w[:,:,None]*z[:,None,:-1]).reshape(len(x),-1))))
        rank=b["ranks"];utility=-rank+2.1*(rank==1)
        outcomes.extend((utility-utility[::-1]).ravel()[b["hall"]])
    X=np.concatenate(designs);penalty=25*np.eye(X.shape[1]);penalty[0,0]=.001
    beta=np.linalg.solve(X.T@X+penalty,X.T@np.asarray(outcomes))
    core=beta[len(FEATURES)+len(NAMES)-1:].reshape(-1,len(NAMES)-1)
    weights=np.zeros((len(FEATURES),len(NAMES)));weights[:len(core),:-1]=core
    if not np.isfinite(weights).all():raise ValueError("Nonfinite regression")
    return weights


def held(blocks,weights):
    all_ratio=[];effects=[];support=np.zeros(len(NAMES),int);roots=0;counts=0
    for b in blocks:
        delta=scores(b["x"],weights);n=len(delta)
        logratio=delta[np.arange(n),b["action"]]-np.log1p((b["mass"]*np.expm1(delta)).sum(1))
        ratio=np.exp(np.bincount(b["hall"],logratio,minlength=2*data.N)).reshape(2,data.N)
        if np.any(abs(np.log(ratio))>2.00001):raise ValueError("Over four supported interventions in one trajectory")
        ranks=b["ranks"]
        # A sibling is independent of this policy's action samples even though the
        # two share their initial environment. It can be subtracted as a control variate.
        effects.extend(((ratio-1)*(ranks[::-1]-ranks)).mean(0))
        all_ratio.extend(ratio.ravel());support+=np.bincount(b["action"],minlength=len(NAMES))
        roots+=len(set((b["hall"]%data.N).tolist()));counts+=n
    rr=np.array(all_ratio);a=np.array(effects);rng=np.random.default_rng(58133)
    ci=np.quantile(a[rng.integers(len(a),size=(8000,len(a)))].mean(1),[.025,.975])
    return dict(root_gains=a.tolist(),rank_gain=float(a.mean()),ci95=ci.tolist(),retained_roots=roots,
        decisions=counts,actions=support.tolist(),trajectories=len(rr),ess=float(rr.sum()**2/(rr@rr)),
        average_ratio=float(rr.mean()),min_ratio=float(rr.min()),max_ratio=float(rr.max()))


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        protocol=OUT/"protocol.json"
        store.freeze(protocol,dict(code=r.train.sha(Path(__file__)),archive=r.train.sha(data.OUT/"data-protocol.json"),
            family_order=NAMES,context=FEATURES,turns=TURNS,fit_blocks=[i for i in range(data.BLOCKS) if i%4!=3],
            held_fields="Indices 3,7,...,47 from the inherited split correspond to source subsets 2,4,6. These results describe these three fixed subsets, not the whole standard field, unseen human sources, or an untouched scientific test.",
            dependencies="The previous goal head learned a conditional action likelihood from realized goal signs. Here fit continuous expected terminal utility differences per sampled economic action using the recorded behavior probabilities. No hindsight command or choice of a realized winning path. Matched state-blind control learns family averages with the same state baseline. No hidden inputs.",
            specification="At most one intervention at the first contested decision on each of T7,8,10,11, only when at least two specified economic families each have >=.12 behavior probability. All other choices sampled from the original Gen24 economic policy at T=.5 throughout the whole lobby. Conditional distribution within each family unchanged. Use centered observed family minus the known action distribution, public state main effects and ridge penalty 25. Response = first-premium rank utility minus independent same-opening sibling utility. Each arm has explicit zero correction for OTHER. Fixed per-family tilt .25*tanh(predicted_effect/.5), hence whole-path ratio <=exp(2).",
            measurement="Two independent training seeds. Reuse 36 fit and 12 development blocks per seed; these are previously exposed offline development rows. Check every archived decision selected and keep all terminals including zero exposure. Root-level unnormalized importance-weighted rank improvement using independent sibling control variate, paired root bootstrap conditional on the recorded source distribution. Lock both weights before revealing offline estimates. Gate for actually playing new normal openings: each seed >=96 eligible held roots, ESS >=half of 768, and both state-aware seeds have positive rank estimate versus stochastic behavior OR both exceed state-blind and the two-seed average gain vs behavior is positive. No confirmatory use of reused off-policy data." ))
        if register:return
        trained={};checks={}
        for s in data.SEEDS:
            dest=OUT/str(s)/"weights.json"
            if not dest.exists():
                blocks=[]
                for i in range(data.BLOCKS):
                    if (mix.research.RUN/"pause.requested").exists():return
                    if i%4!=3:blocks.append(block(s,i))
                cases=sum(len(b["x"]) for b in blocks);halls={h for b in blocks for h in b["ids"]}
                if len(halls)!=36*data.N:raise ValueError("Duplicate fitting root")
                store.freeze(dest,dict(protocol=r.train.sha(protocol),fit_rows=cases,fit_openings=len(halls),
                    weights={role:fit(blocks,role).tolist() for role in ("context","state_blind")}))
            trained[s]=mix.read(dest)
        store.freeze(OUT/"locked.json",{s:r.train.sha(OUT/str(s)/"weights.json") for s in data.SEEDS})
        for s in data.SEEDS:
            blocks=[]
            for i in range(3,data.BLOCKS,4):
                if (mix.research.RUN/"pause.requested").exists():return
                blocks.append(block(s,i))
            if len({v for b in blocks for v in b["ids"]})!=12*data.N:raise ValueError("Duplicate held root")
            null=held(blocks,np.zeros((len(FEATURES),len(NAMES))))
            if null["rank_gain"]!=0 or null["ess"]!=2*12*data.N:raise ValueError("Neutral weights change the logged policy")
            checks[s]={role:held(blocks,np.array(w)) for role,w in trained[s]["weights"].items()}
        a=[v["context"] for v in checks.values()];blind=[v["state_blind"] for v in checks.values()]
        good=all(v["retained_roots"]>=96 and v["ess"]>=384 for v in a)
        live=all(v["rank_gain"]>0 for v in a) or (all(v["rank_gain"]>w["rank_gain"] for v,w in zip(a,blind,strict=True)) and sum(v["rank_gain"] for v in a)>0)
        store.freeze(OUT/"held.json",dict(by_seed=checks,eligible_for_normal=bool(good and live)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
