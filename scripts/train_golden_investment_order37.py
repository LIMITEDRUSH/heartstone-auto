"""Learn when to pay before a golden play and when to pay after seeing its public effects."""
import argparse
from pathlib import Path

import golden_order_policy37 as policy
import train_hero_operations37 as hero

q=policy.support
d,r,c,mix,np,store,L=q.d,q.r,q.c,q.mix,q.np,q.store,q.L
OUT=q.OUT
KEYS={19001:117_417_000,29003:122_417_000}
FRESH=tuple(127_417_000+i*64 for i in range(8))
BLOCKS,N=48,32


def play(engine,field,net,expert,reward,key,n,arm,weights=None):
    actor=policy.Policy(expert,n,reward,arm,weights)
    *_,rows=mix.games.rollout(engine,field[0],net,key,n,actor,trace=True,source_order=field[1])
    for i,row in enumerate(rows):
        root,second=actor.roots[i],actor.seconds[i]
        if not row["sources"] or len(row["actions"])!=actor.steps[i]:
            raise ValueError("Incomplete natural game")
        if root and row["actions"][root["step"]]!=(L.A_UPGRADE if actor.first[i] else root["play"]):
            raise ValueError("First decision does not match native tape")
        row.update(golden_root=root,after_first=second,first=int(actor.first[i]),golden_play=actor.witness[i],
                   treasury_hold_rewrites=int(actor.hold_events[i]))
    return rows


def same_game(a,b):
    return (a["actions"],a["placement"],a["sources"])==(b["actions"],b["placement"],b["sources"])


def aligned(panel):
    if len({r["native_seed"] for r in panel["parent"]})!=len(panel["parent"]):
        raise ValueError("Repeated native origin within a block")
    for rows in zip(*(panel[k] for k in policy.ARMS),strict=True):
        g=dict(zip(policy.ARMS,rows,strict=True));base=g["parent"];root=base["golden_root"]
        if any(z["native_seed"]!=base["native_seed"] or z["golden_root"]!=root for z in rows):
            raise ValueError("Different native origins or pre-intervention decision")
        if root is None:
            if not all(same_game(base,z) for z in rows):
                raise ValueError("Unexpected change without a public decision")
            yield g
            continue
        i=root["step"]
        if any(z["actions"][:i]!=base["actions"][:i] for z in rows):
            raise ValueError("Different pre-root path")
        if not same_game(base,g["pay_base" if root["original"] else "play_base"]):
            raise ValueError("Passive second step did not exactly reproduce the economic policy")
        for arms in (("pay_base","pay_play"),("play_base","play_pay","play_other","play_hold_turn")):
            reference=g[arms[0]];node=reference["after_first"]
            for a in arms:
                z=g[a]
                if z["after_first"]!=node:
                    raise ValueError("Different observation before the same second decision")
                if node and z["actions"][:node["step"]]!=reference["actions"][:node["step"]]:
                    raise ValueError("A second-step intervention diverged before its prompt")
        node=g["play_base"]["after_first"]
        if node and node["available"] and not same_game(g["play_base"],g["play_pay" if node["base"]==L.A_UPGRADE else "play_other"]):
            raise ValueError("Complementary second-step branch failed to reproduce original")
        yield g


def utility(game):
    pos=game["placement"]
    return -pos+2.1*int(pos==1)


def regression(examples,role):
    if not examples:
        return [0.]*(1 if role=="constant" else 14)
    x=np.asarray([a for a,_ in examples],float)
    y=np.asarray([b for _,b in examples],float)
    if role=="constant":
        x=x[:,:1]
    penalty=np.full(x.shape[1],18.)
    penalty[0]=2.
    return np.linalg.solve(x.T@x+np.diag(penalty),x.T@y).tolist()


def fit_seconds(groups,role):
    u,g=[],[]
    for rec in groups:
        for arm,target,other,collect in (("pay_base","pay_play","pay_base",u),("play_base","play_pay","play_other",g)):
            node=rec[arm]["after_first"]
            if node and node["available"]:
                collect.append((node["x"],utility(rec[target])-utility(rec[other])))
    return dict(after_pay=regression(u,role),after_play=regression(g,role))


def suffix(rec,model,first):
    start="pay" if first else "play"
    follow=policy.second_decision(model,first,rec[start+"_base"]["after_first"])
    return start+"_"+follow


def fit(train,role):
    seconds=fit_seconds([rec for _,g in train for rec in g],role)
    examples=[]
    for fold in range(4):
        # The first-stage response uses a second-stage rule fitted entirely
        # outside this block's normal roots, including both first-action paths.
        stage2=fit_seconds([rec for j,(_,g) in enumerate(train) if j%4!=fold for rec in g],role)
        for j,(_,group) in enumerate(train):
            if j%4!=fold:continue
            for rec in group:
                x=rec["parent"]["golden_root"]["x"]
                early=suffix(rec,stage2,1);late=suffix(rec,stage2,0)
                examples.append((x,utility(rec[early])-utility(rec[late])))
    if len(examples)<64:
        raise ValueError("Insufficient natural golden decision roots")
    return dict(**seconds,first=regression(examples,role))


def evidence(blocks,weights):
    rows,conditional=[],[]
    for p in blocks:
        for g in aligned(p):
            root=g["parent"]["golden_root"]
            base=g["parent"]["placement"]
            w=[]
            for role in ("constant","state"):
                if not root:
                    w.append(base);continue
                first=policy.first_decision(weights[role],root["x"],root["original"])
                w.append(g[suffix(g,weights[role],first)]["placement"])
            rows.append([base-w[0],base-w[1],w[0]-w[1]])
            if root:
                a,b,h=(g[k] for k in ("pay_play","play_pay","play_hold_turn"))
                conditional.append([b["placement"]-a["placement"],h["placement"]-a["placement"],
                    h["placement"]-b["placement"],root["price"],root["tier"],root["prior_paid"]])
    arr=np.asarray(rows);delta=np.asarray(conditional)
    rand=np.random.default_rng(1314127)
    def summary(x):
        if len(x)==0:return dict(roots=0)
        boot=x[rand.integers(0,len(x),(6000,len(x)))].mean(1)
        return dict(roots=len(x),estimate=x.mean(0).tolist(),interval=np.quantile(boot,[.025,.975],axis=0).T.tolist())
    delta=delta.reshape(-1,6)
    return dict(all_origins=summary(arr),forced_order=summary(delta[:,:3]),paid_before={
        str(v):summary(delta[delta[:,5]==v,:3]) for v in (0,1)},columns=["constant_vs_parent","state_vs_parent","state_vs_constant"],
        forced_columns=["pay_before_vs_pay_after","pay_before_vs_current_turn_stay","pay_after_vs_current_turn_stay"],
        scope="All assigned natural origins for learned policy. Forced contrasts conditional only on pre-action public eligibility, with fallback retained. Root intervals conditional on training field; both orders can differ in price or completion.")


def evaluate(engine,field,net,parents,experts,reward,weights):
    runs={};activity={}
    for s,(path,digest) in parents.items():
        r.train.old.expect_sha(path,digest)
        parent=c.load_policy(path,"cuda")
        for role in ("parent","economic","constant","state"):
            label=f"{s}-{role}"; blocks=[]
            for key in FRESH:
                if stopped():return
                dest=OUT/"normal"/label/f"{key}.json.gz"
                if not dest.exists():
                    if role=="parent":
                        *_,rr=mix.games.rollout(engine,field[0],parent,key,N,trace=True,source_order=field[1])
                    else:
                        rr=play(engine,field,net,experts[s],reward,key,N,"parent",weights[s].get(role))
                    c.gzip_write(dest,rr)
                blocks.append(c.read_gz(dest))
            runs[label]=blocks
            if role!="parent":
                rr=[z for b in blocks for z in b if z["golden_root"]]
                def changed(z):
                    n=z["after_first"]
                    return z["first"]!=z["golden_root"]["original"] or (n is not None and z["actions"][n["step"]]!=n["base"])
                activity[label]=dict(eligible=len(rr),changed=sum(changed(z) for z in rr),
                    pay_first=sum(z["first"] for z in rr),gold_first=len(rr)-sum(z["first"] for z in rr),
                    standard_reward=sum(z["golden_play"] is not None and z["golden_play"]["new_standard_reward_tier"] is not None for z in rr))
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={};passes=[];gains=[]
    for s in parents:
        l=f"{s}-state"; refs=[f"{k}-parent" for k in parents]+[f"{s}-economic",f"{s}-constant"]
        paired[l]={k:r.compare.interval(r.compare.compare(runs[l],runs[k],False)) for k in refs}
        met=paired[l];a=activity[l];own=met[f"{s}-parent"]["estimate"][0];gains.append(own)
        passes.append(own>0 and met[f"{s}-economic"]["estimate"][0]>0 and met[f"{s}-constant"]["estimate"][0]>0 and
                      a["changed"]>=16 and min(a["gold_first"],a["pay_first"],a["standard_reward"])>=4 and
                      absolute[l]["paid_games"]>0)
    store.freeze(OUT/"normal"/"results.json",dict(absolute=absolute,activity=activity,paired=paired,
        eligible_for_40=bool(all(passes) and np.mean(gains)>=.10)))


def stopped():
    return (mix.research.RUN/"pause.requested").exists()


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if not mix.read(OUT/"coverage.json")["sufficient"]:
            raise ValueError("Native normal-market coverage gate not met")
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw);head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"training-protocol.json",dict(coverage=r.train.sha(OUT/"coverage.json"),keys=KEYS,blocks=BLOCKS,n=N,fresh=FRESH,
            code={p.name:r.train.sha(p) for p in (Path(__file__),Path(policy.__file__),Path(q.__file__),Path(mix.games.__file__))},
            engine=engine.build_info()["source_hash"],train_bank=ref["replay_banks"]["warmstart"],groups=groups,backbone=head,
            parents={s:v[1] for s,v in parents.items()},economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            train="Natural ordinary Gen24 operations until the first prequalified golden hand decision, else unchanged to terminal. Each of 1536 independent normal origins per seed includes seven prespecified fully played alternatives on common draws. Parent untouched. Pay now then original or exact golden play. Play now then original, pay, or best other legal at the next regular decision of this turn. Seventh arm plays then voluntarily defers any positive-price upgrade for rest of turn as training-only economic comparison. Log fallback, realized fees, exact source/slot and public reward-tier witness, untriggered openings and pre-golden deaths. No scripted purchase of third copy, no prior hidden reward bit, no hand fabrication.",
            model="Two learned binary decisions at action time. At the root predict PAY versus GOLDEN. After PAY choose between exact golden play and original; after GOLDEN choose between a legal paid upgrade and highest-score other native action. After .05 utility indifference use original; no forced payment on deployment, no stay lock, mandatory prompts and other moves continue under freely operating economic policy. Fit centered paired terminal utility differences (-rank +2.1 first) with ridge 18 and intercept penalty 2. Four-fold block-disjoint second-stage predictions supply first-stage training returns. Compare real public context to matched constant treatment-effect heads on same roots. No direct supervised labels asserting upgrade is desirable.",
            assessment="Every 4th block reserved; lock both models for both seeds using 36 fit blocks/seed before reading 12 reserved blocks. Report interventional order vs current-turn stay separately from ordinary actor results. Always evaluate final models vs both original parents, economic and equal-data constant on 256 brand-new ungraded normal games, fixed keys. 40-source development only if both state heads gain vs own original, economic and constant, equal mean gain vs originals >=.10, >=16 actual changes and >=4 each pay-first, golden-first, standard reward observation in each seed. Conditional effects are not formal proof of optimal investment or winning ability."))
        if mode=="register":return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.22)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda");experts=d.controls.experts(cat,raw)
        rid=cat.by_id["TB_BaconShop_Triples_01"]["cid"]+1
        eng=OUT/"engineering.json"
        if not eng.exists():
            counts={}
            for s in parents:
                key=KEYS[s]-256
                block={a:play(engine,fields[0],net,experts[s],rid,key,16,a) for a in policy.ARMS}
                gs=list(aligned(block));ok=[g for g in gs if g["parent"]["golden_root"]]
                *_,untouched=mix.games.rollout(engine,fields[0][0],net,key,16,experts[s],trace=True,source_order=fields[0][1])
                if not all(a["native_seed"]==b["native_seed"] and same_game(a,b) for a,b in zip(block["parent"],untouched,strict=True)):
                    raise ValueError("Golden measurement wrapper did not reproduce the untouched native economic actor")
                ordered=sum(all(g[k]["after_first"] and g[k]["after_first"]["available"] for k in ("pay_play","play_pay")) for g in ok)
                if not ordered:
                    raise ValueError("No two feasible golden investment orders in engineering games")
                counts[s]=dict(origins=len(gs),eligible=len(ok),both_orders_supported=ordered,terminals=len(gs)*(1+len(block)),
                               parent_replication=True)
                c.gzip_write(OUT/str(s)/"order-engineering.json.gz",block)
            store.freeze(eng,counts)
        if mode=="engineering":return
        def src(s,i):return OUT/str(s)/f"order-{i:03d}.json.gz"
        for i in range(BLOCKS):
            for s in parents:
                if stopped():return
                if not src(s,i).exists():
                    field=fields[hero.field_for(i)];key=KEYS[s]+64*i
                    block={a:play(engine,field,net,experts[s],rid,key,N,a) for a in policy.ARMS}
                    roots=sum(g["parent"]["golden_root"] is not None for g in aligned(block))
                    c.gzip_write(src(s,i),block)
                    print(s,i,"assigned",N,"eligible",roots,"complete native games",N*len(block),flush=True)
        weights={};fit_origins={}
        for s in parents:
            groups_fit=[]
            origins=set()
            for i in (b for b in range(BLOCKS) if b%4!=3):
                panel=c.read_gz(src(s,i))
                keys={z["native_seed"] for z in panel["parent"]}
                if len(keys)!=N or not keys.isdisjoint(origins):
                    raise ValueError("Repeated or missing assigned origin across fit and reserved blocks")
                origins.update(keys)
                groups_fit.append((i,[g for g in aligned(panel) if g["parent"]["golden_root"]]))
            fit_origins[s]=origins
            weights[s]={role:fit(groups_fit,role) for role in ("constant","state")}
        store.freeze(OUT/"locked.json",weights)
        results={}
        for s in parents:
            held=[c.read_gz(src(s,i)) for i in range(BLOCKS) if i%4==3]
            keys=[z["native_seed"] for panel in held for z in panel["parent"]]
            if len(set(keys))!=len(keys) or not fit_origins[s].isdisjoint(keys):
                raise ValueError("Reserved origins overlap estimation or one another")
            results[s]=evidence(held,weights[s])
        store.freeze(OUT/"held.json",results)
        evaluate(engine,fields[0],net,parents,experts,rid,weights)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","engineering","train"))
    main(p.parse_args().mode)
