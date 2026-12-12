"""Learn repeated post-investment shop decisions from paired natural game returns."""
import argparse
from pathlib import Path
import paid_shop_redraw_policy37 as policy
import train_hero_operations37 as hero

d, np, L = policy.d, policy.np, policy.L
r,mix,c,store=d.r,d.mix,d.c,d.store
OUT=policy.support.OUT
KEYS={19001:135_819_000,29003:139_819_000}
FRESH=tuple(143_819_000+i*64 for i in range(8))
ROLES=("treasury","shop")
N,UPDATES=32,96


def paused():
    return (mix.research.RUN/"pause.requested").exists()


def play(engine,field,net,actor,key):
    _,_,rows=mix.games.rollout(engine,field[0],net,key,N,actor,trace=True,source_order=field[1])
    for i,row in enumerate(rows):
        if not row["sources"] or len(row["actions"])!=actor.steps[i]:raise ValueError("Incomplete native game")
        events=actor.events[i]
        for step,turn,base,reroll,_,fee in events:
            if (row["actions"][step]!=(L.A_REFRESH if reroll else base) or fee<=0 or
                    not any(v["price"]>0 and v["decision"]<step for v in row["upgrades"])):
                raise ValueError("Redraw opportunity lost its native action or paid predecessor")
        if any(sum(e[3] for e in events if e[1]==turn)>2 for turn in set(e[1] for e in events)):
            raise ValueError("Learned redraw limit exceeded")
        row["redraw_decisions"]=events
        row["purchase_after_redraw"]=actor.redraw_purchase[i]
        for before,step,turn,action,_,_ in row["purchase_after_redraw"]:
            if (row["actions"][step]!=action or before>=step or not any(
                e[0]==before and e[1]==turn and e[3] for e in events)):
                raise ValueError("Post-redraw purchase lacks same-turn pre-action evidence")
    return rows


def pair(engine,field,net,expert,market,role,w,key):
    arms=[];grads=[]
    for side in range(2):
        actor=policy.Policy(expert,market,N,key,w,role,side)
        arms.append(play(engine,field,net,actor,key));grads.append(actor.gradient)
    if ([v["native_seed"] for v in arms[0]]!=[v["native_seed"] for v in arms[1]] or
        len(set(v["native_seed"] for v in arms[0]))!=N):
        raise ValueError("Different paired origins")
    ranks=np.array([[v["placement"] for v in arm] for arm in arms])
    utility=-ranks+2.1*(ranks==1)
    # Two independent policy streams conditional on the same root and environment
    # randomness. Each sibling is an action-independent baseline for the other.
    gradient=((utility[0]-utility[1])[:,None]*(grads[0]-grads[1])).mean(0)/2
    return arms,gradient


def improve(w,m,v,g,i):
    g=g/max(1.,np.linalg.norm(g))
    m=.9*m+.1*g;v=.999*v+.001*g**2
    w=w*(1-.04*.0005)+.04*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1.e-8)
    if not np.isfinite(w).all():raise ValueError("Invalid representation update")
    return w,m,v


def evaluate(engine,field,net,parents,experts,market):
    lock=mix.read(OUT/"locked.json")
    runs={};cover={}
    for s,(p,h) in parents.items():
        r.train.old.expect_sha(p,h);parent=c.load_policy(p,"cuda")
        for role in ("parent","economic",*ROLES):
            label=f"{s}-{role}";blocks=[]
            for key in FRESH:
                if paused():return
                path=OUT/"normal"/label/f"{key}.json.gz"
                if not path.exists():
                    if role in ROLES:
                        actor=policy.Policy(experts[s],market,N,key,np.array(lock[label]),role)
                        rows=play(engine,field,net,actor,key)
                    else:
                        _,_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else net,key,N,
                            None if role=="parent" else experts[s],trace=True,source_order=field[1])
                    c.gzip_write(path,rows)
                blocks.append(c.read_gz(path))
            runs[label]=blocks
            if role in ROLES:
                rows=sum(blocks,[]);ev=[v["redraw_decisions"] for v in rows]
                cover[label]=dict(eligible_roots=sum(map(bool,ev)),redraw_roots=sum(any(e[3] for e in row) for row in ev),
                    buy_now_roots=sum(any(not e[3] for e in row) for row in ev),
                    charges=sum(e[5] for row in ev for e in row if e[3]),redraws=sum(e[3] for row in ev for e in row),
                    redraw_then_buy_same_turn_before_next_refresh=sum(len(v["purchase_after_redraw"]) for v in rows))
    absolute={k:mix.dev.score(sum(b,[])) for k,b in runs.items()}
    comparisons={};passes=[];gains=[]
    for s in parents:
        label=f"{s}-shop";ctl=f"{s}-treasury";economic=f"{s}-economic"
        refs=[f"{p}-parent" for p in parents]+[economic,ctl]
        comparisons[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
        v=comparisons[label];gain=v[f"{s}-parent"]["estimate"][0];gains.append(gain)
        passes.append(gain>0 and v[economic]["estimate"][0]>0 and v[ctl]["estimate"][0]>0 and
            min(cover[label]["redraw_roots"],cover[label]["buy_now_roots"],absolute[label]["paid_then_buy_and_play_or_magnetize"])>=16)
    store.freeze(OUT/"normal/results.json",dict(absolute=absolute,paired=comparisons,activity=cover,
        qualifies=bool(all(passes) and np.mean(gains)>=.10)))


def main(mode):
    with mix.research.run_lock(OUT):
        if not mix.read(OUT/"coverage.json")["qualifies"]:raise ValueError("Training exposure did not qualify")
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");fields,groups=mix.fields(bank,raw)
        head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"training-protocol.json",dict(qualification=r.train.sha(OUT/"coverage.json"),
            files={p.name:r.train.sha(p) for p in (Path(__file__),Path(policy.__file__),Path(policy.support.__file__),Path(mix.games.__file__))},
            bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],parents={s:v[1] for s,v in parents.items()},
            donor=head,economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},groups=groups,
            keys=KEYS,updates=UPDATES,roots=N,siblings=2,features=policy.FEATURES,treasury_first_features=policy.BASIC,
            question="The repeated post-upgrade buy/paid-refresh choice occurred many times, yet the existing behavior almost never sampled a refresh there. The earlier proposal to unbound every residual family failed its gate. Learn only this exact resource allocation choice on new normal openings. Real shops are exposed after paying; no private stock, upcoming cards, rival state or terminal labels are policy inputs.",
            design="If original Gen24 greedily buys a minion at an eligible opportunity it can either buy immediately or pay the actual refresh fee and reconsider the resulting normal decision with the same policy. Up to two learned redraws per turn, other legitimate organic actions remain unrestricted. Two independent seed-specific economic strategies; each runs both matched arms. TREASURY zeros shop features; SHOP uses visible copy count, tribes, printed effects, relative body, alternative buy and relative redraw score in addition to common economy. A negative initial intercept gives exact greedy economic start in both. No forced investment.",
            learning="96 fixed updates x32 ordinary native roots x2 independent redraw streams per update per arm/seed; 24576 complete training games. Mean unbiased paired likelihood-ratio gradient of terminal -rank +2.1*first. Independent sibling baselines, no truncation at death, equal weight per root, all roots including those without events kept, no per-episode division by opportunity count. Training redraw p=.08+.84*sigmoid(xw), exact score trace. Adam ascent .04 with grad norm cap one, weight decay .0005; greedy deployment score>0. All seven recorded opponents with native profiles; same train keys and matched exposure grouping. No interim checkpoint selection.",
            gates="At the single locked endpoint, 256 prescheduled fresh normal training-bank origins per candidate and comparator. To qualify for exposed 40, SHOP must beat the seed-matched treasury, economic and original parent on mean rank for each seed, equal own-parent gain >=.10, >=16 actual redraw, >=16 buy-now roots and >=16 actual paid then buy-and-play roots per seed. Report other parent and fixed-root paired intervals and first/top4/eighth. Formal confirmation separate.",fresh=FRESH))
        if mode=="register":return
        r.torch.set_num_threads(1);r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        net=c.load_policy(head["path"],"cuda");market=policy.Cards(cat);experts=d.controls.experts(cat,raw)
        if not (OUT/"engineering.json").exists():
            key=KEYS[19001]-128;w=policy.initial()
            _,_,base=mix.games.rollout(engine,fields[0][0],net,key,N,experts[19001],trace=True,source_order=fields[0][1])
            fixtures={}
            for role in ROLES:
                greedy=policy.Policy(experts[19001],market,N,key,w,role)
                rr=play(engine,fields[0],net,greedy,key)
                if any(any(x[k]!=y[k] for k in x) for x,y in zip(base,rr,strict=True)):
                    raise ValueError("Initialization differs from economic start")
                arms,g=pair(engine,fields[0],net,experts[19001],market,role,w,key)
                if not np.linalg.norm(g)>0 or (role=="treasury" and np.any(g[policy.BASIC:])):
                    raise ValueError("Bad empirical actor gradient")
                fixtures[role]=dict(gradient=g.tolist(),redraw=sum(e[3] for arm in arms for row in arm for e in row["redraw_decisions"]),
                    parity_sha=c.sha(c.canonical(arms)))
            if fixtures["shop"]["parity_sha"]!=fixtures["treasury"]["parity_sha"] or not np.any(np.array(fixtures["shop"]["gradient"])[policy.BASIC:]):
                raise ValueError("Paired initial exploration or extra gradient failed")
            store.freeze(OUT/"engineering.json",fixtures)
        if mode=="engineering":return
        for i in range(1,UPDATES+1):
            for s in parents:
                for role in ROLES:
                    if paused():return
                    path=OUT/str(s)/role/f"update-{i:03d}.json"
                    if path.exists():continue
                    w=policy.initial();m=np.zeros_like(w);v=m.copy()
                    if i>1:
                        state=mix.read(path.parent/f"update-{i-1:03d}.json")
                        if state["next_key"]!=KEYS[s]+64*i:raise ValueError("Changed recovery key")
                        w,m,v=(np.array(state[k]) for k in ("w","m","v"))
                    key=KEYS[s]+64*i;field=hero.field_for(i-1)
                    arms,g=pair(engine,fields[field],net,experts[s],market,role,w,key)
                    w,m,v=improve(w,m,v,g,i)
                    tape=path.with_suffix(".json.gz")
                    digest=c.gzip_write(tape,arms)
                    store.freeze(path,dict(update=i,seed=s,role=role,key=key,next_key=key+64,field=field,
                        w=w.tolist(),m=m.tolist(),v=v.tolist(),gradient=g.tolist(),games=2*N,tape_sha=digest))
                    print(s,role,i,"roots",N,"gradient",round(float(np.linalg.norm(g)),3),flush=True)
        store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{UPDATES:03d}.json")["w"] for s in parents for role in ROLES})
        if not (OUT/"normal/results.json").exists():evaluate(engine,fields[0],net,parents,experts,market)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","train"))
    main(parser.parse_args().mode)
