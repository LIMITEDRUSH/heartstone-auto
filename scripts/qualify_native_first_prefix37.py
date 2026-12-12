"""Recheck actual first-place and matched non-first prefixes against new native futures and operators."""
import argparse
import json
from pathlib import Path

import train_native_order37 as order
import stratified_recruit_returns37 as forks

np, torch, c, mix, r, study, base, store, L = order.np, order.torch, order.c, order.mix, order.r, order.study, order.base, order.store, order.L
OUT = order.OUT.parent / "first-place-prefix-v1"
RUN = order.RUN.parent / OUT.name
TURN, FUTURES = 11, 8
ROLES = ("direct","whole")


def register():
    register_path=OUT/"pairs.json"
    if not register_path.exists():
        pairs,files,totals={},{},{}
        for s in order.KEYS:
            pairs[s]=[]
            counts=dict(openings=0, neither=0,both=0,discordant=0)
            for i in range(1,129):
                paths=[order.receipt(s,k,i).with_suffix(".json.gz") for k in ROLES]
                files[f"{s}-{i}"]=[r.train.sha(p) for p in paths]
                groups=[c.read_gz(p) for p in paths]
                for h,(a,b) in enumerate(zip(*groups,strict=True)):
                    if a["native_seed"]!=b["native_seed"]:
                        raise ValueError("Historical start mismatch")
                    counts["openings"]+=1
                    wins=(a["placement"]==1,b["placement"]==1)
                    if sum(wins)!=1:
                        counts["both" if all(wins) else "neither"]+=1
                        continue
                    counts["discordant"]+=1
                    pairs[s].append(dict(i=i,h=h,native=a["native_seed"],winner=ROLES[wins.index(True)],
                                         original_ranks=[a["placement"],b["placement"]]))
            totals[s]=counts
        store.freeze(register_path,dict(tapes=files,counts=totals,pairs=pairs))
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),manifest=r.train.sha(register_path),
        sources=185,bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        origin_protocol=r.train.sha(order.OUT/"protocol.json"),native=study.repair.NEW,turn=TURN,futures=FUTURES,
        actors={s:mix.read(order.receipt(s,"whole",64))["checkpoint"] for s in order.KEYS},
        reason="A prior archive sampled different before-T9/11 top-two and ordinary economic games and had sparse "
        "replicated firsts. Here keep ALL first-discordant pairs among the two full-native normal training arms' "
        "first 4096 shared openings per seed. Looked at original totals (28/26 discordant, zero shared firsts) "
        "to establish sample availability. Both paths of the SAME opening are retained through first owned T11 "
        "decision, before any T11 recorded draws. Absent T11 keeps the actual previously fixed placement. Verify "
        "every original accepted action, complete source stream and outcome; no new hidden state for the policy.",
        test="From each prefix use 8 independent indexed native and recorded-board futures with common draws across "
        "the within-opening siblings and both continuers. Retain prior realized state, current visible shop and "
        "history. Fixed common own whole64 policy, greedy and independently sampled with matched action noise "
        "per future. Primary stochastic continuation. Equal origin, independent root bootstrap within training "
        "seed. A naturally reached paid first-prefix qualifies for later practice only if EACH seed has >=4 "
        "distinct pre-T11-paid, still live winner prefixes with new firsts in both future halves, new firsts from "
        "live winner prefixes >=8% of all prespecified winner suffix slots, positive primary mean rank gain versus matched nonwinner, "
        "joint 95% rank lower>0, and >=4 distinct such pre-paid winning prefixes where the two continuers "
        "differ in at least one matched future's first indicator. Prior history includes own and rivals' "
        "health, so any positive contrast concerns these reached states, not a causal card label. Never use "
        "original win as an action label, or this case-control subset as ordinary win-rate evidence."))


def seats_for(env,field,lanes,keys):
    seats=c.MappedSeats(env,field[0],lanes,keys)
    log=[[] for _ in lanes]
    original=seats.draw
    def draw(lane,ep,side,turn,label,count):
        k=original(lane,ep,side,turn,label,count)
        if label=="board":
            band=turn if turn in field[0] else min(seats.turns,key=lambda t:(abs(t-turn),-t))
            log[lane].append([turn,side,field[1][band][k]])
        return k
    seats.draw=draw
    return seats,log


def capture(field,s,i,role,pairs,manifest):
    tape=order.receipt(s,role,i).with_suffix(".json.gz")
    r.train.old.expect_sha(tape,manifest["tapes"][f"{s}-{i}"][ROLES.index(role)])
    rows=c.read_gz(tape)
    lanes=[v["h"] for v in pairs]
    key=order.KEYS[s]+128*i
    source=forks.new_env(study.engine,32,key)
    states=[source.save(j) for j in lanes]
    del source
    env=forks.new_env(study.engine,len(lanes),key)
    for j,state in enumerate(states):
        env.load(j,state)
    seats,log=seats_for(env,field,lanes,[key]*len(lanes))
    filt=c.action_filter(base.p.filter_spec(),env.n_slots)
    active=np.ones(len(lanes),bool)
    cursors=np.zeros(len(lanes),int)
    last_turn=np.zeros(len(lanes),int)
    found=[None]*len(lanes)
    for _ in range(4000):
        pre=env.observe()
        for h in np.flatnonzero(active & pre["ready"][::8] & (np.rint(20*pre["features"][::8,0])==TURN)):
            if found[h] is not None:
                continue
            seal=c.seal_lane(env,int(h),filt,seats)
            if any(m is not None and m[1]>=TURN for m in seal["sampler_done"]):
                raise ValueError("A future opponent was already observed")
            if seal["native"]["game"]["seed"]!=pairs[h]["native"]:
                raise ValueError("Unexpected archived native identity")
            hashed=c.lane_hash(seal)
            seal["sampler_rng_json"]=json.dumps(seal.pop("sampler_rng"),sort_keys=True)
            player=seal["native"]["game"]["players"][0]
            seen=rows[lanes[h]]
            found[h]=dict(seal=seal,hash=hashed,
                own_hash=[c.array_sha(pre[k][8*h]) for k in ("features","cards","action_mask")],
                reached=True,paid=any(u["price"]>0 and u["decision"]<cursors[h] for u in seen["upgrades"]),
                at=int(cursors[h]),tier=player["tier"],health=player["health"],armor=player["armor"],
                board=[(m["card"],m["atk"],m["hp"]) for m in player["board"]],sources=list(log[h]))
        obs,own,actions=c.observation(env,seats,active)
        if len(own):
            masks=filt.apply(obs["features"][own],obs["action_mask"][own],own)
            for j,slot in enumerate(own):
                h=int(slot)//8
                a=rows[lanes[h]]["actions"][cursors[h]]
                last_turn[h]=round(20*float(obs["features"][slot,0]))
                if not masks[j,a]:
                    raise ValueError("Illegal historical action")
                actions[slot]=a
                cursors[h]+=1
            filt.record(own,actions[own])
        done,info=c.step(env,active,actions,obs)
        for h in done:
            row=rows[lanes[h]]
            if (row["placement"]!=int(info["placement"][8*h]) or cursors[h]!=len(row["actions"]) or
                    row["sources"]!=log[h] or row["native_seed"]!=pairs[h]["native"]):
                raise ValueError("Recorded action/source/terminal history did not reproduce")
            if found[h] is None:
                if last_turn[h]>=TURN:
                    raise ValueError("A later decision was reached without sealing T11")
                found[h]=dict(reached=False,rank=row["placement"],paid=any(u["price"]>0 for u in row["upgrades"]))
            found[h].update(pair=pairs[h],role=role)
        if not active.any():
            return found
    raise ValueError("Incomplete archived training prefix")


def branches(field,actor,s,pair,origins):
    specs=[(p,j) for p in origins if p["reached"] for j in range(FUTURES) for _ in range(2)]
    results={(p["role"],mode):([p["rank"]]*FUTURES if not p["reached"] else [None]*FUTURES)
             for p in origins for mode in ("greedy","sample")}
    source_lists=[]
    if specs:
        new_keys=[forks.F.keyed("native-winner-prefix",s,pair["native"],j) for _,j in specs]
        env=forks.new_env(study.engine,len(specs),new_keys[0])
        seats,source_lists=seats_for(env,field,[pair["h"]]*len(specs),new_keys)
        filt=c.action_filter(base.p.filter_spec(),env.n_slots)
        streams=[]
        for k,((p,j),future) in enumerate(zip(specs,new_keys,strict=True)):
            seal=dict(p["seal"])
            seal["sampler_rng"]=json.loads(seal.pop("sampler_rng_json"))
            if c.lane_hash(seal)!=p["hash"]:
                raise ValueError("Training prefix changed on disk")
            g=dict(seal["native"]["game"], rng={"s":[forks.F.keyed("native-winner-rng",future,a) for a in range(4)]})
            fresh=dict(seal,native=dict(seal["native"],game=g),sampler_seed=future)
            forks.F.fork.install(env,k,fresh,seats,filt)
            streams.append(np.random.default_rng([future,9723]))
        pre=env.observe()
        for k,(p,_) in enumerate(specs):
            if [c.array_sha(pre[z][k*8]) for z in ("features","cards","action_mask")]!=p["own_hash"]:
                raise ValueError("Fresh future modified the starting decision")
        live=np.ones(len(specs),bool)
        for _ in range(4000):
            obs,own,moves=c.observation(env,seats,live)
            if len(own):
                f=obs["features"][own]
                cards=obs["cards"][own]
                mask=filt.apply(f,obs["action_mask"][own],own)
                ff,ii=base.d.public(f,cards)
                heroes=cards[:,L.C["hero"][0]:L.C["powers"][1]].astype(np.int32)
                act=mask.argmax(1)
                active=np.flatnonzero(mask.sum(1)>1)
                if len(active):
                    with torch.inference_mode():
                        lp=actor(*(torch.from_numpy(v[active]) for v in (ff,ii,mask,heroes))).log_softmax(1).numpy()
                    for j,idx in enumerate(active):
                        h=int(own[idx])//8
                        score=lp[j]+streams[h].gumbel(size=245) if h%2 else lp[j]
                        act[idx]=score.argmax()
                if not mask[np.arange(len(own)),act].all():
                    raise ValueError("Illegal new continuation")
                moves[own]=act
                filt.record(own,act)
            done,info=c.step(env,live,moves,obs)
            for h in done:
                origin,j=specs[h]
                results[origin["role"],"sample" if h%2 else "greedy"][j]=int(info["placement"][h*8])
            if not live.any():
                break
        if live.any():
            raise ValueError("Incomplete resampled future")
        seen={}
        for k,logs in enumerate(source_lists):
            for turn,seat,source in logs:
                key=(specs[k][1],turn,seat)
                if seen.setdefault(key,source)!=source:
                    raise ValueError("Mismatch in paired new recorded future")
    return dict(pair=pair,origins=[{k:v for k,v in p.items() if k!="seal"} for p in origins],
        results={f"{a}-{b}":v for (a,b),v in results.items()},future_sources=source_lists)


def summarize(all_rows):
    stats,boots,points={},{},[]
    rng=np.random.default_rng(781735037)
    for seed,rows in all_rows.items():
        contrasts=[]
        converted=actionable=paid_live=new_first=0
        nlive=dict(winner=0,sibling=0)
        rates={k:[] for k in ("winner-sample","sibling-sample","winner-greedy","sibling-greedy")}
        for row in rows:
            win=row["pair"]["winner"]
            sibling=next(k for k in ROLES if k!=win)
            for role,prefix in ((win,"winner"),(sibling,"sibling")):
                nlive[prefix]+=int(any(p["role"]==role and p["reached"] for p in row["origins"]))
                for mode in ("sample","greedy"):
                    rates[prefix+"-"+mode].append(row["results"][role+"-"+mode])
            a,b=np.array(rates["winner-sample"][-1]),np.array(rates["sibling-sample"][-1])
            if any(p["role"]==win and p["reached"] for p in row["origins"]):
                new_first+=int((a==1).sum())
            if any(p["role"]==win and p["reached"] and p["paid"] for p in row["origins"]):
                paid_live+=1
                converted+=int((a[:4]==1).any() and (a[4:]==1).any())
                actionable+=int(np.any((a==1)!=(np.array(rates["winner-greedy"][-1])==1)))
            contrasts.append(np.mean(b-a))
        x=np.array(contrasts)
        boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
        absolute={}
        for k,values in rates.items():
            a=np.array(values)
            absolute[k]=dict(rank=float(a.mean()),first=int((a==1).sum()),top4=int((a<=4).sum()),
                             eighth=int((a==8).sum()),slots=int(a.size),distinct_first_origins=int((a==1).any(1).sum()))
        q=absolute["winner-sample"]
        stats[seed]=dict(origins=len(rows),absolute=absolute,live_at_cutoff=nlive,
            new_complete_suffixes=sum(nlive.values())*2*FUTURES,previously_fixed_slots=(2*len(rows)-sum(nlive.values()))*2*FUTURES,
            new_sampled_winner_prefix_firsts=new_first,paid_live=paid_live,both_halves_first=converted,
            different_first_by_continuer=actionable,gain=float(x.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
            qualifies=bool(converted>=4 and actionable>=4 and new_first/q["slots"]>=.08 and x.mean()>0))
        points.append(x.mean())
        boots[seed]=boot
    ci=np.quantile(np.mean(list(boots.values()),axis=0),[.025,.975]).tolist()
    return dict(seeds=stats,equal_gain=float(np.mean(points)),interval=ci,
                qualifies=bool(all(z["qualifies"] for z in stats.values()) and ci[0]>0))


def run():
    if (OUT/"results.json").exists():
        return
    manifest=mix.read(OUT/"pairs.json")
    field,cat,_,_=study.inputs()
    all_rows={}
    for s in order.KEYS:
        actor=order.restore(cat,s,"whole",64)[0]
        actor.eval()
        rows=all_rows[s]=[]
        pairs=manifest["pairs"][str(s)]
        for i in sorted({v["i"] for v in pairs}):
            if base.paused():
                return
            batch=[v for v in pairs if v["i"]==i]
            p=RUN/str(s)/f"prefixes-{i:03}.json.gz"
            receipt=OUT/str(s)/f"prefixes-{i:03}.json"
            if not receipt.exists():
                captured={k:capture(field,s,i,k,batch,manifest) for k in ROLES}
                digest=c.gzip_write(p,captured)
                store.freeze(receipt,dict(path=str(p),sha256=digest,n=len(batch)))
            r.train.old.expect_sha(p,mix.read(receipt)["sha256"])
            states=c.read_gz(p)
            for j,pair in enumerate(batch):
                dst=OUT/str(s)/f"futures-{i:03}-{pair['h']:02}.json.gz"
                if not dst.exists():
                    c.gzip_write(dst,branches(field,actor,s,pair,[states[k][j] for k in ROLES]))
                rows.append(c.read_gz(dst))
        if len(rows)!=manifest["counts"][str(s)]["discordant"]:
            raise ValueError("Lost an original outcome-discordant opening")
    store.freeze(OUT/"results.json",summarize(all_rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    register()
    if mode=="run":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run()
