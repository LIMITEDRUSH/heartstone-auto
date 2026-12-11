"""Counterfactual returns at natural paid-upgrade and voluntary end-turn choices of the frozen donor."""
import gzip
import json
from pathlib import Path

import train_anchored_recruit37 as ref
import train_investment_gate37 as gate

np, torch, mix, c, L = ref.np, ref.torch, ref.mix, ref.c, gate.L
OUT = mix.research.OUT / "donor-investment-v1"
RUN = mix.research.RUN.parent / "donor-investment-v1"
START, BLOCKS, SIZE, LIMIT, FUTURES = 1_031_000_000, 16, 24, 48, 4


def track(seats, source_order):
    exposures = [set() for _ in seats.original_halls]
    draw = seats.draw
    def traced(lane, episode, seat, turn, label, count):
        index = draw(lane,episode,seat,turn,label,count)
        if label == "board":
            band = turn if turn in source_order else min(source_order,key=lambda t:(abs(t-turn),-t))
            exposures[lane].add((turn,seat,source_order[band][index]))
        return index
    seats.draw = traced
    return exposures


def capture(engine, bank, order, model, key):
    env = gate.fnd.env_at(engine,SIZE,key)
    seats = c.MappedSeats(env,bank,list(range(SIZE)),[key]*SIZE)
    exposed = track(seats,order)
    filt = c.action_filter(model,env.n_slots)
    rng = np.random.default_rng(key)
    assignments = rng.permutation([(t,w) for t in (3,5,7,9,11,13) for w in (0,1)]*2)
    live = np.ones(SIZE,bool)
    found = {}
    for _ in range(4000):
        obs,own,actions = c.observation(env,seats,live)
        if len(own):
            lanes = own//8
            f = obs["features"][own]
            turns = np.rint(f[:,0]*20).astype(int)
            masks,scores = c.policy_scores(model,obs,own,filt)
            greedy = scores.argmax(1)
            eligible = ((turns>=assignments[lanes,0]) & (f[:,L.F["pending"][0]]>0) &
                        masks[:,L.A_UPGRADE] & (f[:,11]>0))
            chosen = np.where(assignments[lanes,1],L.A_UPGRADE,L.A_END)
            take = eligible & (greedy==chosen)
            for j in np.flatnonzero(take):
                lane = int(lanes[j])
                seal = c.seal_lane(env,lane,filt,seats)
                row = dict(lane=lane, key=key, native=seal["native"]["game"]["seed"],
                    stratum="paid" if chosen[j]==L.A_UPGRADE else "end", assigned_from_turn=int(assignments[lane,0]),
                    turn=int(turns[j]), tier=round(6*float(f[j,10])), cost=round(10*float(f[j,11])),
                    gold=round(10*float(f[j,7])), actual=int(greedy[j]), root=c.lane_hash(seal),
                    observed=[c.array_sha(a) for a in (f[j],obs["cards"][own[j]],masks[j])],
                    prefix_sources=sorted(exposed[lane]))
                found[lane]=(row,seal)
            live[lanes[take]]=False
            actions[own[~take]]=greedy[~take]
            filt.record(own[~take],greedy[~take])
        if not live.any():
            break
        c.step(env,live,actions,obs)
        if not live.any():
            break
    if live.any():
        raise ValueError("Donor prefix watchdog")
    return dict(key=key,assigned=assignments.tolist(),found=[found[i] for i in sorted(found)])


def forks(engine,bank,order,model,parent,roots):
    specs = [(i,k,a) for i,(r,_) in enumerate(roots) for k in range(FUTURES)
             for a in (("invest","hold","parent_ops") if r["stratum"]=="paid" else ("invest","hold"))]
    seals, futures = [], []
    for i,k,_ in specs:
        r,seal=roots[i]
        future=gate.fnd.keyed("donor-investment-future",r["key"],r["lane"],k)
        game={**seal["native"]["game"],"rng":{"s":[gate.fnd.keyed("donor-investment-native",future,j) for j in range(4)]}}
        seals.append({**seal,"native":{**seal["native"],"game":game},"sampler_seed":future})
        futures.append(future)
    n=len(specs)
    env=gate.fnd.env_at(engine,n,START+500_000)
    seats=c.MappedSeats(env,bank,[s["logical_hall"] for s in seals],futures)
    filt=c.action_filter(model,env.n_slots)
    restored=[gate.fnd.fork.install(env,lane,seal,seats,filt) for lane,seal in enumerate(seals)]
    paired={}
    for (i,k,_),digest in zip(specs,restored,strict=True):
        if paired.setdefault((i,k),digest)!=digest:
            raise ValueError("Unmatched alternative or future")
    if len(set(paired.values()))!=len(paired):
        raise ValueError("Duplicate root/future identity")
    exposures=track(seats,order)
    first=np.ones(n,bool)
    live=np.ones(n,bool)
    marks=np.zeros(n,int)
    acts=[[] for _ in specs]
    for _ in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        if len(own):
            masks,scores=c.policy_scores(model,obs,own,filt)
            f=obs["features"][own]
            lanes=own//8
            turns=np.rint(20*f[:,0]).astype(int)
            selected=scores.argmax(1)
            swap=[]
            for j,lane in enumerate(lanes):
                i,k,arm=specs[lane]
                r=roots[i][0]
                opening=first[lane]
                if opening:
                    public=[c.array_sha(a) for a in (f[j],obs["cards"][own[j]],masks[j])]
                    if public!=r["observed"] or selected[j]!=r["actual"]:
                        raise ValueError("Fork did not reproduce the exact visible root and autonomous choice")
                if opening and arm!="hold":
                    selected[j]=L.A_UPGRADE
                elif arm=="hold" and turns[j]==r["turn"] and masks[j,L.A_UPGRADE] and f[j,11]>0:
                    scores[j,L.A_UPGRADE]=-np.inf
                    selected[j]=scores[j].argmax()
                elif arm=="parent_ops" and turns[j]<=r["turn"]+1 and selected[j]!=L.A_UPGRADE:
                    swap.append(j)
            if swap:
                ix=np.asarray(swap)
                parent_mask,ps=c.policy_scores(parent,obs,own[ix],filt)
                if not np.array_equal(parent_mask,masks[ix]):
                    raise ValueError("Donor and original parent have different effective support")
                ps[:,L.A_UPGRADE]=-np.inf
                selected[ix]=ps.argmax(1)
            if not masks[np.arange(len(own)),selected].all():
                raise ValueError("Intervention left native/effective support")
            for j,lane in enumerate(lanes):
                acts[lane].append([int(turns[j]),int(selected[j])])
            first[lanes]=False
            actions[own]=selected
            filt.record(own,selected)
        done,info=c.step(env,live,actions,obs)
        marks[done]=info["placement"][done*8]
        if not live.any():
            break
    if live.any() or first.any() or not np.all((marks>=1)&(marks<=8)):
        raise ValueError("Unfinished diagnostic suffix")
    return [dict(root=roots[i][0]["root"],future=futures[lane],arm=a,rank=int(marks[lane]),
                 restored=restored[lane],actions=acts[lane],suffix_sources=sorted(exposures[lane]))
            for lane,(i,k,a) in enumerate(specs)]


def interval(x):
    if not x:
        return None
    x=np.asarray(x)
    draws=np.random.default_rng(10311005).choice(x,(10000,len(x)),replace=True).mean(1)
    return dict(roots=len(x),mean=float(x.mean()),interval=np.quantile(draws,[.025,.975]).tolist())


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,source=ref.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field,_=mix.fields(bank,raw)
        bank,order=field[0]
        head=mix.read(ref.donor.HEAD)
        ref.train.old.expect_sha(Path(head["path"]),head["sha256"])
        ref.store.freeze(OUT/"protocol.json",dict(start=START,blocks=BLOCKS,halls_per_block=SIZE,
            max_roots_per_stratum=LIMIT,paired_futures=FUTURES,head=head,composition=ref.train.sha(ref.donor.ANCHOR),
            train_bank=source["replay_banks"]["warmstart"],native=engine.build_info()["source_hash"],
            parent_ops=parents[29003][1],code=ref.train.sha(Path(__file__)),
            entry="Preassign every fresh independent hall to paid upgrade or explicit End Turn with paid upgrade affordable, and a lower-bound turn among 3,5,7,9,11,13. Select the first qualifying actual greedy ordinary decision after that bound. At most one per hall. In ascending block/lane order keep at most 48 per stratum. Finish all roster acquisition before reading suffix ranks.",
            arms="Invest now followed by unrestricted donor. Hold masks paid upgrades until the next turn, otherwise runs donor. On naturally paid roots only a third arm invests now and uses original 29003 for all non-upgrade choices through the following recruit turn, conditional on the donor binary upgrade decision on its own trajectory. Return to donor at T+2. Do not intervene on free/passive tier changes. All future streams separate from acquisition.",
            analysis="Equal-weight independent roots after averaging four paired futures. Report chosen action vs alternate within each stratum (opposite sign for naturally ending). On paid roots compare normal donor operations vs swapped parent operations. Point and percentile 95% fixed training-bank root intervals; exploratory single pretrained donor. No labels, no qualification, no sealed source."))
        if register:
            return
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.2)
        prior=ref.donor.war.Composition(catalog,raw)
        model=ref.Composed(c.load_policy(head["path"],"cuda"),prior,mix.read(ref.donor.ANCHOR)["weights"]).eval()
        parent=c.load_policy(parents[29003][0],"cuda")
        kept=[]
        count={"paid":0,"end":0}
        attempts=[]
        for b in range(BLOCKS):
            if (mix.research.RUN/"pause.requested").exists():
                return
            private=RUN/f"capture-{b:02d}.json.gz"
            if not private.exists():
                record=capture(engine,bank,order,model,START+b*10000)
                data=gzip.compress(json.dumps(record,separators=(",",":")).encode(),compresslevel=3,mtime=0)
                ref.store.durable(private,lambda f:f.write(data))
            record=json.loads(gzip.decompress(private.read_bytes()))
            attempts.append(dict(key=record["key"],assigned=record["assigned"],
                qualifying=[r["lane"] for r,_ in record["found"]],archive_sha=ref.train.sha(private)))
            for r,seal in record["found"]:
                if count[r["stratum"]]<LIMIT:
                    kept.append((r,seal))
                    count[r["stratum"]]+=1
            if min(count.values())==LIMIT:
                break
        if len({r["native"] for r,_ in kept})!=len(kept):
            raise ValueError("Repeated original lobby")
        ref.store.freeze(OUT/"roots.json",dict(count=count,attempts=attempts,selected=[r for r,_ in kept]))
        results=[]
        for start in range(0,len(kept),6):
            if (mix.research.RUN/"pause.requested").exists():
                return
            f=OUT/f"suffix-{start:03d}.json.gz"
            if not f.exists():
                c.gzip_write(f,forks(engine,bank,order,model,parent,kept[start:start+6]))
            results.extend(c.read_gz(f))
        by_key={(r["root"],r["future"],r["arm"]):r for r in results}
        delta={"natural_paid":[],"natural_end":[],"operations_after_paid":[]}
        for r,_ in kept:
            chosen,ops=[],[]
            for k in range(FUTURES):
                future=gate.fnd.keyed("donor-investment-future",r["key"],r["lane"],k)
                def rank(arm):
                    return by_key[r["root"],future,arm]["rank"]
                gain=rank("hold")-rank("invest")
                chosen.append(gain if r["stratum"]=="paid" else -gain)
                if r["stratum"]=="paid":
                    ops.append(rank("parent_ops")-rank("invest"))
            delta["natural_"+r["stratum"]].append(float(np.mean(chosen)))
            if ops:
                delta["operations_after_paid"].append(float(np.mean(ops)))
        expected=FUTURES*(3*count["paid"]+2*count["end"])
        if len(results)!=len(by_key) or len(by_key)!=expected:
            raise ValueError("Missing or duplicated intervention terminal")
        ref.store.freeze(OUT/"results.json",dict(roots=count,terminals=expected,candidate_halls=len(attempts)*SIZE,
            benefit={k:interval(v) for k,v in delta.items()},root_differences=delta))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
