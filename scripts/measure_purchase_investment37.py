"""Compare an autonomous minion purchase with investing its gold immediately, from identical new roots."""
import gzip
import json
from pathlib import Path

import measure_donor_investment37 as study

np, torch, c, L, gate, ref, mix = study.np, study.torch, study.c, study.L, study.gate, study.ref, study.mix
OUT = mix.research.OUT / "purchase-investment-v1"
RUN = mix.research.RUN.parent / "purchase-investment-v1"
START, SIZE, BLOCKS, LIMIT, FUTURES = 1_011_000_000, 24, 12, 64, 4


def capture(engine,bank,order,model,key):
    env=gate.fnd.env_at(engine,SIZE,key)
    seats=c.MappedSeats(env,bank,list(range(SIZE)),[key]*SIZE)
    exposed=study.track(seats,order)
    filt=c.action_filter(model,env.n_slots)
    from_turn=np.random.default_rng(key).permutation([3,5,7,9,11,13]*4)
    live=np.ones(SIZE,bool)
    roots=[]
    for _ in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        if len(own):
            lanes=own//8
            f=obs["features"][own]
            masks,scores=c.policy_scores(model,obs,own,filt)
            a=scores.argmax(1)
            turn=np.rint(20*f[:,0]).astype(int)
            fee=np.rint(10*f[:,11]).astype(int)
            gold=np.rint(10*f[:,7]).astype(int)
            eligible=((turn>=from_turn[lanes]) & (f[:,L.F["pending"][0]]>0) & masks[:,L.A_UPGRADE] &
                      (fee>0) & (a>=L.A_BUY) & (a<L.A_SELL))
            for j in np.flatnonzero(eligible):
                lane=int(lanes[j])
                slot=int(a[j]-L.A_BUY)
                item=f[j,slice(*L.F["shop"])].reshape(-1,L.ITEM_F)[slot]
                cost=round(5*float(item[2]))
                if not (item[1]>0 and 0<cost<=gold[j] and gold[j]-cost<fee[j]<=gold[j]):
                    continue
                seal=c.seal_lane(env,lane,filt,seats)
                r=dict(key=key,lane=lane,native=seal["native"]["game"]["seed"],root=c.lane_hash(seal),
                       earliest=int(from_turn[lane]),turn=int(turn[j]),tier=round(6*float(f[j,10])),
                       gold=int(gold[j]),fee=int(fee[j]),offered_cost=cost,slot=slot,purchase=int(a[j]),
                       card=int(obs["cards"][own[j],L.C["shop"][0]+slot]),
                       observed=[c.array_sha(x) for x in (f[j],obs["cards"][own[j]],masks[j])],
                       prefix_sources=sorted(exposed[lane]))
                roots.append((r,seal))
                live[lane]=False
            active=live[lanes]
            actions[own[active]]=a[active]
            filt.record(own[active],a[active])
        if live.any():
            c.step(env,live,actions,obs)
        if not live.any():
            break
    if live.any():
        raise ValueError("Incomplete natural prefixes")
    return dict(assigned=from_turn.tolist(),key=key,found=sorted(roots,key=lambda x:x[0]["lane"]))


def compare(engine,bank,order,model,roots):
    specs=[(i,k,invest) for i in range(len(roots)) for k in range(FUTURES) for invest in (False,True)]
    n=len(specs)
    env=gate.fnd.env_at(engine,n,START+500_000)
    futures=[gate.fnd.keyed("purchase-v-upgrade",roots[i][0]["key"],roots[i][0]["lane"],k) for i,k,_ in specs]
    seats=c.MappedSeats(env,bank,[roots[i][1]["logical_hall"] for i,_,_ in specs],futures)
    filt=c.action_filter(model,env.n_slots)
    hashes=[]
    for lane,(i,_,_) in enumerate(specs):
        seal=roots[i][1]
        future=futures[lane]
        game={**seal["native"]["game"],"rng":{"s":[gate.fnd.keyed("purchase-v-upgrade-native",future,j) for j in range(4)]}}
        fork={**seal,"native":{**seal["native"],"game":game},"sampler_seed":future}
        hashes.append(gate.fnd.fork.install(env,lane,fork,seats,filt))
    if hashes[::2]!=hashes[1::2] or len(set(hashes))!=n//2:
        raise ValueError("Unmatched or duplicated paired future")
    exposed=study.track(seats,order)
    actions_seen=[[] for _ in specs]
    ranks=np.zeros(n,int)
    live=np.ones(n,bool)
    for _ in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        if len(own):
            masks,scores=c.policy_scores(model,obs,own,filt)
            a=scores.argmax(1)
            for j,lane in enumerate(own//8):
                i,_,invest=specs[lane]
                r=roots[i][0]
                f=obs["features"][own[j]]
                if not actions_seen[lane]:
                    if ([c.array_sha(x) for x in (f,obs["cards"][own[j]],masks[j])]!=r["observed"]
                            or a[j]!=r["purchase"] or not masks[j,L.A_UPGRADE]):
                        raise ValueError("Intervention did not reproduce the exact real purchase opportunity")
                    if invest:
                        a[j]=L.A_UPGRADE
                actions_seen[lane].append([round(20*float(f[0])),int(a[j]),round(10*float(f[7])),round(10*float(f[11]))])
            actions[own]=a
            filt.record(own,a)
        finished,info=c.step(env,live,actions,obs)
        ranks[finished]=info["placement"][finished*8]
        if not live.any():
            break
    if live.any() or np.any(ranks<1) or not all(actions_seen):
        raise ValueError("Incomplete paired purchase suffix")
    return [dict(root=roots[i][0]["root"],future=futures[lane],arm="upgrade" if invest else "purchase",
            restored=hashes[lane],rank=int(ranks[lane]),actions=actions_seen[lane],suffix_sources=sorted(exposed[lane]))
            for lane,(i,_,invest) in enumerate(specs)]


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,_,source=ref.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,_=mix.fields(bank,raw)
        bank,order=pools[0]
        head=mix.read(ref.donor.HEAD)
        ref.train.old.expect_sha(Path(head["path"]),head["sha256"])
        ref.store.freeze(OUT/"protocol.json",dict(head=head,composition=ref.train.sha(ref.donor.ANCHOR),
            native=engine.build_info()["source_hash"],bank=source["replay_banks"]["warmstart"],start=START,
            block_size=SIZE,max_blocks=BLOCKS,max_roots=LIMIT,independent_futures=FUTURES,
            previous_diagnostic=ref.train.sha(study.OUT/"results.json"),
            reason="No explicit voluntary end-turn with an affordable paid upgrade was observed among the 192 halls assigned to that stratum in the previous diagnostic. Spending the remaining cash on a minion is a distinct prospective alternative.",
            entry="For each independent hall, preassign earliest turn among 3,5,7,9,11,13. Keep its first ordinary decision with a legal positive-price upgrade and a naturally selected visible minion purchase whose listed gold price would leave less than the upgrade fee. Freeze all roots before comparing suffixes. Retain gold exceptions in output.",
            contrast="Autonomous purchase versus immediate paid upgrade only on that decision. Every later choice in both arms is unrestricted donor, including later opportunities in that same turn. This comparison estimates spending now versus investing now, distinct from the previous whole-turn withholding intervention.",
            analysis="Primary root-equal alternative upgrade rank minus chosen purchase rank, mean over four paired futures at each root. 95% fixed training-bank root interval, all enrolled roots. Report actual next decision cash and later same-turn paid upgrades. Development diagnosis only, no labels or promotion.",
            code=ref.train.sha(Path(__file__)),helpers=ref.train.sha(Path(study.__file__))))
        if register:
            return
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.2)
        prior=ref.donor.war.Composition(catalog,raw)
        model=ref.Composed(c.load_policy(head["path"],"cuda"),prior,mix.read(ref.donor.ANCHOR)["weights"]).eval()
        kept,attempts=[],[]
        for b in range(BLOCKS):
            if (mix.research.RUN/"pause.requested").exists():
                return
            p=RUN/f"capture-{b:02d}.json.gz"
            if not p.exists():
                v=capture(engine,bank,order,model,START+b*10000)
                payload=gzip.compress(json.dumps(v,separators=(",",":")).encode(),compresslevel=3,mtime=0)
                ref.store.durable(p,lambda f:f.write(payload))
            v=json.loads(gzip.decompress(p.read_bytes()))
            attempts.append(dict(key=v["key"],assigned=v["assigned"],eligible=[r["lane"] for r,_ in v["found"]],
                                 archive_sha=ref.train.sha(p)))
            kept.extend(v["found"][:LIMIT-len(kept)])
            if len(kept)==LIMIT:
                break
        if len({r["native"] for r,_ in kept})!=len(kept):
            raise ValueError("Repeated native hall")
        ref.store.freeze(OUT/"roots.json",dict(attempts=attempts,roots=[r for r,_ in kept]))
        rows=[]
        for start in range(0,len(kept),8):
            if (mix.research.RUN/"pause.requested").exists():
                return
            p=OUT/f"suffix-{start:03d}.json.gz"
            if not p.exists():
                c.gzip_write(p,compare(engine,bank,order,model,kept[start:start+8]))
            rows.extend(c.read_gz(p))
        table={(v["root"],v["future"],v["arm"]):v for v in rows}
        if len(table)!=len(rows) or len(rows)!=len(kept)*2*FUTURES:
            raise ValueError("Missing or duplicated intervention")
        differences=[]
        same_turn_up=lost_affordability=observed_next=0
        for r,_ in kept:
            deltas=[]
            for k in range(FUTURES):
                future=gate.fnd.keyed("purchase-v-upgrade",r["key"],r["lane"],k)
                a=table[r["root"],future,"purchase"]
                b=table[r["root"],future,"upgrade"]
                deltas.append(b["rank"]-a["rank"])
                later=a["actions"][1:]
                same_turn_up+=any(t==r["turn"] and act==L.A_UPGRADE and fee>0 for t,act,gold,fee in later)
                if later and later[0][0]==r["turn"]:
                    observed_next+=1
                    lost_affordability+=later[0][2]<r["fee"]
            differences.append(float(np.mean(deltas)))
        ref.store.freeze(OUT/"results.json",dict(candidates=len(attempts)*SIZE,roots=len(kept),terminals=len(rows),
            chosen_purchase_gain=study.interval(differences),root_differences=differences,
            next_same_turn_observed=observed_next,next_cash_below_initial_fee=lost_affordability,
            purchase_branches_later_paid_same_turn=same_turn_up))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register",action="store_true")
    main(p.parse_args().register)
