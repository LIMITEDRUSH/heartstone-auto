"""Defer the closed actor's first natural payment, or suppress voluntary payments for the game."""
from pathlib import Path
import argparse

import trace_compact_endpoint37 as endpoint


base, c, r, mix, store = endpoint.base, endpoint.c, endpoint.r, endpoint.mix, endpoint.store
np, L = base.np, base.L
probe = endpoint.prior.probe
OUT = base.OUT.parent / "endpoint-payment-value-v1"
ROLES = ("natural","defer_one_turn","no_cash")


def protocol():
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),endpoint=r.train.sha(base.OUT/"online/closed.json"),
        actual_actions=r.train.sha(endpoint.OUT/"protocol.json"),payments=r.train.sha(endpoint.OUT/"results.json"),
        older_scope=r.train.sha(probe.OUT/"protocol.json"),keys=mix.DEV_BLOCKS,roles=ROLES,
        question="How much placement does the trained policy obtain from making its naturally chosen first payment "
        "at its chosen turn, and from retaining voluntary positive-price upgrades at all? The earlier compact-64 "
        "purchase-only T4..8 sample contained just 29/7 natural payment roots. The separate closed compact-384 "
        "endpoints now have 124/187 naturally paying trajectories among all 192 previously inspected openings "
        "each. Enroll all of them and retain every never-paying origin in the normal-opening denominator.",
        interventions="Reuse the entire archived, accepted prefix up to the first positive-price upgrade. Verify "
        "its actual state, source stream and alternative against the existing entity replay. Natural selects the "
        "original payment, defer_one_turn uses the highest originally legal alternative and declines additional "
        "cash upgrades through that recruit only, no_cash declines voluntary cash upgrades throughout. Rank every "
        "alternative with the original complete mask. Sole compulsory actions are legal and counted. Free and "
        "passive tier changes allowed. All suffixes use the same weights, full native rules and fixed-width "
        "32-row greedy inference to remove differential batch-size tie breaking. Never-paying games replay their "
        "full identical archived actions and outcomes in every arm. Verify and report any numerical divergence "
        "between the standardized natural suffix and the archived natural control.",
        inference="Paired delay minus natural rank and no_cash minus natural rank, positive favoring the paying "
        "policy. Report all 192 origins, naturally paying subset and both seeds separately, and each arm's raw first, "
        "top4, eighth, paid, operations and tier. Resample independent native origins within the shared train library; "
        "seed-equal interval uses the same resampled openings across seeds. Descriptive attribution on previously "
        "exposed development openings; no new human sources, selection, reward, upgrade label or promotion. "
        "A benefit of continued access to payment does not establish correct timing at each opportunity."))


def rollout(engine,field,model,key,role,archived,entities):
    n=len(archived)
    if n!=32 or [g["native_seed"] for g in archived]!=[g["native_seed"] for g in entities]:
        raise ValueError("Incorrect original openings")
    env=engine.BatchEnv(n,seed=key,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=2)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    filt=c.action_filter(base.p.filter_spec(),env.n_slots)
    live=np.ones(n,bool)
    first=[g["payments"][0] if g["payments"] else None for g in entities]
    rows=[dict(native_seed=g["native_seed"],actions=[],upgrades=[],end_turn=[],paid_legal=0,paid_declined=0,
               root=p,overrides=0,compulsory_payments=0) for g,p in zip(archived,first,strict=True)]
    for j,g in enumerate(archived):
        if c.orjson.loads(env.save(j))["game"]["seed"]!=g["native_seed"]:
            raise ValueError("Different native seed")
    physical=0
    for batch in range(1,4001):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            f,ids=obs["features"][own],obs["cards"][own]
            masks=filt.apply(f,obs["action_mask"][own],own)
            lanes=own//8
            index=[len(rows[h]["actions"]) for h in lanes]
            suffix=[j for j,h in enumerate(lanes) if first[h] and index[j]>=first[h]["index"]]
            logits={}
            if suffix:
                pad=np.asarray((suffix+[suffix[-1]]*32)[:32])
                scores=probe.scores(model,f[pad],ids[pad],masks[pad])
                logits=dict(zip(suffix,scores[:len(suffix)],strict=True))
            accepted=[]
            for j,h in enumerate(lanes):
                ref=archived[h]; row=rows[h]; k=index[j]; root=first[h]; mask=masks[j]; x=f[j]
                turn,tier,gold,fee=[round(float(x[i])*scale) for i,scale in ((0,20),(10,6),(7,10),(11,10))]
                if j not in logits:
                    a=ref["actions"][k]
                else:
                    score=logits[j]; a=int(score.argmax())
                    at_root=k==root["index"]
                    if at_root:
                        sources=seats.exposures[h]
                        if ((turn,tier,gold,fee)!=(root["turn"],root["tier"],root["gold"],root["price"])
                            or a!=L.A_UPGRADE or ref["actions"][k]!=a or sources!=ref["sources"][:len(sources)]):
                            raise ValueError("First natural payment or verified prefix changed")
                    restricted=role=="no_cash" or (role=="defer_one_turn" and turn==root["turn"])
                    if a==L.A_UPGRADE and fee>0 and (restricted or at_root):
                        alts=np.flatnonzero(mask & (np.arange(len(mask))!=L.A_UPGRADE))
                        if len(alts):
                            alt=int(alts[score[alts].argmax()])
                            if at_root and alt!=root["alternative"]:
                                raise ValueError("Different highest legal nonpayment at first payment")
                            if restricted:
                                a=alt
                                row["overrides"]+=1
                        elif restricted:
                            row["compulsory_payments"]+=1
                if not mask[a]:
                    raise ValueError("Illegal action at replay or intervention")
                if mask[L.A_UPGRADE] and fee>0:
                    row["paid_legal"]+=1; row["paid_declined"]+=int(a!=L.A_UPGRADE)
                if a==L.A_UPGRADE:
                    row["upgrades"].append(dict(turn=turn,from_tier=tier,price=fee,decision=k))
                if a==L.A_END:
                    board=x[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
                    row["end_turn"].append(dict(turn=turn,tier=tier,size=int(board[:,0].sum()),
                                               total_atk_hp=int(round(10*board[:,1:3].sum()))))
                row["actions"].append(a);accepted.append(a)
            moves[own]=accepted;filt.record(own,np.asarray(accepted))
        physical+=int(live.sum())
        stopped,info=c.step(env,live,moves,obs)
        for h in stopped:
            row=rows[h];row.update(placement=int(info["placement"][h*8]),sources=seats.exposures[h])
            ref=archived[h]
            if not first[h] and any(row[k]!=ref[k] for k in ("actions","placement","sources","upgrades")):
                raise ValueError("Unexposed game changed")
            if first[h] and (len(row["actions"])<=first[h]["index"] or row["actions"][:first[h]["index"]]!=ref["actions"][:first[h]["index"]]):
                raise ValueError("Missing shared prefix")
        if not live.any():
            return dict(rows=rows,physical_steps=physical,batches=batch)
    raise ValueError("Unfinished native suffix")


def summarize(runs):
    base.source_parity(runs)
    absolute={};paired={};equal={role:[] for role in ROLES[1:]};fidelity={}
    for s in base.KEYS:
        natural=runs[f"{s}-natural"]
        seen=sum(natural,[])
        if len(seen)!=192 or len({x["native_seed"] for x in seen})!=192:
            raise ValueError("Incomplete normal cohort")
        mask=np.asarray([g["root"] is not None for g in seen])
        originals=sum(runs[f"{s}-archived"],[])
        fidelity[s]=dict(same_actions=sum(a["actions"]==b["actions"] for a,b in zip(seen,originals,strict=True)),
                         same_rank=sum(a["placement"]==b["placement"] for a,b in zip(seen,originals,strict=True)))
        for role in ROLES:
            label=f"{s}-{role}";blocks=runs[label];rows=sum(blocks,[])
            if any(a["root"]!=b["root"] for a,b in zip(rows,seen,strict=True)):
                raise ValueError("Comparison roots differ")
            absolute[label]=dict(all=mix.dev.score(rows),paying_cohort=mix.dev.score([g for g in rows if g["root"]]),
                                 overrides=sum(g["overrides"] for g in rows),compulsory=sum(g["compulsory_payments"] for g in rows))
            if role!="natural":
                diff=r.compare.compare(natural,blocks,False)
                paired[label]=dict(all=r.compare.interval(diff),paying_cohort=r.compare.interval(diff[mask]))
                equal[role].append(diff)
    return dict(absolute=absolute,paired=paired,equal_normal={k:r.compare.interval(np.mean(v,axis=0)) for k,v in equal.items()},
                natural_vs_archived=fidelity)


def main(mode):
    protocol()
    if mode=="register":
        return
    base.torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover():
        eng,bank,cat,_,ref=r.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        store.freeze(OUT/"inputs.json",dict(native=eng.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],
                     checkpoints=mix.read(base.OUT/"online/closed.json")["endpoints"],filter=base.p.FILTER))
        runs={}
        for s in base.KEYS:
            model,_=base.restore(cat,s,384)
            for key in mix.DEV_BLOCKS:
                archive=c.read_gz(base.OUT/"dev-384"/str(s)/f"{key}.json.gz")
                entities=c.read_gz(endpoint.OUT/str(s)/"payments"/f"{key}.json.gz")["rows"]
                runs.setdefault(f"{s}-archived",[]).append(archive)
                for role in ROLES:
                    if base.paused():
                        return
                    dest=OUT/str(s)/role/f"{key}.json.gz"
                    if not dest.exists():
                        c.gzip_write(dest,rollout(eng,field,model,key,role,archive,entities))
                    runs.setdefault(f"{s}-{role}",[]).append(c.read_gz(dest)["rows"])
        store.freeze(OUT/"results.json",summarize(runs))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    main(cli.parse_args().mode)
