"""Measure remaining economic opportunities and scaling on archived native training games."""
from collections import defaultdict
from pathlib import Path

import capture_recruit_tech_offers37 as capture

study, mix, c, np, L = capture.study, capture.mix, capture.c, capture.np, capture.L
OUT = mix.research.OUT / "recruit-growth-v1"


def recover(engine, field, block, seed):
    cases, key = block["cases"], block["key"]
    n = len(cases)
    arms = np.random.default_rng(np.random.SeedSequence([seed,key,113])).integers(0,4,n)
    tapes = [r["games"][a] for r,a in zip(cases,arms,strict=True)]
    env = mix.dev.exam.fnd.env_at(engine,n,key)
    seats = mix.games.SourceSeats(env,field[0],key,field[1])
    cursor, paid, turn, count = [np.zeros(n,int) for _ in range(4)]
    live = np.ones(n,bool)
    starts = [{} for _ in range(n)]
    ends = [[] for _ in range(n)]
    for _ in range(4000):
        obs, own, assignments = c.observation(env,seats,live)
        for slot in own:
            lane = int(slot)//8
            f, ids = obs["features"][slot],obs["cards"][slot]
            t = round(20*float(f[0]))
            j = int(cursor[lane])
            a = tapes[lane]["actions"][j]
            mask = obs["action_mask"][slot]
            if not mask[a]:
                raise ValueError("Illegal original native action")
            b = f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
            if t!=turn[lane] or j==0:
                turn[lane],count[lane]=t,0
                starts[lane][t]=dict(power=round(10*float(b[:,1:3].sum())),units=int(b[:,0].sum()))
            count[lane]+=1
            cursor[lane]+=1
            if a==L.A_END:
                shop = f[slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
                hand = f[slice(*L.F["hand"])].reshape(L.N_HAND,L.ITEM_F)
                buy = mask[L.A_BUY:L.A_SELL]
                playable = mask[L.A_PLAY:L.A_MAGNETIZE].reshape(L.N_HAND,L.N_POS).any(1)
                ends[lane].append(dict(turn=t,decision=j,actions_this_turn=int(count[lane]),
                    paid_before=int(paid[lane]),ordinary=bool(f[L.F["pending"][0]]),
                    tier=round(6*float(f[10])),gold=round(10*float(f[7])),
                    power=round(10*float(b[:,1:3].sum())),units=int(b[:,0].sum()),
                    hand_count=int(hand[:,0].sum()),legal_native_count=int(mask.sum()),refresh=bool(mask[L.A_REFRESH]),
                    affordable_minions=int((buy & (shop[:,1]>0)).sum()),affordable_spells=int((buy & (shop[:,1]==0)).sum()),
                    legal_hand=int(playable.sum()),playable_minions=int((playable & (hand[:,1]>0)).sum()),
                    playable_spells=int((playable & (hand[:,1]==0)).sum()),board=ids[slice(*L.C["board"])].tolist(),
                    shop=ids[slice(*L.C["shop"])].tolist(),hand=ids[slice(*L.C["hand"])].tolist()))
            if a==L.A_UPGRADE and f[11]>0:
                paid[lane]+=1
            assignments[slot]=a
        done, info = c.step(env,live,assignments,obs)
        for lane in done:
            tape=tapes[lane]
            if (len(tape["actions"])!=cursor[lane] or tape["sources"]!=seats.exposures[lane]
                    or tape["placement"]!=int(info["placement"][lane*8])):
                raise ValueError("Original rank, source draw or action count mismatch")
            if [(r["turn"],r["power"],r["units"]) for r in ends[lane]]!=[
                    (r["turn"],r["total_atk_hp"],r["size"]) for r in tape["end_turn"]]:
                raise ValueError("End-of-recruit visible values do not match stored tape")
        if not live.any():
            return [dict(native=t["native_seed"],arm=int(a),rank=t["placement"],starts=start,ends=end)
                    for a,t,start,end in zip(arms,tapes,starts,ends,strict=True)]
    raise ValueError("Incomplete native reconstruction")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        if (OUT/"results.json").exists():
            return
        engine, bank, _, _, ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        pools,_=mix.fields(bank,raw)
        inputs={(s,i):study.OUT/str(s)/f"block-{i:03d}.json.gz" for s in study.KEYS for i in range(1,5)}
        study.store.freeze(OUT/"protocol.json",dict(code=study.train.sha(Path(__file__)),bank=ref["replay_banks"]["warmstart"],
            native=engine.build_info()["source_hash"],tapes={f"{s}/{i}":study.train.sha(p) for (s,i),p in inputs.items()},
            population="256 separate native training halls; one preassigned path from each randomized four-arm fitting root, selected before outcomes. Check all actions/source draws/final ranks. Never use other human sources or held stage blocks.",
            question="Do policies quit recruiting after paying with >=3 real gold and at least one legally affordable normal card? Or is there principally a gap in late scaling despite spending the gold? Report all naturally reached turns; define a late closing opportunity at T7..13, after a previous positive cost upgrade, gold >=3 and a legal shop purchase at END. Require >=40 independent halls and >=10% of reached postpaid endings to prioritize training a late-closing policy. Other fields descriptive only.",
            scope="Learner power is pre-END attack plus HP, before native end-of-turn effects. Next-turn first-owned-action permanent stats include intervening combat/round effects and require survival. Opponent snapshot is a recorded start-of-combat public board, not the same player's longitudinal run; sampled population changes by turn. No projected or realized combat odds and no causal label." ))
        rows=[]
        for (s,i),p in inputs.items():
            if (mix.research.RUN/"pause.requested").exists():
                return
            v=c.read_gz(p)
            if v["partition"]!="fit":
                raise ValueError("Only training-fit tapes allowed")
            path=OUT/f"native-{s}-{i}.json.gz"
            if not path.exists():
                c.gzip_write(path,recover(engine,pools[v["field"]],v,s))
            rows.extend(c.read_gz(path))
        if len(set(r["native"] for r in rows))!=256:
            raise ValueError("Expected 256 independent native openings")
        other=defaultdict(list)
        for row in raw["rows"]:
            other[row["turn"]].append(sum(m["atk"]+m["hp"] for m in row["minions"]))
        by_turn={}
        qualified=set()
        ends=opp_count=0
        for t in range(5,15):
            rr=[(r,e) for r in rows for e in r["ends"] if e["turn"]==t]
            after=[(r,e) for r,e in rr if e["paid_before"]>0]
            can=[(r,e) for r,e in after if e["ordinary"] and e["gold"]>=3 and e["affordable_minions"]+e["affordable_spells"]>0]
            if 7<=t<=13:
                ends+=len(after)
                opp_count+=len(can)
                qualified.update(r["native"] for r,_ in can)
            next_power=[r["starts"][str(t+1)]["power"] for r,e in rr if str(t+1) in r["starts"]]
            def median(v):
                return float(np.median(v)) if len(v) else None
            by_turn[t]=dict(ends=len(rr),postpaid_ends=len(after),qualifying=len(can),gold_median=median([e["gold"] for r,e in after]),
                legal_hand_left=sum(e["legal_hand"]>0 for r,e in after),only_end_native=sum(e["legal_native_count"]==1 for r,e in after),
                median_power_before_end=median([e["power"] for r,e in rr]),next_recruit_survivors=len(next_power),
                median_power_at_next_recruit=median(next_power),human_opponent_rows=len(other[t]),median_recorded_opponent=median(other[t]))
        study.store.freeze(OUT/"results.json",dict(native_openings=len(rows),postpaid_T7_13_ends=ends,qualifying_ends=opp_count,
            distinct_qualifying_lobbies=len(qualified),qualifying_fraction=opp_count/max(1,ends),
            prioritize_closing=(len(qualified)>=40 and opp_count>=.1*ends),by_turn=by_turn))


if __name__=="__main__":
    main()
