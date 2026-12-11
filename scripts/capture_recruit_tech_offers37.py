"""Recover naturally affordable anti-large-minion offers from training-only native action tapes."""
from collections import Counter
from pathlib import Path

import train_economic_stages37 as study

mix, donor, c, np = study.mix, study.donor, study.c, study.np
L = study.stage.L
OUT = mix.research.OUT/"native-tech-trades-v1"
TECH = ("BGS_131", "BG23_318", "BG22_402")


def extract(engine, field, catalog, block, seed):
    cases = block["cases"]
    n, key = len(cases),block["key"]
    env = mix.dev.exam.fnd.env_at(engine,n,key)
    seats = mix.games.SourceSeats(env,field[0],key,field[1])
    arm = np.random.default_rng(np.random.SeedSequence([seed,key,113])).integers(0,4,n)
    tapes = [r["games"][a] for r,a in zip(cases,arm,strict=True)]
    tech_ids = {catalog.by_id[k]["cid"]+1 for k in TECH}
    live=np.ones(n,bool); cursor=np.zeros(n,int);paid=np.zeros(n,int)
    roots={};exposure=[set() for _ in range(n)]
    for _ in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        for slot in own:
            lane=int(slot)//8
            f,ids=obs["features"][slot],obs["cards"][slot]
            t=round(float(f[0])*20); idx=int(cursor[lane]);cursor[lane]+=1
            a=tapes[lane]["actions"][idx]
            if not obs["action_mask"][slot,a]:
                raise ValueError("Original action is no longer legal")
            actions[slot]=a
            items=ids[slice(*L.C["shop"])]
            offers=[j for j,cid in enumerate(items) if cid in tech_ids and obs["action_mask"][slot,L.A_BUY+j]]
            if t>=7 and f[L.F["pending"][0]] and offers:
                exposure[lane].update(catalog.cards[items[j]]["id"] for j in offers)
                if lane not in roots:
                    player=c.orjson.loads(env.save(lane))["game"]["players"][0]
                    board=player["board"]
                    if len(board)<L.N_BOARD or obs["action_mask"][slot,L.A_SELL:L.A_ACTIVATE].any():
                        selected=[]
                        for j in offers:
                            m=player["shop"][j]["item"]["Minion"]
                            if m["card"]+1!=items[j]:
                                raise ValueError("Native tech does not match public shop slot")
                            selected.append(dict(slot=j,id=catalog.cards[items[j]]["id"],minion=m))
                        visible=f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
                        if [v["card"]+1 for v in board]!=ids[slice(*L.C["board"])][visible[:,0]>0].tolist():
                            raise ValueError("Native and visible own board differ")
                        roots[lane]=dict(native=tapes[lane]["native_seed"],lane=lane,arm=int(arm[lane]),turn=t,
                            decision=idx,paid_earlier=int(paid[lane]),tier=player["tier"],gold=player["gold"],
                            board=board,offers=selected,original_action=a,
                            sell_legal=obs["action_mask"][slot,L.A_SELL:L.A_ACTIVATE].tolist(),
                            visible_hash=c.array_sha(f),cards_hash=c.array_sha(ids),raw_mask_hash=c.array_sha(obs["action_mask"][slot]))
            paid[lane]+=int(a==L.A_UPGRADE and f[11]>0)
        done,info=c.step(env,live,actions,obs)
        for lane in done:
            r=tapes[lane]
            if (len(r["actions"])!=cursor[lane] or r["sources"]!=seats.exposures[lane]
                    or r["placement"]!=int(info["placement"][8*lane])):
                raise ValueError("Full action tape, sources, or rank mismatch")
        if not live.any():
            return dict(key=key,scheduled=n,arms=arm.tolist(),native=[r["native_seed"] for r in tapes],
                        encountered=[sorted(cards) for cards in exposure],roots=list(roots.values()))
    raise ValueError("Incomplete reconstruction")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,_,ref=study.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,_=mix.fields(bank,raw)
        inputs={(s,i):study.OUT/str(s)/f"block-{i:03d}.json.gz" for s in study.KEYS for i in range(1,5)}
        if not all(catalog.by_id[k]["in_pool"] and catalog.by_id[k]["implemented"] for k in TECH):
            raise ValueError("Expected normal in-pool tech cards")
        study.store.freeze(OUT/"capture-protocol.json",dict(code=study.train.sha(Path(__file__)),
            bank=ref["replay_banks"]["warmstart"],native=engine.build_info()["source_hash"],
            card_names={k:catalog.by_id[k]["name"] for k in TECH},inputs={f"{s}/{i}":study.train.sha(f) for (s,i),f in inputs.items()},
            scope="8 completed stage fitting blocks only, before any learned stage selector. One prespecified arm per lane independently of outcomes; 256 native openings. Never read held stage blocks, development tapes or sealed sources. Deterministic reconstruction of existing games only.",
            hypothesis="When normal later opponents greatly exceed the learner's raw stats, real affordable Venomous minions or Leeroy might permit an effective trade without matching the opponent's stats. Count first ordinary affordable offer with space or a legal sale at turn >=7; record own board and true offered instance only.",
            next="Require at least 20 independent natural opportunities before training any tactical trade model. Availability alone is not a benefit. Local combat gain and normal raw rank must be checked separately."))
        counts=Counter();ids=set()
        for (s,i),f in inputs.items():
            if (mix.research.RUN/"pause.requested").exists():
                return
            dest=OUT/f"natural-{s}-{i:03d}.json.gz"
            if not dest.exists():
                b=c.read_gz(f)
                if b["partition"]!="fit":
                    raise ValueError("No held observations are allowed")
                c.gzip_write(dest,extract(engine,fields[b["field"]],catalog,b,s))
            data=c.read_gz(dest)
            if ids.intersection(data["native"]):
                raise ValueError("Duplicate original lobby")
            ids.update(data["native"])
            counts["scheduled"]+=data["scheduled"]; counts["first_eligible"]+=len(data["roots"])
            for r in data["roots"]:
                counts["eligible_after_paid"]+=int(r["paid_earlier"]>0)
                counts["full_board"]+=len(r["board"])==L.N_BOARD
                counts["chosen_buy_on_first_opportunity"]+=int(any(r["original_action"]==L.A_BUY+o["slot"] for o in r["offers"]))
            for cards in data["encountered"]:
                counts.update(cards)
        study.store.freeze(OUT/"capture-results.json",dict(counts=dict(counts),independent_native_lobbies=len(ids),
            qualified_for_local_learning=counts["first_eligible"]>=20,new_performance_games=0,new_combat_trials=0))
        print(dict(counts),flush=True)


if __name__=="__main__":
    main()
