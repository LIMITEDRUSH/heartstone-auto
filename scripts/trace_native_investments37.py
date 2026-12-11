"""Recover exact owned-entity investment traces from existing normal development action tapes."""
from collections import Counter
from pathlib import Path

import train_full_board37 as donor

np,c,L,mix,store=donor.np,donor.c,donor.war.L,donor.mix,donor.store
OUT=mix.research.OUT/"investment-entity-traces-v1"


def play(engine,bank,catalog,source,key):
    records=c.read_gz(source)
    n=len(records)
    env=mix.dev.exam.fnd.env_at(engine,n,key)
    seats=mix.games.SourceSeats(env,bank,key,None)
    live=np.ones(n,bool);cursor=np.zeros(n,int)
    tracks=[dict(native=r["native_seed"],rank=None,upgrades=[],purchases=[],spells_bought=0,
                 played_spell_intents=0,magnetic_intents=0) for r in records]
    seen=[{} for _ in records]
    for j,r in enumerate(records):
        if c.orjson.loads(env.save(j))["game"]["seed"]!=r["native_seed"]:
            raise ValueError("Not the original native opening")
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        for slot in own:
            lane=int(slot)//8
            t=tracks[lane];idx=int(cursor[lane]);cursor[lane]+=1
            action=int(records[lane]["actions"][idx])
            if not obs["action_mask"][slot,action]:
                raise ValueError("A previous action tape is outside native legal support")
            acts[slot]=action
            f=obs["features"][slot];ids=obs["cards"][slot]
            turn=round(20*f[0]);tier=round(6*f[10]);fee=round(10*f[11])
            if action==L.A_UPGRADE:
                t["upgrades"].append(dict(decision=idx,turn=turn,from_tier=tier,price=fee))
            paid=[u for u in t["upgrades"] if u["price"]>0 and u["decision"]<idx]
            if not paid:
                continue
            # Inspect only the acting seat. The tape fixes every action before
            # the state is read; these private archives never reach a policy.
            p=c.orjson.loads(env.save(lane))["game"]["players"][0]
            board={m["eid"]:m["card"] for m in p["board"]}
            hand={h["item"]["Minion"]["eid"]:h["item"]["Minion"]["card"]
                  for h in p["hand"] if "Minion" in h["item"]}
            for eid,item in list(seen[lane].items()):
                if hand.get(eid)==item["card_index"] and item["first_hand_before"] is None:
                    item["first_hand_before"]=idx
                if board.get(eid)==item["card_index"] and item["first_board_before"] is None:
                    item["first_board_before"]=idx;item["first_board_turn"]=turn
            if L.A_BUY<=action<L.A_SELL:
                j=action-L.A_BUY
                purchased=p["shop"][j]["item"]
                kind,body=next(iter(purchased.items()))
                cid=body["card"]
                if ids[slice(*L.C["shop"])][j]!=cid+1:
                    raise ValueError("Visible shop slot and native entity differ")
                if kind!="Minion":
                    t["spells_bought"]+=int(kind=="Spell")
                    continue
                eid=body["eid"]
                if eid in seen[lane]:
                    raise ValueError("Repeated purchased minion instance")
                info=catalog.cards[cid+1]
                item=dict(decision=idx,turn=turn,card_index=cid,card=info["id"],eid=eid,
                          printed_tier=info["tier"],from_paid_decision=paid[-1]["decision"],
                          first_hand_before=None,first_board_before=None,first_board_turn=None,
                          play_intents=[],magnetic_intents=[])
                seen[lane][eid]=item;t["purchases"].append(item)
            if L.A_PLAY<=action<L.A_MOVE:
                magnetic=action>=L.A_MAGNETIZE
                j=(action-L.A_MAGNETIZE)//L.N_BOARD if magnetic else (action-L.A_PLAY)//L.N_POS
                h=p["hand"][p.get("hand_page",0)*L.N_HAND+j]["item"]
                kind,body=next(iter(h.items()))
                if ids[slice(*L.C["hand"])][j]!=body["card"]+1:
                    raise ValueError("Visible hand action does not reference the native item")
                t["played_spell_intents"]+=int(kind=="Spell")
                t["magnetic_intents"]+=int(magnetic)
                item=seen[lane].get(body.get("eid"))
                if kind=="Minion" and item is not None and item["card_index"]==body["card"]:
                    item["magnetic_intents" if magnetic else "play_intents"].append(idx)
        ended,info=c.step(env,live,acts,obs)
        for lane in ended:
            t=tracks[lane];r=records[lane]
            t["rank"]=int(info["placement"][int(lane)*8])
            if (cursor[lane]!=len(r["actions"]) or t["rank"]!=r["placement"] or
                    t["upgrades"]!=r["upgrades"]):
                raise ValueError("Native action tape, investment, or final rank did not match exactly")
        if not live.any():
            return tracks
    raise ValueError("Incomplete tape reconstruction")


def summary(rows):
    counts=Counter(games=len(rows))
    for row in rows:
        paid={u["decision"]:u for u in row["upgrades"] if u["price"]>0}
        counts["paid_games"]+=bool(paid)
        confirmed=[];higher=[]
        for item in row["purchases"]:
            present=item["first_board_before"]
            if present is None or not any(i<present for i in item["play_intents"]):
                continue
            confirmed.append(item)
            u=paid[item["from_paid_decision"]]
            if item["printed_tier"]>u["from_tier"] and item["first_board_turn"]<=u["turn"]+1:
                higher.append(item)
        counts.update(exact_purchased_played_seen=len(confirmed),games_with_exact_deployment=bool(confirmed),
                      higher_tier_by_next_recruit=len(higher),games_with_higher_tier_by_next_recruit=bool(higher),
                      spells_bought=row["spells_bought"],played_spell_intents=row["played_spell_intents"],
                      magnetic_intents=row["magnetic_intents"])
    return dict(counts)


def main():
    engine,bank,catalog,_,ref=donor.train.field.inputs()
    key=mix.DEV_BLOCKS[0]
    base=mix.research.OUT
    groups={"donor":donor.INITIAL,"economic-initial":base/"opening-economy-v1/dev/initial"}
    for s in (19001,29003):
        groups[f"peer-{s}"]=base/f"peer-recruit-v1/dev/400000-{s}"
        groups[f"economic-{s}"]=base/f"opening-economy-v1/dev/8-{s}"
    tapes={k:folder/f"{key}.json.gz" for k,folder in groups.items()}
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        store.freeze(OUT/"protocol.json",dict(training_bank=ref["replay_banks"]["warmstart"],key=key,
            roles={k:donor.train.sha(v) for k,v in tapes.items()},native=engine.build_info()["source_hash"],
            code=donor.train.sha(Path(__file__)),first_block_only=True,
            aim="Deterministically reconstruct already scored actions; no new random future or new performance evidence. One common block of 32 normal training-bank starts per published candidate. Identify paid upgrades, then minions purchased, submitted for play and later observed on board with same native eid and card. Track spells/magnetic intents separately. Transform, merge or final unobserved placement is unconfirmed.",
            utilization="Above immediately preceding paid tier, ordinary shop minion played and observed on board by the end of the following recruit. This is a documented use proxy; it cannot establish the optimality or causal benefit of the investment."))
        stats={}
        for tag,path in tapes.items():
            if (mix.research.RUN/"pause.requested").exists():
                return
            f=OUT/f"{tag}.json.gz"
            if not f.exists():
                c.gzip_write(f,play(engine,bank,catalog,path,key))
            stats[tag]=summary(c.read_gz(f))
            print(tag,stats[tag],flush=True)
        store.freeze(OUT/"results.json",stats)


if __name__=="__main__":
    main()
