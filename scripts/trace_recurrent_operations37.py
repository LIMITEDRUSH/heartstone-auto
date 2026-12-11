"""Account for ordinary higher-tier offers, exact deployments and replacements on fixed PPO tapes."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import argparse

import trace_native_investments37 as trace

np,c,L,mix,store=trace.np,trace.c,trace.L,trace.mix,trace.store
OUT=mix.research.OUT/"recurrent-payment-utilization-v1"


def replay(engine,field,cat,path,key):
    records=c.read_gz(path)
    n=len(records)
    steps=[0]*n
    windows=[{} for _ in records]
    payments=[None]*n
    reached=[{} for _ in records]
    sales=[[] for _ in records]
    source_logs=[]
    plain=c.observation
    normal_seats=mix.games.SourceSeats

    def tagged(env,bank,start,unused):
        seating=normal_seats(env,bank,start,field[1])
        source_logs.append(seating.exposures)
        return seating

    def observe(env,seats,live):
        obs,own,actions=plain(env,seats,live)
        for j in own:
            i=int(j)//8;k=steps[i];steps[i]+=1
            a=records[i]["actions"][k];f=obs["features"][j]
            t=int(round(20*f[0]));tier=int(round(6*f[10]))
            last=payments[i]
            if last is not None:
                if t<=last["turn"]+1 and f[L.F["pending"][0]]>0:
                    h=f[slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
                    ids=obs["cards"][j,slice(*L.C["shop"])]
                    buy=obs["action_mask"][j,L.A_BUY:L.A_SELL]
                    slots=[idx for idx in np.flatnonzero((h[:,1]>0)&buy) if cat.cards[ids[idx]]["tier"]>last["tier"]]
                    if slots and last["offer"] is None:last["offer"]=dict(step=k,turn=t)
                    if a-L.A_BUY in slots:last["high_buys"].append(k)
                if a==L.A_END or L.A_SELL<=a<L.A_SELL+L.N_BOARD:
                    p=c.orjson.loads(env.save(i))["game"]["players"][0]
                    if a==L.A_END:
                        reached[i][k]=dict(turn=t,board={b["eid"]:b["card"] for b in p["board"]})
                    elif len(p["board"])==L.N_BOARD:
                        old=p["board"][a-L.A_SELL]
                        sales[i].append(dict(step=k,turn=t,eid=old["eid"]))
            if a==L.A_UPGRADE and f[11]>0:
                last=dict(decision=k,turn=t,tier=tier,price=int(round(10*f[11])),offer=None,high_buys=[])
                payments[i]=last;windows[i][k]=last
        return obs,own,actions

    with patch.object(c,"observation",observe),patch.object(mix.games,"SourceSeats",tagged):
        tracks=trace.play(engine,field[0],cat,path,key)
    packed=[]
    for i,(game,record) in enumerate(zip(tracks,records,strict=True)):
        actual=source_logs[0][i]
        if not actual or (record["sources"] and record["sources"]!=actual) or steps[i]!=len(record["actions"]):
            raise ValueError("Native decision or recorded source streams disagree")
        watch=windows[i]
        if set(watch)!={u["decision"] for u in game["upgrades"] if u["price"]>0}:
            raise ValueError("Payment ledgers disagree")
        proofs=[]
        for item in game["purchases"]:
            play=item["play_intents"];board=item["first_board_before"]
            if board is None or not any(a<board for a in play):continue
            arrival=item["decision"]
            ends=[v["turn"] for k,v in reached[i].items() if k>=board and v["board"].get(item["eid"])==item["card_index"]]
            w=watch[item["from_paid_decision"]]
            quick=arrival in w["high_buys"] and item["first_board_turn"]<=w["turn"]+1
            replacements=[v["step"] for v in sales[i] if v["turn"]==item["turn"]==item["first_board_turn"] and v["step"]<arrival
                and any(k>=board and e["turn"]==v["turn"] and e["board"].get(item["eid"])==item["card_index"]
                    and v["eid"] not in e["board"] for k,e in reached[i].items())]
            proofs.append(dict(eid=item["eid"],card=item["card"],tier=item["printed_tier"],buy=arrival,
                first_board=board,paid=w["decision"],high_by_next=quick,end_turns=ends,full_sales=replacements))
        packed.append(dict(native=game["native"],rank=game["rank"],source_ids=sorted({u[2] for u in actual}),
            archived_sources_checked=bool(record["sources"]),paid=list(watch.values()),free=sum(u["price"]==0 for u in game["upgrades"]),
            end_tiers=sorted({x["tier"] for x in record["end_turn"]}),confirmed=proofs,
            full_board_sales=sales[i],effective_positive_legal=record["paid_legal"],effective_positive_declined=record["paid_declined"]))
    return packed


def summary(games):
    counts=Counter()
    for g in games:
        w=g["paid"];d=g["confirmed"]
        counts.update(games=1,autonomous_paid=bool(w),paid_events=len(w),free_events=g["free"],
            games_with_observed_decline=g["effective_positive_declined"]>0,
            games_with_high_offer=any(x["offer"] for x in w),games_with_high_purchase=any(x["high_buys"] for x in w),
            games_with_exact_deployment=bool(d),games_with_high_exact=any(x["high_by_next"] for x in d),
            games_with_kept_two_end_turns=any(len(set(x["end_turns"]))>=2 for x in d),
            games_with_full_board_replacement=any(x["full_sales"] for x in d),
            payments_with_offer=sum(x["offer"] is not None for x in w),
            payments_with_purchase=sum(bool(x["high_buys"]) for x in w),
            payments_with_exact=len({x["paid"] for x in d if x["high_by_next"]}))
    return dict(counts)


def main(mode):
    with mix.research.run_lock(OUT):
        engine,bank,cat,_,ref=trace.donor.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        src={}
        for s in (19001,29003):
            for role in ("economic","current","recurrent"):
                folder=(mix.research.OUT/"round-memory-ppo-v1"/"dev-032"/f"{s}-{role}" if role!="economic"
                        else mix.research.OUT/"opening-economy-v1"/"dev"/f"24-{s}")
                src[f"{s}-{role}"]=[folder/f"{k}.json.gz" for k in mix.DEV_BLOCKS]
        store.freeze(OUT/"protocol.json",dict(code=trace.donor.train.sha(Path(__file__)),tracer=trace.donor.train.sha(Path(trace.__file__)),
            bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],keys=mix.DEV_BLOCKS,
            tapes={tag:[trace.donor.train.sha(p) for p in paths] for tag,paths in src.items()},
            scope="All six existing 32-hall fixed development blocks per seed and role, original economic versus both fixed 32-update roles. Deterministic replay only, same seed, actions, paid events, final position and draws where originally logged. Original economic source streams were unlogged, now reproduced. No new performance outcomes.",
            definitions="After each autonomous positive-price payment, until the next payment or the following recruit ends, count ordinary pending-none legal BUY options for minions with printed tier above prepayment tier, actual purchases of such offers and separately exact same-entity purchase, play and board observation by T+1. Native legal offers ignore any further trainer filtering, actual submitted actions obey original filter. End-of-turn retention requires two different explicit voluntary END observations of that very instance. Full-board replacement requires native full-board sale followed in same turn by purchase, exact deployment and both absence of old instance and presence of new at END. Transforms, magnetic and instantly consumed entities can remain unconfirmed. Visible high tier does not prove that payment caused that offer; unknown outcomes stay in the full game denominator."))
        if mode=="register":return
        out={}
        for tag,paths in src.items():
            rows=[]
            for k,p in zip(mix.DEV_BLOCKS,paths,strict=True):
                if (mix.research.RUN/"pause.requested").exists():return
                dest=OUT/tag/p.name
                if not dest.exists():c.gzip_write(dest,replay(engine,field,cat,p,k))
                rows.extend(c.read_gz(dest))
            out[tag]=summary(rows)
            print(tag,out[tag],flush=True)
        store.freeze(OUT/"results.json",out)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("register","run"))
    OUT.mkdir(parents=True,exist_ok=True)
    main(a.parse_args().mode)
