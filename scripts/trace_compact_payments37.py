"""Explain all naturally paid upgrades in the fixed update-64 ordinary trajectories."""
from collections import Counter
from pathlib import Path

import probe_compact_investment37 as probe


core, c, L, np, r, store, mix = probe.core, probe.c, probe.L, probe.np, probe.r, probe.store, probe.mix
OUT=probe.OUT/"natural-payments"


def family(action, hand):
    if action<8:
        return ("end","refresh","freeze","upgrade","hero_power_1","hero_power_2","dark_gift","cancel")[action]
    if action<16:return "buy"
    if action<23:return "sell"
    if action<30:return "activate"
    if action<46:return "choice"
    if action<126:return "play_minion" if hand[(action-46)//8,1]>0 else "play_other"
    if action<196:return "magnetize"
    return "flip_hand" if action==196 else "move"


def replay(engine,field,cat,model,key,reference):
    n=len(reference)
    env=engine.BatchEnv(n,seed=key,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=2)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    filt=c.action_filter(core.p.filter_spec(),env.n_slots)
    live=np.ones(n,bool);cursor=np.zeros(n,int)
    traces=[dict(native_seed=g["native_seed"],placement=g["placement"],payments=[],purchases=[]) for g in reference]
    bought=[{} for _ in reference];pending=[{} for _ in reference]
    for i,g in enumerate(reference):
        if c.orjson.loads(env.save(i))["game"]["seed"]!=g["native_seed"]:
            raise ValueError("Wrong native opening")
    physical=0
    for step in range(1,4001):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            lanes=own//8
            f,ids=obs["features"][own],obs["cards"][own]
            masks=filt.apply(f,obs["action_mask"][own],own)
            act=np.array([reference[i]["actions"][cursor[i]] for i in lanes])
            if not masks[np.arange(len(own)),act].all():raise ValueError("Illegal saved action")
            paying=(act==L.A_UPGRADE)&(f[:,11]>0)
            if paying.any():
                z=probe.scores(model,f,ids,masks)
            for j,i in enumerate(lanes):
                k=int(cursor[i]);row=traces[i];a=int(act[j]);x=f[j]
                turn,tier,gold,fee=[int(round(v*float(x[col]))) for col,v in ((0,20),(10,6),(7,10),(11,10))]
                pays=row["payments"]
                if pays and pays[-1]["index"]==k-1:
                    pays[-1]["next_observation"]=[turn,tier,gold]
                if paying[j]:
                    option=z[j].copy();option[L.A_UPGRADE]=-np.inf
                    alt=int(option.argmax())
                    if not masks[j,alt] or int(z[j].argmax())!=a:
                        raise ValueError("Frozen policy differs at a natural payment")
                    shop=x[slice(*L.F["shop"])].reshape(8,L.ITEM_F)
                    hand=x[slice(*L.F["hand"])].reshape(10,L.ITEM_F)
                    purch=masks[j,L.A_BUY:L.A_SELL]
                    minions=np.flatnonzero(purch & (shop[:,1]>0) & (np.rint(shop[:,2]*5)>0)
                                          & (np.rint(shop[:,2]*5)<=gold))
                    other=family(alt,hand)
                    if other=="buy":other="buy_minion" if shop[alt-L.A_BUY,1]>0 else "buy_other"
                    pays.append(dict(index=k,turn=turn,tier=tier,gold=gold,price=fee,alternative=alt,
                        family=other,score_margin=float(z[j,a]-z[j,alt]),cash_affordable_minions=len(minions),
                        cash_affordable_after_fee=int((np.rint(shop[minions,2]*5)<=gold-fee).sum()),
                        next_observation=None))
                if not pays:
                    continue
                is_buy=L.A_BUY<=a<L.A_SELL
                is_play=L.A_PLAY<=a<L.A_MOVE
                if not (is_buy or is_play or pending[i]):
                    continue
                owner=c.orjson.loads(env.save(int(i)))["game"]["players"][0]
                if pending[i]:
                    board={v["eid"]:v["card"] for v in owner["board"]}
                    regular=x[L.F["pending"][0]]>0
                    for eid,obj in list(pending[i].items()):
                        if board.get(eid)==obj["card_index"]:
                            obj["observed_board"]=[k,turn];del pending[i][eid]
                        elif regular:
                            # Unresolved transforms, triples and removals remain unconfirmed.
                            del pending[i][eid]
                if is_buy:
                    slot=a-L.A_BUY
                    item=owner["shop"][slot]["item"]
                    if "Minion" not in item:
                        continue
                    body=item["Minion"];cid=body["card"];eid=body["eid"]
                    if ids[j,L.C["shop"][0]+slot]!=cid+1 or eid in bought[i]:
                        raise ValueError("Shop entity mismatch")
                    rec=dict(index=k,turn=turn,eid=eid,card_index=cid,card=cat.cards[cid+1]["id"],
                             printed_tier=cat.cards[cid+1]["tier"],paid_index=len(pays)-1,
                             played=None,observed_board=None,magnetic=None)
                    bought[i][eid]=rec;row["purchases"].append(rec)
                elif is_play:
                    mag=a>=L.A_MAGNETIZE
                    slot=(a-L.A_MAGNETIZE)//L.N_BOARD if mag else (a-L.A_PLAY)//L.N_POS
                    item=owner["hand"][owner.get("hand_page",0)*L.N_HAND+slot]["item"]
                    if "Minion" not in item:
                        continue
                    body=item["Minion"];obj=bought[i].get(body["eid"])
                    if ids[j,L.C["hand"][0]+slot]!=body["card"]+1:raise ValueError("Hand source mismatch")
                    if obj is not None and obj["card_index"]==body["card"]:
                        if mag:
                            obj["magnetic"]=k
                        elif obj["observed_board"] is None:
                            obj["played"]=k;pending[i][body["eid"]]=obj
            moves[own]=act;filt.record(own,act);cursor[lanes]+=1
        physical+=int(live.sum())
        stopped,info=c.step(env,live,moves,obs)
        for i in stopped:
            g=reference[i]
            if (cursor[i]!=len(g["actions"]) or traces[i]["placement"]!=int(info["placement"][i*8])
                or seats.exposures[i]!=g["sources"] or [x["index"] for x in traces[i]["payments"]]
                !=[x["decision"] for x in g["upgrades"] if x["price"]>0]):
                raise ValueError("Changed original cash-upgrade events, rank, number of actions or field")
        if not live.any():return dict(rows=traces,physical_steps=physical,batches=step)
    raise ValueError("Unfinished reconstruction")


def describe(rows):
    counts=Counter();alternatives=Counter();first=Counter();by_turn=Counter()
    for g in rows:
        events=g["payments"];counts["games"]+=1;counts["paid_games"]+=bool(events)
        for j,p in enumerate(events):
            counts["positive_price_events"]+=1;alternatives[p["family"]]+=1;by_turn[p["turn"]]+=1
            if j==0:first[p["family"]]+=1
            counts["affordable_minion_before"]+=bool(p["cash_affordable_minions"])
            counts["affordable_before_but_not_after_fee"]+=bool(p["cash_affordable_minions"] and not p["cash_affordable_after_fee"])
            after=p["next_observation"]
            if after and after[0]==p["turn"]:
                counts["same_turn_observed"]+=1
                counts["tier_rose"]+=after[1]>p["tier"]
                counts["net_gold_drop_equals_fee"]+=(p["gold"]-after[2]==p["price"])
        deployed=[u for u in g["purchases"] if u["observed_board"] and u["played"] is not None]
        higher=[]
        for u in deployed:
            p=events[u["paid_index"]]
            if u["printed_tier"]>p["tier"] and u["observed_board"][1]<=p["turn"]+1:
                higher.append(u)
        counts["games_matching_bought_played_deployed"]+=bool(deployed)
        counts["games_deploy_above_previous_paid_tier_by_next_round"]+=bool(higher)
        counts["matching_purchased_deployments"]+=len(deployed)
    return dict(counts=dict(counts),top_nonpayment_at_paid=dict(alternatives),top_nonpayment_at_first_paid=dict(first),
                payment_turn_counts=dict(by_turn))


def main():
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),source=r.train.sha(probe.OUT/"tapes.json"),
        design="Re-enact all 512 unmodified ordinary games already scored at compact update 64 with their original action and source streams. At each naturally submitted positive-price upgrade reconstruct the actual model's highest scored legal non-upgrade, count affordable cash-priced minions in the offer and whether money remains to buy one after the posted fee. Verify the next observed own tier and net gold at the same turn separately. No new comparison or return labels. Track ordinary purchased then played minion by actual same card and entity observed on board before or at the next regular learner decision after play (pending prompts allowed); report earlier paid tier and deployment by following round. Immediate transform, triple, magnet, invisible or unconfirmed outcomes excluded from confirmed deployments."))
    torch=core.torch;torch.set_num_threads(1)
    with mix.research.run_lock(OUT),core.p.replay.recover.deferred_opponent_discover():
        eng,bank,cat,_,_=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        manifest=mix.read(probe.OUT/"tapes.json");out={}
        for s in core.KEYS:
            model,_=core.restore(cat,s,64);rows=[]
            for key in probe.KEYS:
                if core.paused():return
                src=manifest[f"{s}/{key}/natural"];path=probe.OUT/src["path"]
                r.train.old.expect_sha(path,src["sha256"])
                dest=OUT/str(s)/path.name
                if not dest.exists():
                    c.gzip_write(dest,replay(eng,field,cat,model,key,c.read_gz(path)["rows"]))
                rows.extend(c.read_gz(dest)["rows"])
            if len({g["native_seed"] for g in rows})!=256:raise ValueError("Repeated ordinary opening")
            out[s]=describe(rows)
        store.freeze(OUT/"results.json",dict(by_seed=out,new_openings=0))


if __name__=="__main__":
    main()
