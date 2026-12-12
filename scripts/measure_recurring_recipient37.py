"""Recover genuine recurring spell choices and later sales on complete, fixed native training tapes."""
import argparse
from pathlib import Path

import train_native_order37 as order

study, base, c, mix, store, r, np, L = order.study, order.base, order.c, order.mix, order.store, order.r, order.np, order.L
OUT = order.OUT.parent / "recurring-recipient-v1"
STEPS = range(161, 177)
DRAKE = "BG37_Giant_306"
ROAR = "BG28_814"


def register():
    files = {(s,i):order.receipt(s,"whole",i).with_suffix(".json.gz") for s in order.KEYS for i in STEPS}
    store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), model=r.train.sha(order.OUT/"protocol.json"),
        archives={f"{s}-{i}":r.train.sha(p) for (s,i),p in files.items()}, card=DRAKE, attachment=ROAR,
        rationale="The old zero-cost activation study recorded attempts. The joint choice-and-retention question "
        "requires actual recipient options, a paid operating context, spell application to the chosen entity and "
        "subsequent real sale menus. Use each of the 512 unselected whole-policy openings per seed, outside both "
        "development samples used to investigate repeatable wins. Restore every original decision through terminal. "
        "No counterfactual new future, label or model fit. Report chosen, cancelled, attached, retained and sold "
        "separately. At least 20 distinct origins with genuine multi-target accepted Roar applications and 12 "
        "with a later actually chosen sale allowing both a previously verified recipient and an unmarked unit, "
        "per seed. At least 8 of these sale origins per seed must already have autonomously paid. This licenses "
        "a test of terminal consequences only. EIDs used within origins; no source names or EIDs as model inputs."))
    return files


def owner(env,lane):
    return c.orjson.loads(env.save(lane))["game"]["players"][0]


def replay(field,s,i,rows,drakes,roar):
    key=order.KEYS[s]+128*i
    env=study.engine.BatchEnv(len(rows), seed=key, controlled=tuple(range(8)),
                              config=mix.dev.exam.fnd.store.old.full_rules(),threads=2)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    live=np.ones(len(rows),bool)
    tick=np.zeros(len(rows),int)
    receipts=[dict(native=g["native_seed"],menus=[],sales=[],following=[]) for g in rows]
    marks=[set() for _ in rows]
    for h,g in enumerate(rows):
        if c.orjson.loads(env.save(h))["game"]["seed"]!=g["native_seed"]:
            raise ValueError("Mismatched native opening")
    for _ in range(4000):
        obs,own,acts=c.observation(env,seats,live)
        verify=[]
        for slot in own:
            h=int(slot)//8
            k=int(tick[h]); tick[h]+=1
            a=rows[h]["actions"][k]
            mask=obs["action_mask"][slot]
            if not mask[a]:
                raise ValueError("Recorded action is illegal")
            acts[slot]=a
            ids=obs["cards"][slot]
            turn=round(20*float(obs["features"][slot,0]))
            pending_target=bool(obs["features"][slot,L.F["pending"][0]+4])
            board_ids=ids[slice(*L.C["board"])]
            sale=L.A_SELL<=a<L.A_ACTIVATE and bool(marks[h])
            look=bool(marks[h]) and (not receipts[h]["following"] or receipts[h]["following"][-1]["turn"]!=turn)
            if not (sale or look or (pending_target and any(int(x)-1 in drakes for x in board_ids))):
                continue
            player=owner(env,h)
            board=player["board"]
            lookup={v["eid"]:v for v in board}
            marked={e for e in marks[h] if e in lookup and roar in lookup[e]["attached"]}
            paid=any(u["decision"]<k and u["price"]>0 for u in rows[h]["upgrades"])
            if look:
                receipts[h]["following"].append(dict(turn=turn,at=k,marked=sorted(marked)))
            if sale:
                options=[board[j]["eid"] for j in np.flatnonzero(mask[L.A_SELL:L.A_ACTIVATE])]
                receipts[h]["sales"].append(dict(turn=turn,at=k,paid=paid,options=options,
                    marked=sorted(marked.intersection(options)),sold=board[a-L.A_SELL]["eid"]))
            if not pending_target:
                continue
            target=player["pending"][-1].get("Target",{})
            src=target.get("cont",{}).get("Activate",{}).get("eid")
            if src not in lookup or lookup[src]["card"] not in drakes:
                continue
            options=target["options"]
            eligible=np.flatnonzero(mask[L.A_CHOOSE:L.A_PLAY]).tolist()
            if (eligible!=list(range(len(options))) or src in options or not set(options)<=lookup.keys() or
                len(options)!=len(set(options))):
                raise ValueError("Unexpected native recipient mapping")
            chosen=options[a-L.A_CHOOSE] if L.A_CHOOSE<=a<L.A_PLAY else None
            if chosen is None and a!=L.A_CANCEL:
                raise ValueError("Unhandled targeted response")
            menu=dict(turn=turn,at=k,src=src,paid=paid,options=options,choice=chosen,
                before={str(e):lookup[e]["attached"].count(roar) for e in [src,*options]},applied=False)
            receipts[h]["menus"].append(menu)
            if chosen is not None:
                verify.append((h,menu))
        done,info=c.step(env,live,acts,obs)
        for h,menu in verify:
            if h in done:
                menu["post"]="terminal_before_next_observation"
                continue
            after={v["eid"]:v for v in owner(env,h)["board"]}
            delta={str(e):after[e]["attached"].count(roar)-menu["before"][str(e)]
                   for e in (menu["src"],menu["choice"]) if e in after}
            menu["post"]=delta
            menu["applied"]=len(delta)==2 and min(delta.values())>0
            if menu["applied"]:
                marks[h].add(menu["choice"])
        for h in done:
            if (int(tick[h])!=len(rows[h]["actions"]) or rows[h]["sources"]!=seats.exposures[h] or
                    rows[h]["placement"]!=int(info["placement"][8*h])):
                raise ValueError("Incomplete historical reproduction")
        if not live.any():
            return receipts
    raise ValueError("Historical games did not finish")


def summarize(rows):
    totals=dict(origins=len(rows), with_menu=0,with_applied_multi=0,with_choice_of_sales=0,
                with_choice_of_sales_paid=0,with_marked_sold_in_mixed_menu=0,
                menus=0,cancelled=0,chosen=0,confirmed_applied=0,applied_multi=0,
                later_turn_observed=0,retained_two_turns=0)
    for row in rows:
        menus=row["menus"]
        multi=[m for m in menus if m["applied"] and len(m["options"])>=2]
        # Require a real multi-recipient application earlier in this opening, and one
        # of those same previously chosen EIDs still enchanted and legally for sale.
        mixed=[e for e in row["sales"] if set(e["marked"]).intersection(
               m["choice"] for m in multi if m["at"]<e["at"]) and set(e["options"])-set(e["marked"])]
        totals["with_menu"]+=bool(menus)
        totals["with_applied_multi"]+=bool(multi)
        totals["with_choice_of_sales"]+=bool(mixed)
        totals["with_choice_of_sales_paid"]+=any(e["paid"] for e in mixed)
        totals["with_marked_sold_in_mixed_menu"]+=any(e["sold"] in e["marked"] for e in mixed)
        totals["menus"]+=len(menus)
        totals["cancelled"]+=sum(m["choice"] is None for m in menus)
        totals["chosen"]+=sum(m["choice"] is not None for m in menus)
        totals["confirmed_applied"]+=sum(m["applied"] for m in menus)
        totals["applied_multi"]+=len(multi)
        for m in multi:
            later=next((e for e in row["following"] if e["turn"]==m["turn"]+2),None)
            if later:
                totals["later_turn_observed"]+=1
                totals["retained_two_turns"]+=m["choice"] in later["marked"]
    return totals


def run(files):
    field,cat,_,_=study.inputs()
    drakes={v["cid"] for v in cat.cards.values() if v["id"]==DRAKE or v.get("normal_id")==DRAKE}
    roar=cat.by_id[ROAR]["cid"]
    design=mix.read(OUT/"protocol.json")
    stats={}
    for s in order.KEYS:
        records=[]
        for i in STEPS:
            if base.paused():
                return
            dest=OUT/str(s)/f"archive-{i}.json.gz"
            if not dest.exists():
                r.train.old.expect_sha(files[s,i],design["archives"][f"{s}-{i}"])
                c.gzip_write(dest,replay(field,s,i,c.read_gz(files[s,i]),drakes,roar))
            records.extend(c.read_gz(dest))
        if len({g["native"] for g in records})!=512:
            raise ValueError("Missing or duplicated origins")
        stats[s]=summarize(records)
    store.freeze(OUT/"results.json",dict(by_seed=stats,new_independent_openings=0,
        qualifies=all(v["with_applied_multi"]>=20 and v["with_choice_of_sales"]>=12 and
                      v["with_choice_of_sales_paid"]>=8 for v in stats.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","run"))
    mode=parser.parse_args().mode
    files=register()
    if mode=="run":
        order.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            run(files)
