"""Verify in-recruit elimination and native redraw currency on existing ordinary action tapes."""
import argparse
from collections import Counter
from pathlib import Path

import continue_public_standing_ppo37 as standing
import train_paid_shop_redraw37 as redraw

r,mix,c,np,L=standing.r,standing.mix,standing.c,standing.np,standing.L
store=standing.t.store
OUT=mix.research.OUT/"recruit-health-evidence-v1"


def read_transition(engine,game,action):
    copy=engine.Game.from_json(c.orjson.dumps(dict(game,log=[])).decode())
    copy.set_record_log(True)
    copy.step(0,action)
    return c.orjson.loads(copy.state_json())


def life(pl):return pl["health"]+pl["armor"]


def replay(engine,field,cat,key,rows):
    n=len(rows);env=mix.dev.exam.fnd.env_at(engine,n,key);seats=mix.games.SourceSeats(env,field[0],key,field[1])
    live=np.ones(n,bool);cursor=np.zeros(n,int)
    data=[dict(native=row["native_seed"],rank=None,fees=[],final=None) for row in rows]
    redraws=[{v[0]:v[5] for v in row.get("redraw_decisions",[]) if v[3]} for row in rows]
    for i,row in enumerate(rows):
        if c.orjson.loads(env.save(i))["game"]["seed"]!=row["native_seed"]:raise ValueError("New opening on replay")
    with standing.deferred_opponent_discover():
        for _ in range(4000):
            obs,own,actions=c.observation(env,seats,live)
            for slot in own:
                i=int(slot)//8;k=cursor[i];row=rows[i];action=row["actions"][k]
                cursor[i]+=1;actions[slot]=action
                fee=redraws[i].get(k)
                last=k==len(row["actions"])-1 and action!=L.A_END
                if fee is None and not last:continue
                game=c.orjson.loads(env.save(i))["game"];pl=game["players"][0]
                after=read_transition(engine,game,action);now=after["players"][0]
                same=(game["turn"]==after["turn"] and game["last_combats"]==after["last_combats"])
                if fee is not None:
                    if action!=L.A_REFRESH or fee!=int(round(2*obs["features"][slot,12])):raise ValueError("Wrong refresh fee")
                    mal=any(m["counter"]>0 and (cat.cards[m["card"]+1]["normal_id"] or cat.cards[m["card"]+1]["id"])=="BG26_524" for m in pl["board"])
                    data[i]["fees"].append(dict(step=int(k),turn=game["turn"],units=fee,currency="health" if mal else "gold",
                        same_round=same,net_life=life(now)-life(pl),net_gold=now["gold"]-pl["gold"]))
                if last:
                    direct=pl["alive"] and not now["alive"] and same
                    data[i]["final"]=dict(step=int(k),turn=game["turn"],action=action,life_before=life(pl),
                        direct_recruit_elimination=direct,rank_after_own_action=now["placement"],log=after["log"][-12:] if direct else [])
            stop,info=c.step(env,live,actions,obs)
            for i in stop:data[i]["rank"]=int(info["placement"][8*i])
            if not live.any():break
    for i,(old,new) in enumerate(zip(rows,data,strict=True)):
        if (old["placement"]!=new["rank"] or len(old["actions"])!=cursor[i] or len(redraws[i])!=len(new["fees"])
                or not seats.exposures[i] or (old["sources"] and seats.exposures[i]!=old["sources"])):
            raise ValueError("Replay did not reproduce original actions, exposure or rank")
        if new["final"] and new["final"]["direct_recruit_elimination"] and new["final"]["rank_after_own_action"]!=new["rank"]:
            raise ValueError("Direct and actual terminal ranks differ")
    return data


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        eng,bank,cat,parents,ref=r.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),bank=ref["replay_banks"]["warmstart"],
            engine=eng.build_info()["source_hash"],standing_recovery=r.train.sha(standing.t.OUT/"protocol-v3.json"),
            trigger="At the recovered standing checkpoint the learning seat lost its final life to a Wrath Weaver trigger on playing a Demon. Independently, recruit.rs::refresh uses a Malchezaar with positive remaining counter to spend Health instead of Gold despite a positive public refresh price. The earlier paid-redraw qualification and charges column use the nominal price, standard minion affordability and actual native choice; they did not classify currency. Retain those training decisions and endpoints without alteration.",
            design="Preassign all six canonical 32-hall blocks for both seeds and economic/own/standings roles of the locked standing-032 evaluation. Replay actual actions and recorded draws. Inspect every last non-END owner action independently on an exact pre-state clone and count direct recruitment elimination only if the player goes alive to dead before the actor loses control and last combat records and turn stay the same. Record last-action triggered logs. Denominator all normal origins including other eliminations. Fixed repeated field; no paid-branch attribution or overall rank claim.",
            redraw="Separately after the existing paid-redraw final lock, account for actual Gold/Health currency of every candidate-requested redraw in every one of the 256 new ordinary evaluation roots per seed/arm. Nominal fee and net life and gold movement are separate; other card effects can refund/prevent/add. Re-enact with no model edits, new comparisons or retuning. The audit sees own private native objects for evidence only, never policy inputs."))
        if mode=="register":return
        if mode=="redraw" and not (redraw.OUT/"normal/results.json").exists():return
        for s in parents:
            roles=("economic","own","standings") if mode=="standing" else redraw.ROLES
            keys=mix.DEV_BLOCKS if mode=="standing" else redraw.FRESH
            for role in roles:
                collected=[]
                for key in keys:
                    if (mix.research.RUN/"pause.requested").exists():return
                    if mode=="standing":
                        src=(r.opening.OUT/"dev"/f"24-{s}" if role=="economic" else standing.t.OUT/"dev-032"/f"{s}-{role}")/f"{key}.json.gz"
                    else:src=redraw.OUT/"normal"/f"{s}-{role}"/f"{key}.json.gz"
                    dest=OUT/mode/f"{s}-{role}"/src.name
                    if not dest.exists():
                        games=replay(eng,field,cat,key,c.read_gz(src))
                        c.gzip_write(dest,dict(original=r.train.sha(src),games=games))
                    receipt=c.read_gz(dest)
                    if receipt["original"]!=r.train.sha(src):raise ValueError("Reference tape changed")
                    collected+=receipt["games"]
                counter=Counter()
                for g in collected:
                    counter["origins"]+=1;counter["non_end_final"]+=int(g["final"] is not None)
                    counter["verified_direct_death"]+=int(bool(g["final"] and g["final"]["direct_recruit_elimination"]))
                    for e in g["fees"]:counter[e["currency"]+"_events"]+=1;counter[e["currency"]+"_units"]+=e["units"]
                store.freeze(OUT/mode/f"{s}-{role}.json",dict(counter))
        store.freeze(OUT/mode/"results.json",{f"{s}-{role}":mix.read(OUT/mode/f"{s}-{role}.json") for s in parents for role in roles})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","standing","redraw"))
    main(parser.parse_args().mode)
