"""Test the compact actor's dependence on the trainer's six-positioning-action allowance."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import continue_reflector_rules37 as study

base,c,r,mix,store,np = study.base,study.c,study.r,study.mix,study.store,study.base.np
OUT=study.OUT.parent/"compact-move-allowance-v1"
KEYS=[571_735_037+64*i for i in range(4)]
ROLES=("six","native_moves")


def protocol():
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),native=study.repair.NEW,
        weights={s:study.control.state_at(s,384) for s in base.KEYS},rules=mix.dev.exam.fnd.store.old.full_rules(),
        filter=base.p.FILTER,keys=KEYS,block=32,
        reason="Previous -4 anti-undo scoring experiment on two 50k backbones produced only +.031 mean. A compact "
               "actor trained on entire normal games now shows at least four consecutive alternating inverse native "
               "moves in every one of 192 existing development tapes of each seed. Its pair scorer has an ordering-"
               "invariant pooled board, no explicit absolute or relative slot feature. Test whether it relies on "
               "the trainer using up six moves to continue the economy. No assumption that individual moves are bad.",
        intervention="On new fixed training-bank openings evaluate the same greedy compact-384 separately with "
               "move_cap=6 vs move_cap=0 (no trainer move ceiling). Original trainer cancel/refreeze constraints, "
               "native per-turn cap 50, source streams, corrected rules and all weights identical. No action bonus, "
               "inverse-move penalty, new chooser or new training. Both choices keep Flip Hand Page distinct. "
               "Shared roots, exact equality of prefix until first differing move support. Inspect actual native "
               "counter only for engineering when sole native legal move is end; expose no new field to actor.",
        decision="Rank gain is unrestricted-minus-six placement, positive for the original constrained actor. "
                "If each seed deteriorates and equal-seed degradation >=.20 with paired lower 95% >0, and >25% "
                "of roots per seed under released mask reach an actual native-cap close with >=3 ordinary gold, "
                "prioritize training a public order-aware full-action actor with normal terminal payoff. Otherwise "
                "preserve the limitation and compare other ongoing studies. This paired diagnostic on the fixed "
                "185-source bank does not independently accept a candidate or modify original formal thresholds."))


def rollout(field,model,key,seed,role):
    spec=SimpleNamespace(cfg=SimpleNamespace(**dict(base.p.FILTER,move_cap=6 if role=="six" else 0)))
    observe=c.observation
    metadata=[dict(closes=[],turn_by_action=[],native_can_move=[]) for _ in range(32)]
    def observe_counter(env,seats,live):
        observation,own,moves=observe(env,seats,live)
        for slot in own:
            h=int(slot)//8
            raw=observation["action_mask"][slot]
            turn=int(round(20*float(observation["features"][slot,0])))
            data=metadata[h]
            data["turn_by_action"].append(turn)
            data["native_can_move"].append(bool(raw[197:].any()))
            if raw[0] and raw.sum()==1:
                game=c.orjson.loads(env.save(h))["game"]
                p=game["players"][0]
                if p["actions_this_turn"]>=50 and not p["uncapped"] and not p["pending"]:
                    data["closes"].append(dict(turn=turn,action_index=len(data["turn_by_action"])-1,
                                               counter=p["actions_this_turn"],gold=p["gold"],tier=p["tier"]))
        return observation,own,moves
    with patch.object(base.p,"filter_spec",lambda:spec),patch.object(c,"observation",observe_counter):
        rows,cost,_=base.play(study.engine,field,model,key,32,False,seed)
    for g,meta in zip(rows,metadata,strict=True):
        if len(g["actions"])!=len(meta["turn_by_action"]):raise ValueError("Missing action or pre-action count")
        if any(g["actions"][v["action_index"]]!=0 for v in meta["closes"]):raise ValueError("Native close mismatch")
        g["move_budget"]=meta
    return dict(cost=cost,rows=rows)


def check_pair(six,free):
    if six["native_seed"]!=free["native_seed"]:raise ValueError("Different normal cold starts")
    count=Counter()
    for j,(a,b) in enumerate(zip(six["actions"],free["actions"])):
        turn=six["move_budget"]["turn_by_action"][j]
        if turn!=free["move_budget"]["turn_by_action"][j]:raise ValueError("Unpaired pre-divergence turn")
        if a!=b:
            if count[turn]!=6 or not six["move_budget"]["native_can_move"][j]:
                raise ValueError("Divergence before a support change")
            # Family-count normalization can rerank other families only through the changed move support.
            if a>196 or b<=196:raise ValueError("First divergence was not an enabled native move")
            return True
        count[turn]+=a>196
    if six["actions"]!=free["actions"] or six["placement"]!=free["placement"]:
        raise ValueError("A matching complete prefix has a different result")
    return False


def main(run):
    protocol()
    if not run or (OUT/"results.json").exists():return
    study.torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover():
        field,catalog,_,_=study.inputs()
        allruns={};results={};comp=[];priority=True
        for seed in base.KEYS:
            model=base.restore(catalog,seed,384)[0]
            runs={};absolute={}
            for role in ROLES:
                series=runs[role]=[]
                for key in KEYS:
                    if base.paused():return
                    path=OUT/str(seed)/role/f"{key}.json.gz"
                    if not path.exists():c.gzip_write(path,rollout(field,model,key,seed,role))
                    series.append(c.read_gz(path)["rows"])
                allruns[f"{seed}-{role}"]=series
                rows=sum(series,[])
                if len({g["native_seed"] for g in rows})!=128:raise ValueError("Missing or repeated native start")
                closes=[x for g in rows for x in g["move_budget"]["closes"]]
                moves=[sum(a>196 for a in g["actions"]) for g in rows]
                absolute[role]=dict(**mix.dev.score(rows),moves=sum(moves),accepted_actions=sum(len(g["actions"]) for g in rows),
                    true_cap_closes=len(closes),unspent_gold_at_cap=sum(x["gold"] for x in closes),
                    funded_cap_games=sum(any(x["gold"]>=3 for x in g["move_budget"]["closes"]) for g in rows))
            changed=sum(check_pair(a,b) for a,b in zip(sum(runs["six"],[]),sum(runs["native_moves"],[]),strict=True))
            delta=r.compare.compare(runs["six"],runs["native_moves"],False)
            interval=r.compare.interval(delta);comp.append(delta)
            results[seed]=dict(absolute=absolute,changed_games=changed,gain_from_six=interval)
            priority &= interval["estimate"][0]>0 and absolute["native_moves"]["funded_cap_games"]>32
        base.source_parity(allruns)
        equal=r.compare.interval(np.mean(comp,axis=0))
        store.freeze(OUT/"results.json",dict(seeds=results,equal_gain_from_six=equal,
            prioritize_order_training=bool(priority and equal["estimate"][0]>=.20 and equal["interval"][0][0]>0)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("register","run"))
    main(parser.parse_args().mode=="run")
