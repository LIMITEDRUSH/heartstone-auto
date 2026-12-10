"""Screen and independently retest complete upgrade and hold routes on fresh 37.2 roots."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import build_operations_foundation37 as fnd
import upgrade_route_policy37 as coaching


c, recruit, L, prior = fnd.c, fnd.recruit, fnd.L, fnd.old
np, torch, store = fnd.np, fnd.torch, fnd.store
OUT = fnd.OUT.parent / "upgrade-route-teaching"
MODELS = (19001,29003)
STARTS = {19001:1_893_000_000,29003:1_894_000_000}
HALLS = 56
GROUPS = ("paid","ready")
PER_GROUP = 8
SCREEN = tuple(range(1,5))
CONFIRM = tuple(range(101,117))
ARMS = ("hold-model","up-model","hold-balanced","up-balanced","hold-growth","up-growth")


def read(path):
    return fnd.read(path)


def key(*tokens):
    return fnd.keyed("teaching-upgrade-v1",*tokens)


def items_and_bank():
    engine=c.direct.run.exam.full_environment()
    banks, provenance, catalog=fnd.banks(engine)
    catalog.by_id={card["id"]:card for card in catalog.cards.values()}
    foundation_protocol = read(fnd.OUT/"protocol.json")
    paths = {s:c.direct.get_weight("original",s,prior.BUDGET) for s in MODELS}
    if any(paths[s][1]!=foundation_protocol["weights"][str(s)] for s in MODELS):
        raise ValueError("Different original curriculum checkpoints")
    files = [Path(__file__),Path(coaching.__file__),Path(fnd.__file__),Path(c.__file__),Path(recruit.__file__),
             Path(fnd.fork.__file__),Path(sys.modules[c.RecordedSeats.__module__].__file__)]
    spec = dict(build=engine.game_version(),native=engine.build_info()["source_hash"],
                weights={str(s):paths[s][1] for s in MODELS}, source_seeds=STARTS,halls_per_weight=HALLS,
                stratum_quota=PER_GROUP, training_bank=provenance["warmstart"],
                holdout="36 operations questions and 39 reserved Firestone sources excluded; train replay pool only.",
                selection="Fresh T5-8 one-star ordinary recruit states, one root per native lobby. Paid: "
                "eligible purchase fails after paying for upgrade. Ready: after upgrade at least four gold, "
                "four units, combined health and armor at least 22, legal refresh and real alternative buy. "
                "Select paid then ready by deterministic seed-keyed order. Rotate preferred rounds within group.",
                opponents="Seven seats independently draw from the same 185 training sources on given turn.",
                arms=list(ARMS), root_action="Force upgrade on up arms; hold-model follows its highest legal "
                "non-upgrade; assisted hold first takes the visible alternative. Hold blocks upgrades for "
                "two recruit rounds, then permits them. Balanced and growth apply the same respective observable "
                "controller to both hold and upgrade, for four or five recruit rounds, then resume the frozen policy. "
                "Controllers receive only current player observation, legal mask, frozen model scores and own counters.",
                pair_random="Every branch in a pair shares initial native state and a fresh RNG and opponent "
                "draw-key stream. Later draws may diverge by the actions and calls. All confirmation stream keys are new.",
                screen_futures=list(SCREEN), confirmation_futures=list(CONFIRM),
                screen_selection="Each side's best assisted route versus the best opposite arm. Candidate needs "
                "mean lead at least 0.25 and at least two strictly better paired outcomes in screening. For the up "
                "side it must also beat hold-model on screen; for hold it must be within 0.25 of hold-model. "
                "Keep up to two per side within each training seed and root stratum, ordered by lead. Freeze choices.",
                confirmation="Same selected routes and alternatives on 16 new streams. Require mean lead at "
                "least 0.50 and paired 95% lower bound above zero against the locked opposite route. For up require "
                "the same against hold-model, and evidence it recruited a matched high-tier component on at least "
                "one successful confirmed path. For hold the mean vs hold-model must be within 0.25. Opposite-arm "
                "advantage must be positive in both equal confirmation halves. Placement is primary. First is reported.",
                source_sha256={p.name:store.FINGERPRINT(p) for p in files})
    store.freeze(OUT/"protocol.json",spec)
    return engine,banks["warmstart"],catalog,paths,store.FINGERPRINT(OUT/"protocol.json")


def eligibility(f,cards,mask,catalog):
    turn,tier = recruit._int(f[0],20),recruit._int(f[10],6)
    if not (5<=turn<=8 and tier==1 and f[L.F["pending"][0]] and mask[L.A_UPGRADE]):
        return None
    shop,weak,size=prior.action_context(f,cards,mask,catalog)
    hold,offer=prior.best_tempo(shop,weak,size)
    gold,price=recruit._int(f[7],10),recruit._int(f[11],10)
    life=recruit._int(f[5],40)+recruit._int(f[6],20)
    if price>0 and offer and gold-price<offer["price"]:
        return "paid",hold,offer
    if gold-price>=4 and life>=22 and size>=4 and mask[L.A_REFRESH] and shop:
        if hold is None:
            offer=max(shop,key=lambda x:(x["value"],-x["action"]))
            hold=offer["action"]
        return "ready",hold,offer
    return None


def capture(seed,engine,model,bank,catalog,protocol_sha):
    path=OUT/f"states-{seed}.json.gz"
    manifest=OUT/f"roots-{seed}.json"
    if manifest.exists():
        raw=read(manifest)
        if raw["protocol_sha256"]!=protocol_sha or raw["archive_sha256"]!=store.FINGERPRINT(path):
            raise ValueError("Source archive hash mismatch")
        return raw,c.read_gz(path)
    env=fnd.env_at(engine,HALLS,STARTS[seed])
    seats=c.MappedSeats(env,bank,list(range(HALLS)),[STARTS[seed]]*HALLS)
    filt=c.action_filter(model,env.n_slots)
    native=[]
    for hall in range(HALLS):
        text=env.save(hall)
        saved=c.orjson.loads(text)
        if saved["index"] or any(p["previous_warband"] for p in saved["game"]["players"]):
            raise ValueError("Source game isn't a fresh first-round lobby")
        native.append((saved["game"]["seed"],c.sha(text.encode())))
    old_roots=set()
    for kind in ("exam","warmstart"):
        old_roots.update(m["native_seed"] for m in read(fnd.OUT/f"{kind}-manifest.json")["items"])
    if set(s for s,_ in native)&old_roots:
        raise ValueError("An older operations root overlaps the source game pool")
    live=np.ones(HALLS,bool)
    latest=np.zeros(HALLS,int)
    found={}
    for _ in range(4000):
        obs,slots,actions=c.observation(env,seats,live)
        mask,score=c.policy_scores(model,obs,slots,filt)
        chosen=score.argmax(1)
        for j,slot in enumerate(slots):
            hall=int(slot)//c.WIDTH
            f,cards=obs["features"][slot],obs["cards"][slot]
            turn=latest[hall]=recruit._int(f[0],20)
            hit=eligibility(f,cards,mask[j],catalog)
            if hit is None or (hall,hit[0],turn) in found:
                continue
            group,hold,offer=hit
            seal,state_hash=fnd.snapshot_payload(env,hall,filt,seats)
            ident=f"{seed}.{hall:02d}.{group}.t{turn}"
            root=fnd.visible(f,cards,catalog,mask[j])
            found[hall,group,turn]=(dict(id=ident,weight=seed,hall=hall,native_seed=native[hall][0],
                initial_sha256=native[hall][1],state_sha256=state_hash,group=group,root=root,
                hold_action=hold,hold_offer=offer,root_action=int(chosen[j]),
                feature_sha256=c.array_sha(f),cards_sha256=c.array_sha(cards),
                effective_mask_sha256=c.array_sha(mask[j]),native_mask_sha256=c.array_sha(obs["action_mask"][slot])),seal)
        filt.record(slots,chosen)
        actions[slots]=chosen
        c.step(env,live,actions,obs)
        if (latest[live]>=9).all():
            break
    else:
        raise ValueError("Source capture failed to leave T5-8")
    result={}
    used=set()
    counts=Counter(k[1] for k in found)
    for group in GROUPS:
        for i in range(PER_GROUP):
            target = 5 if group=="paid" else 6+i%3
            eligible=[(m,s) for (h,g,t),(m,s) in found.items() if g==group and h not in used]
            if not eligible:
                raise ValueError(f"Too few {group} source lobbies for seed {seed} ({counts})")
            m,s=min(eligible,key=lambda v:(abs(v[0]["root"]["turn"]-target),key("select",i,v[0]["id"])))
            result[m["id"]]=(m,s)
            used.add(m["hall"])
    archive={k:s for k,(_,s) in result.items()}
    meta=dict(protocol_sha256=protocol_sha, items=[m for m,_ in result.values()],eligible=counts,
              archive_sha256=c.gzip_write(path,archive))
    store.freeze(manifest,meta)
    return meta,archive


def pair_seal(archive,item,future):
    seal=fnd.fork.rerandomized_data(archive[item["id"]],item,0)
    native=dict(seal["native"])
    game=dict(native["game"])
    game["rng"]={"s":[key(item["id"],future,"rng",i) for i in range(4)]}
    native["game"]=game
    return dict(seal,native=native,sampler_seed=key(item["id"],future,"seats"))


def make_move(meta,arm,n,t,f,cards,mask,score,catalog,traits,tracker):
    direction,profile=arm.split("-")
    wanted=int(score.argmax())
    d=t-meta["root"]["turn"]
    if not n:
        if direction=="up":
            return L.A_UPGRADE,"decision_to_upgrade"
        if profile!="model":
            return meta["hold_action"],"decision_to_hold_and_spend"
    if t!=tracker["turn"]:
        tracker.update(turn=t,leveled=False,refreshes=0,positioned=False)
    stay=direction=="hold" and d<=1
    if profile=="model" or d>=coaching.HORIZON.get(profile,0):
        if stay and wanted==L.A_UPGRADE:
            alternative=score.copy()
            alternative[L.A_UPGRADE]=-np.inf
            wanted=int(alternative.argmax())
        return wanted,"frozen_policy"
    return coaching.choose_action(f,cards,mask,score,catalog,traits,profile,tracker,not stay)


def action_event(action,f,cards,catalog,traits,p,reason):
    detail=prior.action_detail(action,f,cards,catalog)
    zone_by_kind={"buy":("shop",L.A_BUY,1),"sell":("board",L.A_SELL,1),
                  "play":("hand",L.A_PLAY,L.N_POS),"magnetize":("hand",L.A_MAGNETIZE,L.N_BOARD)}
    if detail["kind"] in zone_by_kind:
        zone,start,stride=zone_by_kind[detail["kind"]]
        j=(action-start)//stride
        key_=int(recruit._cards(cards,zone)[j])
        unit=recruit._native_minion(p,zone,j)
        if unit is not None:
            if int(unit["card"])+1!=key_:
                raise ValueError("Card and native entity disagree")
            companions=np.array([x for x in recruit._cards(cards,"board") if x],dtype=int)
            related=coaching.potential(key_,companions,recruit._cards(cards,"hand"),traits,catalog)
            detail.update(eid=int(unit["eid"]),printed_tier=catalog.cards[key_]["tier"],fit=round(related,3))
    detail["reason"]=reason
    return detail


def terminal_routes(engine,model,bank,catalog,archive,configs,teach=False):
    traits=coaching.card_traits(catalog)
    prepared=[pair_seal(archive,m,future) for m,future,_ in configs]
    env=fnd.env_at(engine,len(configs),1_895_000_000)
    seats=c.MappedSeats(env,bank,[s["logical_hall"] for s in prepared],[s["sampler_seed"] for s in prepared])
    filt=c.action_filter(model,env.n_slots)
    live=np.ones(len(configs),bool)
    rows,trackers,traces = [],[],[]
    for lane,((m,future,arm),seal) in enumerate(zip(configs,prepared,strict=True)):
        rows.append(dict(id=m["id"],future=future,arm=arm,root_sha=fnd.fork.install(env,lane,seal,seats,filt),
                         events=[],boards={},combat={},max_tier=1))
        trackers.append(dict(turn=0,leveled=False,refreshes=0,positioned=False))
        traces.append([])
    for _ in range(4000):
        obs,own,actions=c.observation(env,seats,live)
        masks,scores=c.policy_scores(model,obs,own,filt)
        for j,slot in enumerate(own):
            i=int(slot)//c.WIDTH
            meta,_,arm=configs[i]
            row,trail,tracker=rows[i],traces[i],trackers[i]
            f,cards=obs["features"][slot],obs["cards"][slot]
            t,tier=recruit._int(f[0],20),recruit._int(f[10],6)
            if not trail:
                fnd.root_check(dict(meta,tempo_plan={"index":meta["hold_action"]},growth_plan={"index":L.A_UPGRADE}),
                               f,cards,masks[j],obs["action_mask"][slot],scores[j],catalog)
            old_turn=tracker["turn"]
            action,reason=make_move(meta,arm,len(trail),t,f,cards,masks[j],scores[j],catalog,traits,tracker)
            if not masks[j,action]:
                raise ValueError(f"Route selected illegal action {action} for {meta['id']}")
            tracker["turn"]=t
            if action==L.A_UPGRADE:
                tracker["leveled"]=True
            if action==L.A_REFRESH:
                tracker["refreshes"]+=1
            tracker["positioned"]|=action>L.A_MOVE
            row["max_tier"]=max(row["max_tier"],tier+int(action==L.A_UPGRADE))
            d=t-meta["root"]["turn"]
            if d<=5:
                if old_turn!=t or recruit.needs_entity_snapshot(action):
                    game=c.orjson.loads(env.save(i))["game"]
                    p=game["players"][0]
                    if old_turn!=t:
                        row["combat"].update(prior.latest_combat(game,t-2))
                else:
                    p=None
                if action==L.A_END:
                    row["boards"][str(t)]=dict(eids=[unit["eid"] for unit in p["board"]],
                        tier=tier,health=p["health"],armor=p["armor"],gold=p["gold"],
                        total_atk_hp=sum(u["atk"]+u["hp"] for u in p["board"]))
                if (not trail or action in (L.A_END,L.A_REFRESH,L.A_UPGRADE)
                        or recruit.needs_entity_snapshot(action) or L.A_CHOOSE<=action<L.A_PLAY):
                    event=action_event(action,f,cards,catalog,traits,p,reason)
                    event.update(turn=t,step=len(trail),tier=tier,gold=recruit._int(f[7],10),
                                 model_proposal=int(scores[j].argmax()))
                    row["events"].append(event)
                if teach and (not trail or reason in ("play_engine","buy_engine","clear_engine_slot",
                                                       "search_with_purchase_reserve","advance_with_reserve",
                                                       "buy_stabilizer","field_minion","replace_weak_unit")):
                    row.setdefault("teaching",[]).append(dict(step=len(trail),action=action,reason=reason,turn=t,
                          feats=f.astype(np.float16).tolist(), cards=cards.tolist(),mask=np.packbits(masks[j]).tolist()))
            actions[slot]=action
            trail.append(action)
        filt.record(own,actions[own])
        ended,info=c.step(env,live,actions,obs)
        for lane in ended:
            row=rows[lane]
            row.update(placement=int(info["placement"][lane*c.WIDTH]),actions=len(traces[lane]),
                       action_sha256=c.sha(c.canonical(traces[lane])),illegal=0,rejected=0)
        if not live.any():
            return rows
    raise ValueError("A route did not reach a native terminal")


def replay_shard(path,expected,action):
    receipt=path.with_suffix(".receipt.json")
    if receipt.exists():
        if read(receipt)!=dict(**expected,sha256=store.FINGERPRINT(path)):
            raise ValueError(f"Committed raw shard differs: {path}")
        return c.read_gz(path)
    rows=action()
    if len(rows)!=expected["rows"] or any(row["illegal"] or row["rejected"] for row in rows):
        raise ValueError("Incomplete or illegal paired continuation")
    store.freeze(receipt,dict(**expected,sha256=c.gzip_write(path,rows)))
    return rows


def screen(seed,engine,model,bank,catalog,meta,archive,digest,smoke=False):
    items=meta["items"]
    rows=[]
    for i in range(0,len(items),2):
        cases=list(product(items[i:i+2],SCREEN,ARMS))
        if smoke:
            selected=[cases[j] for j in (0,1,2,3,4,5)]
            r=terminal_routes(engine,model,bank,catalog,archive,selected)
            if len({x["root_sha"] for x in r})!=1:
                raise ValueError("Smoke routes do not share a clone")
            print(seed,"six smoke continuations matched",flush=True)
            return r
        path=OUT/"raw"/f"screen-{seed}-{i:02d}.json.gz"
        want=dict(protocol_sha256=digest,seed=seed,ids=[m["id"] for m in items[i:i+2]],rows=len(cases))
        rows.extend(replay_shard(path,want,lambda:terminal_routes(engine,model,bank,catalog,archive,cases)))
        print(seed,"screen",i+2,len(items),flush=True)
    return rows


def index_pairs(rows):
    data={}
    roots={}
    for r in rows:
        coord=(r["id"],r["future"],r["arm"])
        part=coord[:2]
        if coord in data or roots.setdefault(part,r["root_sha"])!=r["root_sha"]:
            raise ValueError("Duplicate or unmatched continuation")
        data[coord]=r
    return data


def pair_delta(table,label,left,right,futures):
    return np.array([table[label,i,right]["placement"]-table[label,i,left]["placement"] for i in futures])


def select_for_confirmation(table,meta):
    selected=[]
    for group,direction in product(GROUPS,("hold","up")):
        choices=[]
        for item in meta["items"]:
            if item["group"]!=group:
                continue
            label=item["id"]
            average=lambda arm:np.mean([table[label,i,arm]["placement"] for i in SCREEN])
            best=min((a for a in ARMS if a.startswith(direction+"-") and not a.endswith("model")),key=average)
            opponent=min((a for a in ARMS if not a.startswith(direction+"-")),key=average)
            margin=pair_delta(table,label,best,opponent,SCREEN)
            baseline=pair_delta(table,label,best,"hold-model",SCREEN)
            if margin.mean()<0.25 or (margin>0).sum()<2 or baseline.mean() < (0.0 if direction=="up" else -0.25):
                continue
            choices.append(dict(id=label, direction=direction, group=group, winner=best, opponent=opponent,
                                screen_lead=float(margin.mean()),screen_vs_model=float(baseline.mean())))
        selected.extend(sorted(choices,key=lambda row:(-row["screen_lead"],row["id"]))[:2])
    return selected


def confirm(seed,engine,model,bank,catalog,manifest,archive,selected,digest):
    full={m["id"]:m for m in manifest["items"]}
    data=[]
    for n,d in enumerate(selected):
        arms=list(dict.fromkeys((d["winner"],d["opponent"],"hold-model")))
        cases=list(product([full[d["id"]]],CONFIRM,arms))
        want=dict(protocol_sha256=digest,seed=seed,decision=d,rows=len(cases))
        path=OUT/"raw"/f"confirm-{seed}-{n:02d}.json.gz"
        data.extend(replay_shard(path,want,lambda:terminal_routes(engine,model,bank,catalog,archive,cases)))
        print(seed,"confirm",n+1,len(selected),d["direction"],flush=True)
    return data


def run(mode):
    torch.set_num_threads(2)
    engine,bank,catalog,policies,digest=items_and_bank()
    for seed in MODELS:
        model=c.load_policy(policies[seed][0],"cuda")
        meta,archive=capture(seed,engine,model,bank,catalog,digest)
        print(seed,"roots",len(meta["items"]),"eligible",meta["eligible"],flush=True)
        if mode=="smoke":
            screen(seed,engine,model,bank,catalog,meta,archive,digest,smoke=True)
        else:
            data=screen(seed,engine,model,bank,catalog,meta,archive,digest)
            table=index_pairs(data)
            selected=select_for_confirmation(table,meta)
            store.freeze(OUT/f"confirm-plan-{seed}.json",dict(protocol_sha256=digest,candidates=selected))
            confirm(seed,engine,model,bank,catalog,meta,archive,selected,digest)
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("smoke","run"))
    run(cli.parse_args().mode)
