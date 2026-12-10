"""Build a train-only bank of ordinary native decisions around focused operations."""
import argparse
from collections import Counter
from pathlib import Path

import evaluate_post_triple37 as post


routes, c, L, np, fnd = post.routes, post.c, post.L, post.np, post.fnd
recruit = post.recruit
OUT = post.OUT.parent.parent / "focused-operations-ab-v1" / "root-bank"
STARTS = {19001: 2_100_000_000, 29003: 2_101_000_000}
TRACKS = {"upgrade_early":80, "upgrade_deep":72, "triple":152, "transition":80}
FAMILY = dict(upgrade_early="post_upgrade", upgrade_deep="post_upgrade", triple="post_triple", transition="protected_transition")
QUOTAS = {"upgrade_early":32, "upgrade_deep":32, "triple":56, "transition":56}


def key(*tokens):
    return fnd.keyed("focused-operations-root-bank-v1",*tokens)


def stat(f):
    turn, tier, gold, price, health, armor = (recruit._int(f[i], scale) for i,scale in (
        (0,20),(10,6),(7,10),(11,10),(5,40),(6,20)))
    active = bool(f[L.F["pending"][0]])
    return turn,tier,gold,price,health+armor,active


def player_at(env,lane):
    return c.orjson.loads(env.save(lane))["game"]["players"][0]


def owned(player):
    return [*player["board"],*(h["item"]["Minion"] for h in player["hand"] if "Minion" in h["item"])]


def visible_buys(f,cards,mask,catalog,player=None):
    shop, rows = recruit._cards(cards,"shop"), recruit._rows(f,"shop")
    gold = recruit._int(f[7],10)
    result = []
    for i, card_ in enumerate(shop):
        card = int(card_)
        if not card or not rows[i,1] or not mask[L.A_BUY+i]:
            continue
        cost = recruit._int(rows[i,2],5)
        if cost<0 or cost>gold:
            continue
        entry = dict(action=L.A_BUY+i, card=catalog.cards[card]["id"], card_key=card,
                     printed_tier=catalog.cards[card]["tier"], shown_cost=cost)
        if player is not None:
            native = player["shop"][i]
            minion = native["item"].get("Minion")
            if minion is None or minion["card"]+1!=card:
                raise ValueError("Native minion and visible shop slot disagree")
            entry.update(shop_sid=native["sid"], shop_eid=minion["eid"], golden=minion["golden"])
        result.append(entry)
    return result


def upgrade_context(f,cards,mask,player,catalog,receipt):
    t, tier, gold, _, life, ordinary = stat(f)
    if (not receipt or not ordinary or not 3<=t<=8 or life<18 or tier!=receipt["to_tier"]
            or not receipt["turn"]<=t<=receipt["turn"]+1 or player["ended_turn"] or not mask[L.A_END]):
        return None
    buys = [x for x in visible_buys(f,cards,mask,catalog,player) if x["printed_tier"]>=tier]
    if not buys:
        return None
    return dict(upgrade=receipt, options=buys, passed_turn=t>receipt["turn"],
                legal_alternative_end=int(L.A_END), prechoice_open=True)


def triple_context(f,cards,mask,player,catalog,receipt):
    t, _, _, _, life, ordinary = stat(f)
    if not receipt or not ordinary or not 4<=t<=8 or t!=receipt["buy_turn"] or life<18 or not mask[L.A_END]:
        return None
    page = player.get("hand_page",0)*L.N_HAND
    held = player["hand"][page:page+L.N_HAND]
    slot = next((i for i, h in enumerate(held) if h["item"].get("Minion",{}).get("eid")==receipt["golden_eid"]),None)
    if slot is None:
        return None
    first = L.A_PLAY + slot*L.N_POS
    play = [int(a) for a in first+np.flatnonzero(mask[first:first+L.N_POS])]
    sell = [int(a) for a in L.A_SELL+np.flatnonzero(mask[L.A_SELL:L.A_ACTIVATE])]
    if not play and not (len(player["board"])==L.N_BOARD and sell):
        return None
    buys = visible_buys(f,cards,mask,catalog,player)
    return dict(triple=receipt, golden_hand_hid=held[slot]["hid"], legal_golden_play=play, legal_recovery_sales=sell,
                legal_buy_options=buys, legal_alternative_end=int(L.A_END), prechoice_open=True)


def transition_context(f,cards,mask,catalog):
    t,tier,gold,price,life,ordinary = stat(f)
    board = recruit._cards(cards,"board")
    if (not ordinary or tier!=1 or not 4<=t<=8 or life<22 or np.count_nonzero(board)<4
            or not mask[L.A_UPGRADE] or not mask[L.A_END]):
        return None
    rows = recruit._rows(f,"board")
    power = sum(recruit._int(rows[i,1],10)+recruit._int(rows[i,2],10) for i,k in enumerate(board) if k)
    if power<5*t:
        return None
    purchases = visible_buys(f,cards,mask,catalog)
    plays = []
    if np.count_nonzero(board)<L.N_BOARD:
        for i, h in enumerate(recruit._rows(f,"hand")):
            if h[1]:
                start = L.A_PLAY+i*L.N_POS
                plays.extend(int(a) for a in start+np.flatnonzero(mask[start:start+L.N_POS]))
    has_meaningful_buy = any(opt["shown_cost"]>0 for opt in purchases)
    if not has_meaningful_buy and not plays:
        return None
    remaining = gold-price
    buy_blocked = any(x["shown_cost"]>remaining for x in purchases)
    group = "free" if price==0 else "paid_competes" if buy_blocked else "paid_reserve"
    return dict(group=group, price=price, remaining_gold=remaining, board_power=power,
                spend_options=purchases, play_options=plays, upgrade_action=int(L.A_UPGRADE), prechoice_open=True)


def triple_setup(f,cards,mask,catalog,env,lane):
    t, _, _, _, life, ordinary = stat(f)
    if not ordinary or not 4<=t<=8 or life<18:
        return None
    copied = Counter(int(k) for z in ("board","hand") for k in recruit._cards(cards,z) if k)
    choices = [x for x in visible_buys(f,cards,mask,catalog) if copied[x["card_key"]]==2]
    if not choices:
        return None
    p = player_at(env,lane)
    if p["actions_this_turn"]>26:
        return None
    for x in choices:
        i = x["action"] - L.A_BUY
        own = [m for m in owned(p) if m["card"]==x["card_key"]-1 and not m["golden"]]
        ns = p["shop"][i]
        m = ns["item"].get("Minion")
        golden_id = catalog.cards[x["card_key"]]["golden_id"]
        if not m or m["card"]+1!=x["card_key"] or m["golden"] or len(own)!=2 or not golden_id:
            continue
        native_golden = catalog.by_id[golden_id]["cid"]
        before = [n["eid"] for n in owned(p) if n["card"]==native_golden and n["golden"]]
        return dict(x,buy_turn=t,buy_tier=p["tier"],bought_shop_sid=ns["sid"],bought_minion_eid=m["eid"],
                    owned_two_eids=[n["eid"] for n in own],golden_cid=native_golden,golden_card=golden_id,
                    previous_goldens=before)
    return None


def validate_triple(p, setup):
    goldens = [m["eid"] for m in owned(p) if m["card"]==setup["golden_cid"] and m["golden"]
               and m["eid"] not in setup["previous_goldens"]]
    if len(goldens)!=1 or any(slot["sid"]==setup["bought_shop_sid"] for slot in p["shop"]):
        return None
    return dict(setup,golden_eid=goldens[0],native_creation_verified=True)


def upgrade_prefix(track, f, cards, mask, player):
    t,tier,gold,price,life,ordinary = stat(f)
    n_board = np.count_nonzero(recruit._cards(cards,"board"))
    if not ordinary or not mask[L.A_UPGRADE] or price<=0 or player["actions_this_turn"]>24:
        return False
    if t==2 and tier==1 and player["actions_this_turn"]==0 and gold==price:
        return not any(s["frozen"] for s in player["shop"])
    return track=="upgrade_deep" and 4<=t<=7 and 2<=tier<=3 and life>=20 and n_board>=3 and gold-price>=2


def record_root(env, lane, seed, track, native_seed, f, cards, mask, native_mask, catalog, context, filt, seats, producer):
    if not mask.any() or not native_mask[mask].all() or not f[L.F["pending"][0]]:
        raise ValueError("Focused root must be an ordinary free learner decision with native support")
    turn = recruit._int(f[0],20)
    ident = f"focused.{seed}.{lane:03d}.{track}.t{turn}"
    snapshot, state_sha = fnd.snapshot_payload(env,lane,filt,seats)
    item = dict(id=ident, native_seed=native_seed, seed=seed, hall=lane, family=FAMILY[track], track=track,
                root=fnd.visible(f,cards,catalog,mask), context=context, producer_actions=producer,
                state_sha256=state_sha, feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
                effective_mask_sha256=c.array_sha(mask), native_mask_sha256=c.array_sha(native_mask))
    return item,snapshot


def production_action(env,lane,track,f,cards,mask,catalog,raw,local):
    t,tier,gold,price,_,ordinary = stat(f)
    command = raw
    context = None
    if track=="transition":
        context = transition_context(f,cards,mask,catalog)
        if context is not None:
            p = player_at(env,lane)
            if p["actions_this_turn"]<=24:
                context["spend_options"] = visible_buys(f,cards,mask,catalog,p)
                return command,context
        return command,None
    if track=="triple":
        if local["pending"]:
            p = player_at(env,lane)
            local["triple"] = validate_triple(p,local["pending"])
            local["pending"] = None
            local["audit"]["verified_triples"] += int(local["triple"] is not None)
        if local["triple"]:
            p = player_at(env,lane)
            context = triple_context(f,cards,mask,p,catalog,local["triple"])
        if not local["triple_attempted"]:
            candidate = triple_setup(f,cards,mask,catalog,env,lane)
            if candidate is not None:
                local.update(pending=candidate,triple_attempted=True)
                local["audit"]["third_copy_purchases"] += 1
                local["ledger"].append(dict(turn=t,action=candidate["action"],kind="verified_visible_third_copy_setup"))
                command = candidate["action"]
        return command,context

    pending = local["pending"]
    p = None
    if pending:
        p = player_at(env,lane)
        if p["tier"]!=pending["from_tier"]+1:
            raise ValueError("Native paid Upgrade did not increase exactly one tier")
        local["upgrade"] = dict(pending,to_tier=p["tier"],observed_gold_after=p["gold"],native_tier_change_verified=True)
        local["pending"] = None
        local["audit"]["verified_paid_upgrades"] += 1
    min_tier = 2 if track=="upgrade_early" else 3
    if ordinary and tier>=min_tier and local["upgrade"]:
        p = p if p is not None else player_at(env,lane)
        context = upgrade_context(f,cards,mask,p,catalog,local["upgrade"])
        if context is not None:
            return command,context
    if track=="upgrade_deep":
        bot = int(env.game(lane).bot_action(0))
        if mask[bot]:
            command = bot
    if ordinary and mask[L.A_UPGRADE] and price>0 and tier<4:
        p = p if p is not None else player_at(env,lane)
        if upgrade_prefix(track,f,cards,mask,p):
            command = int(L.A_UPGRADE)
    directed_close = (ordinary and t==2 and tier==2 and gold==0 and mask[L.A_END] and local["upgrade"]
            and local["upgrade"]["turn"]==2 and (p if p is not None else player_at(env,lane))["actions_this_turn"]==1)
    if directed_close:
        command = int(L.A_END)
    directed_refresh = (ordinary and track=="upgrade_deep" and tier>=3 and local["upgrade"] and t<=local["upgrade"]["turn"]+1
            and mask[L.A_REFRESH] and gold>=4 and t not in local["refreshes"]
            and command!=L.A_UPGRADE)
    if directed_refresh:
        command = int(L.A_REFRESH)
        local["refreshes"].add(t)
    if command==L.A_UPGRADE and price>0:
        p = p if p is not None else player_at(env,lane)
        local["pending"] = dict(turn=t,from_tier=tier,shown_upgrade_cost=price,gold_before=gold,
                                actions_before=p["actions_this_turn"],action=int(L.A_UPGRADE))
        local["ledger"].append(dict(turn=t,action=int(command),kind="paid_native_upgrade_setup",raw=raw))
    elif directed_close or directed_refresh:
        local["ledger"].append(dict(turn=t,action=int(command),kind="next_shop_setup",raw=raw))
    return command,None


def capture(seed,engine,model,bank,catalog,*,start,tracks=None,infer=None):
    series = TRACKS if tracks is None else tracks
    if set(series)!=set(TRACKS) or any(type(n) is not int or n<=0 for n in series.values()):
        raise ValueError("Capture needs positive independent lanes for the four producer tracks")
    lanes = [track for track in TRACKS for _ in range(series[track])]
    count = len(lanes)
    inference = c.policy_scores if infer is None else infer
    env = fnd.env_at(engine,count,start)
    seats = c.MappedSeats(env,bank,list(range(count)),[start]*count)
    filt = c.action_filter(model,env.n_slots)
    native_seeds = []
    for lane in range(count):
        raw = c.orjson.loads(env.save(lane))
        if raw["index"]!=0 or any(p["previous_warband"] for p in raw["game"]["players"]):
            raise ValueError("Focused sources must be independent normal first lobbies")
        native_seeds.append(raw["game"]["seed"])
    if set(native_seeds) != c.direct.audit.episode_seeds(start,count,count):
        raise ValueError("Capture native seeds do not follow the declared schedule")
    ledgers = [dict(pending=None,upgrade=None,triple=None,triple_attempted=False,refreshes=set(),ledger=[],audit=Counter())
               for _ in lanes]
    live = np.ones(count,bool)
    items,states,spares = [],{},{}
    transition_groups = ("paid_competes","paid_reserve","free")
    for _ in range(2500):
        obs,own,actions = c.observation(env,seats,live)
        masks,scores = inference(model,obs,own,filt)
        for j,slot in enumerate(own):
            lane = int(slot)//c.WIDTH
            track = lanes[lane]
            f,cards,native_mask = (obs[k][slot] for k in ("features","cards","action_mask"))
            turn = recruit._int(f[0],20)
            if turn>8 or (track=="upgrade_early" and turn>4):
                live[lane] = False
                continue
            mask = masks[j]
            action,context = production_action(env,lane,track,f,cards,mask,catalog,int(scores[j].argmax()),ledgers[lane])
            fallback = context is not None and track=="transition" and context["group"]!=transition_groups[lane%len(transition_groups)]
            if context is not None and not (fallback and lane in spares):
                item,snapshot = record_root(env,lane,seed,track,native_seeds[lane],f,cards,mask,native_mask,catalog,context,
                                            filt,seats,list(ledgers[lane]["ledger"]))
                if fallback:
                    spares[lane] = item,snapshot
                else:
                    spares.pop(lane,None)
                    items.append(item)
                    states[item["id"]] = snapshot
                    live[lane] = False
                    continue
            if not mask[action] or not native_mask[action]:
                raise ValueError("Focused producer left the actual legal support")
            actions[slot] = action
        if not live.any():
            break
        active = own[live[own//c.WIDTH]]
        actions[~np.repeat(live,c.WIDTH)] = 0
        filt.record(active,actions[active])
        c.step(env,live,actions,obs)
    else:
        raise ValueError("Focused capture did not leave its bounded recruitment window")
    for item,snapshot in spares.values():
        items.append(item)
        states[item["id"]] = snapshot
    availability = Counter(item["track"] for item in items)
    attempts = {track:dict(sum((x["audit"] for k,x in zip(lanes,ledgers,strict=True) if track==k),Counter())) for track in TRACKS}
    return dict(items=items,states=states,availability=dict(availability),all_native_seeds=native_seeds,attempts=attempts)


def select(items):
    output = []
    for track,quota in QUOTAS.items():
        cells = {}
        for m in items:
            if m["track"]!=track:
                continue
            context = m["context"]
            group = (context["group"] if track=="transition" else
                     "play_open" if track=="triple" and context["legal_golden_play"] else
                     "board_full" if track=="triple" else str(m["root"]["tier"]))
            cells.setdefault((group,m["root"]["turn"]),[]).append(m)
        for members in cells.values():
            members.sort(key=lambda x:key("select",x["id"]),reverse=True)
        chosen = []
        while len(chosen)<quota and any(cells.values()):
            for stratum in sorted(cells):
                if cells[stratum] and len(chosen)<quota:
                    chosen.append(cells[stratum].pop())
        output.extend(chosen)
    return output


def verify_restore(engine,model,bank,items,states):
    for i in range(0,len(items),48):
        chosen = items[i:i+48]
        env = fnd.env_at(engine,len(chosen),2_103_000_000)
        seals = [fnd.fork.rerandomized_data(states[m["id"]],m,0) for m in chosen]
        seats = c.MappedSeats(env,bank,[s["logical_hall"] for s in seals],[s["sampler_seed"] for s in seals])
        filt = c.action_filter(model,env.n_slots)
        for lane,seal in enumerate(seals):
            fnd.fork.install(env,lane,seal,seats,filt)
        obs = env.observe()
        own = c.WIDTH*np.arange(len(seals))
        features,cards,native = (obs[k][own] for k in ("features","cards","action_mask"))
        masks = filt.apply(features,native,own)
        for j,m in enumerate(chosen):
            hashes = [c.array_sha(x) for x in (features[j],cards[j],native[j],masks[j])]
            expected = [m[k] for k in ("feature_sha256","cards_sha256","native_mask_sha256","effective_mask_sha256")]
            if hashes!=expected or not obs["ready"][own[j]]:
                raise ValueError(f"Focused learner root's exact restored observation differs: {m['id']}")


def protocol(reference):
    base = post.OUT.parent
    proofs = (
        base/"firestone-human-routes-v1/human/reconstruction-v2/summary.json",
        base/"firestone-human-routes-v1/evaluation-direct-end/confirm/evidence.json",
        post.OUT/"evidence.json",
        base/"upgrade-stabilizer-route-v1/run-evidence.json",
    )
    spec = dict(
        schema_version=1,role="train",build=reference["build"],native=reference["native"],weights=reference["weights"],
        train_bank=reference["replay_banks"]["warmstart"],start_bases=STARTS,producer_tracks=TRACKS,quotas_per_seed=QUOTAS,
        source_sha256={Path(p).name:routes.store.FINGERPRINT(Path(p)) for p in (__file__,post.__file__,c.__file__,fnd.__file__)},
        mechanism_evidence_sha256={str(p.relative_to(base)):routes.store.FINGERPRINT(p) for p in proofs},
        preoutcome_selection="Normal first-episode simulator starts with the pinned 185 train replay opponents, "
                           "separate exact native lobbies and one root per lobby. Stop on eligibility, never rank by placement, "
                           "combat outcomes or realized future. Deterministic round robin by track, context subtype and turn, "
                           "with seed-keyed order inside cells. Sparse cells stay sparse.",
        post_upgrade="Early producer plays witnessed paid ordinary Tier 1→2 Upgrade on Turn 2 and only uses direct close "
                     "when Gold is exhausted. Deep producer follows legal native bot operations, allowing paid ordinary upgrade "
                     "when supported and one explicitly recorded affordable setup refresh on the turn of upgrade or next. "
                     "Capture only ordinary decision on Turns 3–8 within one turn of a verified paid tier increase, with "
                     "active current shop options for a real legally affordable minion of printed tier at least the new tier. "
                     "The next actor action is free, no End or purchase forced in the bank.",
        post_triple="Freeze original greedy until a legal ordinary purchase of a visible genuine third copy. Verify two "
                    "native owned non-goldens, exact ShopSlot SID and minion EID, and exact new golden EID after acquisition. "
                    "Capture same-turn ordinary free recovery with exact held golden visible and legal play or a sale if full. "
                    "No forced choices or reward prompts saved.",
        protected_transition="Frozen raw ordinary Tier 1 T4–8 before choice with legal Upgrade, combined life≥22, "
                             "at least four bodies and total visible attack+health≥5 times turn. Require a legal ordinary "
                             "positive price buy or fieldable minion and legal End. Deterministically rotate a preferred "
                             "free, paid-and-competes, or paid-with-reserve cell per lobby. Keep first fallback candidate "
                             "if no preferred context was observed. No forced setup for this track.",
        scope="Replays are only opponents and context evidence. No reconstruction injection, development exam bank, "
              "sealed Firestone access, or captured producer actions supplied as PPO demonstrations.",
    )
    file = OUT/"protocol.json"
    routes.store.freeze(file,spec)
    return spec,routes.store.FINGERPRINT(file)


def existing_train_roots():
    base = post.OUT.parent
    previous = post.previous_selected_seeds()
    folders = (post.OUT,base/"post-upgrade-buy-v1",base/"upgrade-stabilizer-route-v1",
               base/"firestone-human-routes-v1/evaluation",base/"firestone-human-routes-v1/evaluation-direct-end")
    for d in folders:
        for path in d.rglob("roots-*.json"):
            old = routes.read(path)
            previous.update(old.get("initial_native_seeds",old.get("all_native_seeds",[])))
            previous.update(item["native_seed"] for item in old["items"])
    return previous


def smoke():
    from evaluate_firestone_human_route37 import cpu_scores

    routes.torch.set_num_threads(2)
    engine,bank,catalog,paths,_ = post.inputs()
    seed = 19001
    model = c.load_policy(paths[seed][0],"cpu")
    small = dict(upgrade_early=4,upgrade_deep=4,triple=8,transition=4)
    batch = capture(seed,engine,model,bank,catalog,start=2_102_000_000,tracks=small,infer=cpu_scores)
    if not batch["items"]:
        raise ValueError("CPU smoke did not find an ordinary native decision")
    verify_restore(engine,model,bank,batch["items"],batch["states"])
    print(f"CPU native generation and restoration passed: {batch['availability']}",flush=True)


def run(mode):
    if mode=="smoke":
        smoke()
        return
    routes.torch.set_num_threads(2)
    engine,bank,catalog,paths,reference = post.inputs()
    spec,digest = protocol(reference)
    if mode=="prepare":
        print(f"Protocol frozen {digest}",flush=True)
        return
    items,states,groups,seen = [],{},{},existing_train_roots()
    all_ids = []
    for seed,start in STARTS.items():
        model = c.load_policy(paths[seed][0],"cuda")
        batch = capture(seed,engine,model,bank,catalog,start=start)
        natives = set(batch["all_native_seeds"])
        if natives & seen:
            raise ValueError("Focused bank capture overlaps an existing source or another focused producer")
        near = select(batch["items"])
        archive = {m["id"]:batch["states"][m["id"]] for m in near}
        verify_restore(engine,model,bank,near,archive)
        seen.update(natives)
        all_ids.extend(sorted(natives))
        items.extend(near)
        states.update(archive)
        groups[str(seed)] = dict(availability=batch["availability"],attempts=batch["attempts"],selected=dict(Counter(m["track"] for m in near)))
        print(f"{seed}: selected {len(near)} from {batch['availability']}; restored every archived input",flush=True)
        del model
    families = Counter(m["family"] for m in items)
    if len({m["native_seed"] for m in items})!=len(items) or set(states)!={m["id"] for m in items}:
        raise ValueError("Focused bank has duplicate or incomplete native states")
    archive = OUT/"states.json.gz"
    named = {family:families[family] for family in sorted(set(FAMILY.values()))}
    provenance = {"families":named,"by_seed":groups,"turns":dict(Counter(m["root"]["turn"] for m in items)),
                 "tiers":dict(Counter(m["root"]["tier"] for m in items)),
                 "transition_subtypes":dict(Counter(m["context"]["group"] for m in items if m["family"]=="protected_transition"))}
    routes.store.freeze(OUT/"manifest.json",dict(
        schema_version=1,role="train",build=spec["build"],native=spec["native"],weights=spec["weights"],train_bank=spec["train_bank"],
        protocol_sha256=digest,archive_sha256=c.gzip_write(archive,states),all_native_seeds=all_ids,coverage=provenance,items=items))
    print(f"Focused root bank complete: {len(items)} unique roots, {named}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","prepare","run"))
    run(parser.parse_args().mode)
