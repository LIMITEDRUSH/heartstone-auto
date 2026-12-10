"""Generate disjoint 37.2 exam and warm-start banks, then evaluate frozen policies."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import test_recruit_plans37 as old


c, fork, recruit, L = old.capture, old.fork, old.recruit, old.L
np, torch, json, orjson, store = c.np, c.torch, c.json, c.orjson, c.storage
OUT = c.direct.REPORT.parent / "operations-foundation"
FAMILIES = ("tempo", "transition", "engine2", "engine3", "engine4")
QUOTAS = {"exam": (12, 12, 4, 4, 4), "warmstart": (18, 18, 8, 8, 8)}
PRODUCERS = ("19001", "29003", "native", "measured", "patient")
FULL_TIER_TWO = {"exam": 2, "warmstart": 3}
STARTS = {"exam": 1_824_000_000, "warmstart": 1_836_000_000}
LANES = 64
FUTURES = range(4)
ARMS = ("model", "tempo", "growth")
BLOCK = 4


def read(path):
    return c.direct.audit.read(path)


def keyed(*tokens):
    key = "/".join(map(str, ("ops-foundation-37.2-v1", *tokens))).encode()
    return int.from_bytes(c.hashlib.blake2b(key, digest_size=8).digest(), "little")


def banks(engine):
    historical = read(c.direct.PROTOCOL)
    if (engine.game_version(), engine.build_info()["source_hash"]) != (historical["build"], historical["native"]):
        raise ValueError("Simulator differs from the frozen original curriculum")
    root = c.direct.pilot.DATA
    release = read(c.direct.pilot.RELEASE)
    roles_path = root / "roles.json"
    store.old.expect_sha(roles_path, release["roles_sha256"])
    files = read(roles_path)["files"]
    groups_by_source = {r["source_game"]: r["recorder_group"] for r in files if r["source_game"] and r["recorder_group"]}
    validation = c.direct.pilot.validation_bank(engine, historical)
    train_path = root / "banks/train.json"
    train_release = release["roles"]["train"]
    store.old.expect_sha(train_path, train_release["sha256"])
    raw_train, raw_validation = read(train_path), read(root / "banks/validation.json")
    source_a, source_b = set(raw_train["source_games"]), set(raw_validation["source_games"])
    accounts_a, accounts_b = ({groups_by_source[x] for x in src} for src in (source_a, source_b))
    if (raw_train["role"] != "train" or raw_validation["role"] != "validation"
            or source_a & source_b or accounts_a & accounts_b):
        raise ValueError("Training and exam role/source/recorder split failed")
    catalog = orjson.loads(engine.catalog_json())
    warm, info = c.direct.exam.diag.load_exam(train_path, catalog)
    if info["rejected"] or info["unique_boards"] != len(raw_train["rows"]):
        raise ValueError("Training board bank did not read back")
    meta = {
        "exam": dict(bank_sha256=historical["fields"]["validation"]["bank_sha256"],
                     source_games=len(source_b), recorders=len(accounts_b), boards=len(raw_validation["rows"])),
        "warmstart": dict(bank_sha256=train_release["sha256"], source_games=len(source_a),
                          recorders=len(accounts_a), boards=len(raw_train["rows"])),
    }
    return {"exam": validation, "warmstart": warm}, meta, recruit.RecruitCatalog(catalog)


def protocol(inputs, engine):
    checkpoints = {str(s): c.direct.get_weight("original", s, old.BUDGET)[1] for s in c.MODELS}
    dependencies = (Path(__file__), Path(c.__file__), Path(fork.__file__), Path(recruit.__file__),
                    Path(old.__file__), Path(c.direct.__file__), Path(c.direct.pilot.__file__))
    result = dict(build=engine.game_version(), native=engine.build_info()["source_hash"], cumulative_ppo=old.BUDGET,
                  weights=checkpoints, rules=store.old.full_rules(), replay_banks=inputs, capture_lanes=LANES,
                  starts=STARTS, item_quotas={k: dict(zip(FAMILIES, v, strict=True)) for k, v in QUOTAS.items()},
                  sources=list(PRODUCERS), full_tier_two_quota=FULL_TIER_TWO,
                  selection="Pre-outcome. First eligible source decision per family/board-fullness, "
                  "choose one item per native lobby. Balance by deterministic producer rotation per family. "
                  "For the two learned producers, use only tempo and transition. For native producers, use only "
                  "engine cases. Exam T4-9. Warm-start T5-9.",
                  groups={"tempo": "Tier 1, visible affordable tempo candidate becomes unaffordable after a paid upgrade.",
                          "transition": "Tier 1, T6–8, free upgrade, at least 24 health plus armor, at least "
                          "four units, at least four gold, and legal refresh and alternate action.",
                          "engine": "Tier 2/3/4, compatible tier-2+ card already buyable with board space or a "
                          "legal sale that preserves its supporting context, or "
                          "playable from hand, with a distinct visible tempo action."},
                  engine_tag="Curated recurring effects and conservative text checks for catalog growth effects "
                  "with compatible board context. Human-readable cues are candidates rather than verified optimal actions.",
                  references="Tempo first action vs growth first action, two recruitment turns controlled, then "
                  "resume the same frozen policy used by the model arm. Growth upgrades from tier one; on higher "
                  "tiers it attempts to acquire/play the visible growth card. Tempo preserves current tier for that window.",
                  eligibility_scope="Native mask and checkpoint filter. Root observations copied without future RNG, "
                  "hidden opponent information or candidate outcomes in public samples.",
                  paired_futures=list(FUTURES), conditional_labels="Provisional label only when reference plans' "
                  "means differ by at least 0.5 placement independently under both frozen continuations, and the "
                  "better plan wins at least 3 of 4 paired futures under each. Otherwise unresolved.",
                  warmstart_validation="Restore every item once per checkpoint, reproduce pre-action observation "
                  "and filtered mask, and reach a native terminal with no illegal or rejected actions. Verify one "
                  "duplicate per family and weight on a second restoration.",
                  source_sha256={p.name: store.FINGERPRINT(p) for p in dependencies})
    store.freeze(OUT / "protocol.json", result)
    return result, store.FINGERPRINT(OUT / "protocol.json")


def qualifying_engine(catalog, key, board):
    card = catalog.cards[int(key)]
    others = [catalog.cards[int(k)] for k in board if k]
    if card["tier"] < 2 or card["kind"] != "minion" or not others:
        return False
    if old.card_plan(catalog, key, board):
        return True
    if not catalog.growth[int(key)]:
        return False
    text = card["text"].lower()
    races = set(card["races"])
    tribe_support = any(races.intersection(unit["races"]) for unit in others)
    return ("end of your turn" in text or "start of your turn" in text
            or "rally" in text and any("rally" in unit["text"].lower() for unit in others)
            or bool(races) and tribe_support)


def clear_slot(f, cards, mask, catalog, target):
    board, features = recruit._cards(cards, "board"), recruit._rows(f, "board")
    options = [(float(recruit._minion_score(row,key,catalog,np.delete(board,j))),L.A_SELL+j)
               for j,(key,row) in enumerate(zip(board,features,strict=True))
               if key and mask[L.A_SELL+j] and qualifying_engine(catalog,target,np.delete(board,j))]
    return min(options)[1] if options else None


def engine_options(f, cards, mask, catalog, allow_full=False):
    board = recruit._cards(cards, "board")
    full = np.count_nonzero(board) == L.N_BOARD
    if full and not allow_full:
        return []
    found = []
    zones = ("shop",) if full else ("hand", "shop")
    for zone in zones:
        for j, (key, item) in enumerate(zip(recruit._cards(cards, zone), recruit._rows(f, zone), strict=True)):
            if not key or not item[1] or not qualifying_engine(catalog, key, board):
                continue
            if zone == "hand":
                base = L.A_PLAY + j*L.N_POS
                legal = np.flatnonzero(mask[base:base+L.N_POS])
                if not len(legal):
                    continue
                action = int(base+legal[-1])
            else:
                action = L.A_BUY + j
                if not mask[action]:
                    continue
                if full and clear_slot(f,cards,mask,catalog,key) is None:
                    continue
            card = catalog.cards[int(key)]
            found.append(dict(action=action, card=card["id"], source=zone, tier=card["tier"], reason=card["text"]))
    return found


def identify(f, cards, mask, catalog, bank_kind, producer):
    turn, tier = recruit._int(f[0], 20), recruit._int(f[10], 6)
    if not (4 <= turn <= 9 and (bank_kind == "exam" or turn >= 5) and f[L.F["pending"][0]]):
        return None
    learned = producer in ("19001", "29003")
    if learned != (tier == 1):
        return None
    if learned and not mask[L.A_UPGRADE]:
        return None
    shop, weak, units = old.action_context(f, cards, mask, catalog)
    stay, offer = old.best_tempo(shop, weak, units)
    gold, price = recruit._int(f[7], 10), recruit._int(f[11], 10)
    life = recruit._int(f[5], 40) + recruit._int(f[6], 20)
    if learned:
        if turn <= 5 and price > 0 and offer and gold-price < offer["price"]:
            return "tempo", stay, L.A_UPGRADE, offer, None
        if 6 <= turn <= 8 and price == 0 and life >= 24 and gold >= 4 and units >= 4 and mask[L.A_REFRESH]:
            alternate = stay if stay is not None else L.A_END
            if mask[alternate]:
                return "transition", alternate, L.A_UPGRADE, offer, None
        return None
    if tier not in (2, 3, 4):
        return None
    for option in engine_options(f, cards, mask, catalog, allow_full=True):
        if stay is None or stay == option["action"]:
            # Require a separate currently affordable, substantive tempo choice.
            alternate, alternative = old.best_tempo([x for x in shop if x["action"] != option["action"]], weak, units)
        else:
            alternate, alternative = stay, offer
        if alternate is None and units == L.N_BOARD:
            # A different buy still provides a concrete spending alternative on a full board.
            other = max((x for x in shop if x["action"] != option["action"]),
                        key=lambda x:(x["value"],-x["action"]), default=None)
            if other is not None:
                alternate, alternative = other["action"], other
        if alternate is not None and alternate != option["action"]:
            return f"engine{tier}", alternate, option["action"], alternative, option
    return None


def env_at(engine, count, seed):
    return engine.BatchEnv(count, seed=seed, controlled=tuple(range(8)), config=store.old.full_rules(), threads=6)


def snapshot_payload(env, hall, filt, seats):
    snapshot = c.seal_lane(env, hall, filt, seats)
    identifier = c.lane_hash(snapshot)
    snapshot["sampler_rng_json"] = json.dumps(snapshot.pop("sampler_rng"), sort_keys=True)
    return snapshot, identifier


def visible(f, cards, catalog, mask):
    data = recruit.visible_snapshot(f, cards, catalog)
    for zone in ("shop", "hand"):
        rows = []
        for i, (key, item) in enumerate(zip(recruit._cards(cards, zone), recruit._rows(f, zone), strict=True)):
            if not key:
                continue
            card = catalog.cards[int(key)]
            payload = dict(slot=i, card=card["id"], title=card["name"], minion=bool(item[1]),
                           tier=card["tier"], text=card["text"])
            if zone == "shop":
                payload["cost"] = recruit._int(item[2], 5)
                payload["can_buy"] = bool(mask[L.A_BUY+i])
            if item[1]:
                payload.update(atk=recruit._int(item[10], 10), hp=recruit._int(item[11], 10))
            rows.append(payload)
        data[zone] = rows
    for unit in data["board"]:
        card = catalog.by_id[unit["card"]]
        unit["title"] = card["name"]
        unit["text"] = card["text"]
    return data


def generate(batch_kind, producer, engine, bank, catalog, model):
    start = STARTS[batch_kind] + PRODUCERS.index(producer)*100_000
    env = env_at(engine, LANES, start)
    seats = c.MappedSeats(env, bank, list(range(LANES)), [start]*LANES)
    filt = c.action_filter(model, env.n_slots)
    active = np.ones(LANES, bool)
    latest = np.zeros(LANES,int)
    native_lobbies = []
    for i in range(LANES):
        raw = env.save(i)
        native = orjson.loads(raw)
        if native["index"] != 0 or any(p["previous_warband"] for p in native["game"]["players"]):
            raise ValueError("Generation must use fresh native episodes")
        native_lobbies.append((native["game"]["seed"], c.sha(raw.encode())))
    found = {}
    for _ in range(4000):
        obs, slots, actions = c.observation(env, seats, active)
        if producer in ("19001", "29003"):
            masks, logits = c.policy_scores(model, obs, slots, filt)
            picked = logits.argmax(1)
        else:
            masks = filt.apply(obs["features"][slots], obs["action_mask"][slots], slots)
            picked = np.array([env.game(int(i)//c.WIDTH).bot_action(0) for i in slots], dtype=np.int64)
        for j, slot in enumerate(slots):
            f, cards = obs["features"][slot], obs["cards"][slot]
            hall = int(slot)//c.WIDTH
            latest[hall] = recruit._int(f[0],20)
            if producer in ("measured","patient") and picked[j] == L.A_UPGRADE:
                t, tier = recruit._int(f[0], 20), recruit._int(f[10], 6)
                middle, late = (5,7) if producer == "measured" else (7,8)
                cap = 1 if t <= 3 else 2 if t <= middle else 3 if t <= late else 4
                if tier >= cap and masks[j,L.A_END]:
                    shop, weak, units = old.action_context(f, cards, masks[j], catalog)
                    tempo, _ = old.best_tempo(shop, weak, units)
                    picked[j] = L.A_END if tempo is None else tempo
            condition = identify(f, cards, masks[j], catalog, batch_kind, producer)
            full = bool(np.count_nonzero(recruit._cards(cards, "board")) == L.N_BOARD)
            if condition is None or (hall, condition[0], full) in found:
                continue
            group, tempo, grow, offer, target = condition
            if not masks[j,tempo] or not masks[j,grow] or tempo == grow:
                raise ValueError("Exam candidates must be different and legal")
            snap, sha = snapshot_payload(env, hall, filt, seats)
            if snap["native"]["game"]["seed"] != native_lobbies[hall][0]:
                raise ValueError("Snapshot changed its source identity")
            label = f"{batch_kind}.{producer}.{hall:02d}.{group}"
            item = dict(id=label, family=group, producer=producer, hall=hall, native_seed=native_lobbies[hall][0],
                        initial_sha256=native_lobbies[hall][1], state_sha256=sha,
                        feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
                        native_mask_sha256=c.array_sha(obs["action_mask"][slot]),
                        effective_mask_sha256=c.array_sha(masks[j]),
                        root=visible(f, cards, catalog, masks[j]), tempo_plan=old.action_detail(tempo, f,cards,catalog),
                        growth_plan=old.action_detail(grow, f,cards,catalog), tempo_offer=offer, growth_target=target)
            found[hall,group,full] = (item, snap)
        # Use the actual native bot action where it is legal but outside the learner's optional filters.
        actions[slots] = picked
        filt.record(slots, picked)
        c.step(env, active, actions, obs)
        if (latest[active] >= 10).all():
            break
    else:
        raise ValueError("Source generation did not exit by turn ten")
    return found


def stratified_selection(candidates, bank_kind):
    chosen, used, counts = [], set(), {}
    target = dict(zip(FAMILIES,QUOTAS[bank_kind],strict=True))
    full_count = FULL_TIER_TWO[bank_kind]
    tasks = [("engine2",full_count,True)] + [
        (group,n-full_count if group=="engine2" else n,False) for group,n in target.items()]
    for group, quota, require_full in tasks:
        by_producer = {p: sorted([x for x in candidates if x[0]["family"] == group and x[0]["producer"] == p],
                                 key=lambda x:keyed("selection", x[0]["id"])) for p in PRODUCERS}
        if require_full:
            by_producer = {p:[x for x in rows if x[0]["root"]["board_size"]==L.N_BOARD]
                           for p,rows in by_producer.items()}
        counts[group+("-full" if require_full else "")] = {p:len(rows) for p,rows in by_producer.items() if rows}
        picked = []
        while len(picked) < quota:
            for pool in by_producer.values():
                while pool and pool[0][0]["native_seed"] in used:
                    pool.pop(0)
                if pool and len(picked) < quota:
                    item, seal = pool.pop(0)
                    picked.append((item, seal))
                    used.add(item["native_seed"])
            if not any(by_producer.values()):
                break
        if len(picked) != quota:
            raise ValueError(f"{bank_kind} {group}: {len(picked)}/{quota}; eligible {counts[group]}")
        chosen.extend(picked)
    return dict((m["id"], snap) for m,snap in chosen), [m for m,_ in chosen], counts


def load_state_bank(kind, digest):
    meta = read(OUT / f"{kind}-manifest.json")
    path = OUT / f"{kind}-states.json.gz"
    if (digest, store.FINGERPRINT(path)) != (meta["protocol_sha256"], meta["archive_sha256"]):
        raise ValueError("Serialized state bank does not match the manifest")
    archive = c.read_gz(path)
    if set(archive) != {item["id"] for item in meta["items"]}:
        raise ValueError("Manifest and archive differ")
    return meta, archive


def build(engine, banks_by_kind, catalog, digest):
    models = {str(seed): c.load_policy(c.direct.get_weight("original",seed,old.BUDGET)[0], "cuda")
              for seed in c.MODELS}
    for kind, bank in banks_by_kind.items():
        manifest = OUT / f"{kind}-manifest.json"
        if manifest.exists():
            load_state_bank(kind, digest)
            continue
        pool = []
        for producer in PRODUCERS:
            found = generate(kind, producer, engine, bank, catalog, models.get(producer, models["19001"]))
            pool.extend(found.values())
            print(kind, producer, dict(Counter(group+("-full" if full else "")
                                               for _,group,full in found)), flush=True)
        archive, items, availability = stratified_selection(pool, kind)
        store.freeze(manifest, dict(protocol_sha256=digest, kind=kind, eligible=availability, items=items,
                         archive_sha256=c.gzip_write(OUT/f"{kind}-states.json.gz", archive)))
        print(f"{kind}: archived {len(items)} disjoint source lobbies", flush=True)
    del models
    torch.cuda.empty_cache()


def pair_state(archive, item, future):
    stored = fork.rerandomized_data(archive[item["id"]], item, 0)
    if future:
        native = dict(stored["native"])
        game = dict(native["game"])
        game["rng"] = {"s":[keyed(item["id"], future, "native",i) for i in range(4)]}
        native["game"] = game
        stored.update(native=native, sampler_seed=keyed(item["id"],future,"opponents"))
    return stored


def plan_action(item, arm, step, t, f, cards, mask, scores, catalog, refreshed):
    suggested = int(scores.argmax())
    if arm == "model" or t > item["root"]["turn"]+1:
        return suggested
    if not step:
        return item[f"{arm}_plan"]["index"]
    if not f[L.F["pending"][0]]:
        return suggested
    if suggested == L.A_UPGRADE:
        alternatives = scores.copy()
        alternatives[L.A_UPGRADE] = -np.inf
        suggested = int(alternatives.argmax())
    if arm == "growth" and recruit._int(f[10], 6) >= 2:
        expected = item["growth_target"]
        if expected and np.count_nonzero(recruit._cards(cards,"board")) == L.N_BOARD:
            for key in recruit._cards(cards,"hand"):
                if key and catalog.cards[int(key)]["id"] == expected["card"]:
                    sale = clear_slot(f,cards,mask,catalog,key)
                    if sale is not None:
                        return sale
        options = engine_options(f, cards, mask, catalog)
        if expected:
            # Consume the identified card first; generic alternatives can still support it later.
            closer = [x for x in options if x["card"] == expected["card"]]
            if closer:
                return closer[0]["action"]
        if options:
            return options[0]["action"]
        if not refreshed and f[7] >= 0.4 and mask[L.A_REFRESH] and suggested in (L.A_END,L.A_REFRESH,L.A_FREEZE):
            return L.A_REFRESH
    return recruit.assisted_action(f,cards,mask,suggested,catalog)


def root_check(meta, f, cards, mask, native, scores, catalog):
    actual = [c.array_sha(x) for x in (f,cards,mask,native)]
    expected = [meta[k] for k in ("feature_sha256","cards_sha256","effective_mask_sha256","native_mask_sha256")]
    a, b = (meta[k]["index"] for k in ("tempo_plan","growth_plan"))
    if actual != expected or not mask[[a,b]].all():
        raise ValueError(f"Restored observation or action mask changed for {meta['id']}")
    prob = np.exp(scores.astype(float)-max(scores))
    prob /= prob.sum()
    return dict(actual=old.action_detail(int(scores.argmax()), f,cards,catalog),
                pair_preference="tempo" if scores[a] >= scores[b] else "growth",
                p_tempo=float(prob[a]), p_growth=float(prob[b]))


def run_configs(engine, model, bank, catalog, archive, configs):
    env = env_at(engine, len(configs), 1_847_000_000)
    paired = [pair_state(archive, item, future) for item,future,_ in configs]
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in paired], [s["sampler_seed"] for s in paired])
    filt = c.action_filter(model, env.n_slots)
    rows, ledgers, steps, refreshed = [], [], [], []
    for i, ((item, future, arm), seal) in enumerate(zip(configs, paired, strict=True)):
        rows.append(dict(id=item["id"], future=future, plan=arm, root_sha256=fork.install(env,i,seal,seats,filt),
                         combats={}, turns=[], key_actions=[]))
        ledgers.append(recruit.RecruitTrace(catalog,item["root"]["turn"],item["root"]["tier"]))
        steps.append([])
        refreshed.append(set())
    active = np.ones(len(configs), bool)
    for _ in range(4000):
        obs, slots, actions = c.observation(env, seats, active)
        mask,scores = c.policy_scores(model,obs,slots,filt)
        for j, slot in enumerate(slots):
            lane = int(slot)//c.WIDTH
            item, _, arm = configs[lane]
            row, seq = rows[lane], steps[lane]
            f,cards = obs["features"][slot],obs["cards"][slot]
            turn,start = recruit._int(f[0],20),item["root"]["turn"]
            elapsed = turn-start
            new_turn = not row["turns"] or row["turns"][-1] != turn
            if new_turn:
                row["turns"].append(turn)
            native_mask = obs["action_mask"][slot]
            if not seq:
                row["root_policy"] = root_check(item,f,cards,mask[j],native_mask,scores[j],catalog)
            action = plan_action(item,arm,len(seq),turn,f,cards,mask[j],scores[j],catalog,turn in refreshed[lane])
            if not mask[j,action]:
                raise ValueError(f"Illegal proposed action: {item['id']}, {arm}, {action}")
            if action == L.A_REFRESH:
                refreshed[lane].add(turn)
            if elapsed <= 2:
                native = None
                if elapsed <= 1 and recruit.needs_entity_snapshot(action) or new_turn and elapsed in (1,2):
                    native = orjson.loads(env.save(lane))["game"]
                if new_turn and elapsed in (1,2):
                    row["combats"].update(old.latest_combat(native,start))
                greedy = int(scores[j].argmax())
                ledgers[lane].observe(f,cards,native_mask,action,greedy,
                                      player=native["players"][0] if native is not None else None)
                if elapsed <= 1 and (action != greedy or not seq or action in (L.A_REFRESH,L.A_END,L.A_UPGRADE)):
                    row["key_actions"].append(dict(turn=turn, step=len(seq), gold=recruit._int(f[7],10),
                         selected=old.action_detail(action,f,cards,catalog), policy=old.action_detail(greedy,f,cards,catalog)))
            seq.append(action)
            actions[slot] = action
        filt.record(slots,actions[slots])
        ended,info = c.step(env,active,actions,obs)
        for lane in ended:
            item,_,_ = configs[lane]
            row = rows[lane]
            if env.episode_index(int(lane))==0 and row["turns"][-1] <= item["root"]["turn"]+1:
                row["combats"].update(old.latest_combat(orjson.loads(env.save(int(lane)))["game"],item["root"]["turn"]))
            row.update(placement=int(info["placement"][lane*c.WIDTH]), trace=ledgers[lane].finish(),
                       actions=len(steps[lane]), action_sha256=c.sha(c.canonical(steps[lane])), illegal=0, rejected=0)
        if not active.any():
            return rows
    raise ValueError("Continuation exceeded action bound")


def score(engine, banks_by_kind, catalog, kind, digest):
    meta, archive = load_state_bank(kind,digest)
    for seed in c.MODELS:
        path, weight_hash = c.direct.get_weight("original",seed,old.BUDGET)
        model = c.load_policy(path,"cuda")
        items = meta["items"]
        repeats = (next(x["id"] for x in items if x["family"] == family) for family in FAMILIES)
        duplicates = set(repeats) if kind=="warmstart" else set()
        for start in range(0,len(items),BLOCK):
            shard = OUT / "raw" / f"{kind}-{seed}-{start:03d}.json.gz"
            receipt = shard.with_suffix(".receipt.json")
            section = items[start:start+BLOCK]
            configs = (list(product(section,FUTURES,ARMS)) if kind=="exam"
                       else [(x,0,"model") for x in section] + [(x,0,"model") for x in section if x["id"] in duplicates])
            expected = dict(protocol_sha256=digest, archive_sha256=meta["archive_sha256"], weight_sha256=weight_hash,
                            items=[m["id"] for m in section], rows=len(configs))
            if receipt.exists():
                if read(receipt) != dict(**expected,sha256=store.FINGERPRINT(shard)):
                    raise ValueError(f"Changed committed shard: {shard}")
                continue
            rows = run_configs(engine,model,banks_by_kind[kind],catalog,archive,configs)
            store.freeze(receipt, dict(**expected,sha256=c.gzip_write(shard,rows)))
            print(f"{kind} {seed}: {start+len(section)}/{len(items)} states / {len(rows)} completions",flush=True)
        del model
        torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=("build","exam","warmstart","all"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    engine=c.direct.run.exam.full_environment()
    prepared,inputs,catalog=banks(engine)
    catalog.by_id={x["id"]:x for x in catalog.cards.values()}
    _,digest=protocol(inputs,engine)
    if args.part in ("build","all"):
        build(engine,prepared,catalog,digest)
    if args.part in ("warmstart","all"):
        score(engine,prepared,catalog,"warmstart",digest)
    if args.part in ("exam","all"):
        score(engine,prepared,catalog,"exam",digest)


if __name__=="__main__":
    main()
