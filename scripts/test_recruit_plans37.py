"""Paired evaluation of recruitment plans on the two frozen original-curriculum policies."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import time

import fork_upgrade37 as fork
import fork_upgrade37_capture as capture
import fork_upgrade37_recruit as recruit
from bgagent import layout as L
from train_stage_a import run_lock


np, torch, orjson = capture.np, capture.torch, capture.orjson
store = capture.storage
REPORT = capture.direct.REPORT.parent / "recruit-plan-test"
LOCAL = capture.direct.ROOT.parent / "recruit-plan-test-v1"
FIRST_SEED = 1_802_410_000
HALLS = 64
MAX_PER_STRATUM = 12
FUTURES = range(4)
ARMS = ("model", "hold", "upgrade_only", "grow")
STRATA = ("tempo", "growth")
BUDGET = 6_000_000

# Conditions are observable opportunities for a repeatable effect. They do not imply activation.
ENGINE_REQUIREMENTS = {
    "BG32_331": "board",
    "BG27_028": "board",
    "BG37_031": "board",
    "BG33_310": "rally",
    "BG25_040": "battlecry",
    "BG37_009": "battlecry",
    "BG26_969": "board",
    "BG26_174": "weaver",
    "BG31_173": "mech",
    "BGS_075": "deathrattle",
    "BG_TTN_401": "copy",
}


def card_plan(catalog, key, allies):
    card = catalog.cards[int(key)]
    requirement = ENGINE_REQUIREMENTS.get(card["id"])
    if not requirement:
        return False
    others = [catalog.cards[int(k)] for k in allies if k]
    return {
        "board": bool(others),
        "battlecry": any("battlecry" in c["text"].lower() for c in others),
        "rally": any("rally" in c["text"].lower() for c in others),
        "weaver": any(c["id"] in ("BGS_004", "TB_BaconUps_079") for c in others),
        "mech": any("MECHANICAL" in c["races"] for c in others),
        "deathrattle": any("deathrattle" in c["text"].lower() for c in others),
        "copy": any(c["id"] == card["id"] for c in others),
    }[requirement]


def action_context(f, cards, mask, catalog):
    board = recruit._cards(cards, "board")
    board_rows = recruit._rows(f, "board")
    shop = []
    for i, (key, row) in enumerate(zip(recruit._cards(cards, "shop"), recruit._rows(f, "shop"), strict=True)):
        action = L.A_BUY + i
        if not (key and row[1] and mask[action]):
            continue
        card = catalog.cards[int(key)]
        shop.append(dict(action=action, id=card["id"], tier=card["tier"],
                         price=recruit._int(row[2], 5), atk=recruit._int(row[10], 10),
                         hp=recruit._int(row[11], 10), eligible=card_plan(catalog, key, board),
                         value=float(recruit._minion_score(row[9:], key, catalog, board))))
    sales = [(float(recruit._minion_score(row, key, catalog, np.delete(board, i))), L.A_SELL + i)
             for i, (key, row) in enumerate(zip(board, board_rows, strict=True))
             if key and mask[L.A_SELL + i]]
    return shop, min(sales, default=(0.0, None)), int(np.count_nonzero(board))


def best_tempo(shop, weak, size):
    best = max(shop, key=lambda item: (item["value"], -item["action"]), default=None)
    if best is None:
        return None, None
    if size < L.N_BOARD:
        return best["action"], best
    if weak[1] is not None and best["value"] >= weak[0] + 4:
        return weak[1], best
    return None, None


def root_condition(f, cards, mask, catalog):
    turn, tier = recruit._int(f[0], 20), recruit._int(f[10], 6)
    if not (4 <= turn <= 8 and tier == 1 and f[L.F["pending"][0]] and mask[L.A_UPGRADE]):
        return None
    shop, weak, size = action_context(f, cards, mask, catalog)
    tempo_action, tempo = best_tempo(shop, weak, size)
    gold, price = recruit._int(f[7], 10), recruit._int(f[11], 10)
    life = recruit._int(f[5], 40) + recruit._int(f[6], 20)
    if price >= 2 and tempo and gold - price < tempo["price"]:
        return "tempo", tempo_action, tempo, shop, life
    if price == 0 and gold >= 4 and life >= 24 and size >= 4 and mask[L.A_REFRESH]:
        return "growth", tempo_action, tempo, shop, life
    return None


def digest_rng(hall, future, name):
    key = f"recruit-plan-test-v1/{FIRST_SEED}/{hall}/{future}/{name}".encode()
    return int.from_bytes(capture.hashlib.blake2b(key, digest_size=8).digest(), "little")


def new_env(engine, size):
    return engine.BatchEnv(size, seed=FIRST_SEED, controlled=tuple(range(8)),
                           config=store.old.full_rules(), threads=6)


def lock_protocol(engine):
    plan = capture.direct.audit.read(capture.direct.PROTOCOL)
    if (engine.game_version(), engine.build_info()["source_hash"]) != (plan["build"], plan["native"]):
        raise ValueError("Unexpected rules build")
    files = [Path(__file__), Path(capture.__file__), Path(fork.__file__), Path(recruit.__file__),
             Path(capture.direct.__file__), Path(sys.modules[capture.RecordedSeats.__module__].__file__),
             Path(sys.modules[capture.action_filter.__module__].__file__),
             Path(sys.modules["bgagent.filters"].__file__)]
    data = dict(build=plan["build"], native=plan["native"], opponent_bank=plan["fields"]["validation"],
                policy_sha256={str(s):capture.direct.get_weight("original", s, BUDGET)[1] for s in capture.MODELS},
                diagnostic_seed=FIRST_SEED, halls_per_policy=HALLS, max_per_stratum=MAX_PER_STRATUM,
                selection="On-policy first ordinary eligible decision per group and hall in T4-T8. Tempo: paid "
                "upgrade costs at least 2 and prevents a visible qualifying tempo purchase due to gold. Growth: "
                "free upgrade, legal refresh, at least 4 gold, 24 health plus armor and 4 board minions. "
                "Select halls by fixed salted hash independently in each group; never read outcomes for selection.",
                arms=dict(model="unmodified frozen policy", upgrade_only="upgrade at root, then frozen policy",
                          hold="stay tier 1 and prioritize visible tempo through the next recruit",
                          grow="upgrade at root, budget a refresh for compatible high-tier engines, use ordinary "
                          "assist for remaining recruitment through the next recruit, then hand back"),
                paired_futures=list(FUTURES),
                randomness="0 natural; 1-3 independently keyed native RNG words and future opponent streams "
                "shared across arms within the state. Same root state and observation.",
                analysis="Primary growth-plan minus hold-plan final placement per stratum and seed. Average futures "
                "within original lobby, percentile bootstrap original halls (10000, seed 179). Report next-turn "
                "reach, second-next reach, observed damage and board/engine metrics with denominators. Diagnostic "
                "contrasts compare growth and upgrade-only, upgrade-only and model, hold and model. Focal action "
                "overrides are descriptive; cases chosen after results and labelled. No multiplicity adjustment.",
                engine_requirements=ENGINE_REQUIREMENTS,
                source_sha256={p.name: store.FINGERPRINT(p) for p in files})
    store.freeze(REPORT / "protocol.json", data)
    return store.FINGERPRINT(REPORT / "protocol.json")


def capture_states(seed, engine, model, bank, catalog, protocol_hash):
    manifest = REPORT / f"states-{seed}.json"
    archive = LOCAL / f"states-{seed}.json.gz"
    if manifest.exists():
        public = capture.direct.audit.read(manifest)
        if (public["archive_sha256"], public["protocol_sha256"]) != (store.FINGERPRINT(archive), protocol_hash):
            raise ValueError("Capture hash or protocol mismatch")
        return public, capture.read_gz(archive)
    env = new_env(engine, HALLS)
    seats = capture.MappedSeats(env, bank, list(range(HALLS)), [FIRST_SEED] * HALLS)
    filt = capture.action_filter(model, env.n_slots)
    live = np.ones(HALLS, bool)
    sources = []
    for hall in range(HALLS):
        raw = env.save(hall)
        native = orjson.loads(raw)
        if native["index"] or any(p["previous_warband"] for p in native["game"]["players"]):
            raise ValueError("Not an empty-previous-board first lobby")
        sources.append(dict(hall=hall, seed=native["game"]["seed"], initial_sha256=capture.sha(raw.encode()),
                            actions=[], placement=None))
    old = capture.direct.audit.read(capture.direct.PROTOCOL)
    pilot = capture.direct.audit.read(capture.direct.pilot.PROTOCOL)
    blocked = set.union(*(capture.direct.audit.episode_seeds(spec["first_seed"], p["games_per_field_per_policy"], 32)
                          for p in (old, pilot) for spec in p["fields"].values()))
    if len({row["seed"] for row in sources}) != HALLS or any(row["seed"] in blocked for row in sources):
        raise ValueError("Duplicate source or previous evaluation seeds")
    found = {}
    for _ in range(4000):
        obs, own, actions = capture.observation(env, seats, live)
        mask, scores = capture.policy_scores(model, obs, own, filt)
        greedy = scores.argmax(1)
        for j, slot in enumerate(own):
            hall = int(slot) // capture.WIDTH
            f, cards = obs["features"][slot], obs["cards"][slot]
            actual = int(greedy[j])
            source = sources[hall]
            idx = len(source["actions"])
            source["actions"].append(actual)
            hit = root_condition(f, cards, mask[j], catalog)
            if hit is None or (hall, hit[0]) in found:
                continue
            group, tempo_action, tempo_offer, shop, life = hit
            snapshot = capture.seal_lane(env, hall, filt, seats)
            root = recruit.visible_snapshot(f, cards, catalog)
            state_id = f"{seed}.{hall:02d}.{group}"
            meta = dict(state_id=state_id, hall=hall, stratum=group, action_index=idx,
                        preferred_action=actual, hold_action=tempo_action, tempo_offer=tempo_offer,
                        root=root, root_shop=shop, root_effective_health=life,
                        state_sha256=capture.lane_hash(snapshot), score_sha256=capture.array_sha(scores[j]),
                        filtered_mask_sha256=capture.array_sha(mask[j]),
                        native_mask_sha256=capture.array_sha(obs["action_mask"][slot]))
            snapshot["sampler_rng_json"] = capture.json.dumps(snapshot.pop("sampler_rng"), sort_keys=True)
            found[hall, group] = (meta, snapshot)
        filt.record(own, greedy)
        actions[own] = greedy
        stopped, info = capture.step(env, live, actions, obs)
        for hall in stopped:
            sources[hall]["placement"] = int(info["placement"][hall*capture.WIDTH])
        if not live.any():
            break
    if live.any():
        raise ValueError("Capture action limit reached")
    selected = []
    for group in STRATA:
        matches = sorted((pair for (_, g), pair in found.items() if g == group),
                         key=lambda pair: digest_rng(pair[0]["hall"], 0, f"select-{group}"))
        if not matches:
            raise ValueError(f"No eligible {group} states in seed {seed}")
        selected.extend(matches[:MAX_PER_STRATUM])
    archive_hash = capture.gzip_write(archive, {m["state_id"]: s for m, s in selected})
    public = dict(seed=seed, sources=sources,
                  eligible_halls=dict(Counter(g for _, g in found)), states=[m for m, _ in selected],
                  archive_sha256=archive_hash, protocol_sha256=protocol_hash)
    store.freeze(manifest, public)
    return public, dict((m["state_id"], s) for m, s in selected)


def paired_state(stored, meta, future):
    seal = fork.rerandomized_data(stored, meta, 0)
    if future:
        payload = dict(seal["native"])
        game = dict(payload["game"])
        game["rng"] = {"s": [digest_rng(meta["hall"], future, f"native-{j}") for j in range(4)]}
        payload["game"] = game
        seal.update(native=payload, sampler_seed=digest_rng(meta["hall"], future, "opponents"))
    return seal


def select_plan(arm, step, elapsed, f, cards, mask, scores, catalog, meta, refreshed):
    suggested = int(scores.argmax())
    if not step and arm in ("grow", "upgrade_only"):
        return L.A_UPGRADE, "initial_upgrade"
    if not step and arm == "hold" and meta["hold_action"] is not None:
        return meta["hold_action"], "buy_or_make_room_for_tempo"
    if arm in ("model", "upgrade_only") or elapsed > 1 or not f[L.F["pending"][0]]:
        return suggested, "model"
    if suggested == L.A_UPGRADE:
        alternatives = scores.copy()
        alternatives[L.A_UPGRADE] = -np.inf
        suggested = int(alternatives.argmax())
    assisted = recruit.assisted_action(f, cards, mask, suggested, catalog)
    if arm == "grow":
        shop, weak, size = action_context(f, cards, mask, catalog)
        board = recruit._cards(cards, "board")
        if size < L.N_BOARD:
            for i, (key, item) in enumerate(zip(recruit._cards(cards, "hand"),
                                                recruit._rows(f, "hand"), strict=True)):
                if key and item[1] and catalog.cards[int(key)]["tier"] >= 2 and card_plan(catalog, key, board):
                    base = L.A_PLAY + i*L.N_POS
                    targets = np.flatnonzero(mask[base:base+L.N_POS])
                    if len(targets):
                        return int(base+targets[-1]), "play_compatible_growth"
        engines = [item for item in shop if item["tier"] >= 2 and item["eligible"]]
        best = max(engines, key=lambda item: (item["value"], -item["action"]), default=None)
        if best is not None and size < L.N_BOARD:
            return best["action"], "buy_compatible_growth"
        if best is not None and weak[1] is not None and best["value"] + 10 >= weak[0] + 4:
            return weak[1], "make_room_for_compatible_growth"
        if (best is None and not refreshed and f[7] >= 0.4 and mask[L.A_REFRESH]
                and (assisted in (L.A_END, L.A_REFRESH, L.A_FREEZE) or size >= 5
                     and L.A_BUY <= assisted < L.A_SELL)):
            return L.A_REFRESH, "refresh_for_compatible_growth"
    return assisted, "ordinary_recruitment" if assisted != suggested else "model"


def action_detail(action, f, cards, catalog):
    zones = ((L.A_BUY, L.A_SELL, "buy", "shop", 1),
             (L.A_SELL, L.A_ACTIVATE, "sell", "board", 1),
             (L.A_CHOOSE, L.A_PLAY, "choose", "choice", 1),
             (L.A_PLAY, L.A_MAGNETIZE, "play", "hand", L.N_POS),
             (L.A_MAGNETIZE, L.A_MOVE, "magnetize", "hand", L.N_BOARD))
    for lo, hi, kind, zone, stride in zones:
        if lo <= action < hi:
            key = recruit._cards(cards, zone)[(action-lo)//stride]
            return dict(kind=kind, card=catalog.cards[int(key)]["id"] if key else None, index=action)
    return dict(kind={L.A_END: "end", L.A_REFRESH: "refresh", L.A_FREEZE: "freeze",
                      L.A_UPGRADE: "upgrade"}.get(action, "other"), card=None, index=action)


def latest_combat(game, start):
    for record in game["last_combats"]:
        if start <= record["turn"] <= start+1 and 0 in (record["a"], record["b"]):
            outcome = "tie" if record["winner"] == 2 else (
                "win" if (record["a"] == 0) == (record["winner"] == 0) else "loss")
            yield str(record["turn"]), dict(outcome=outcome, damage=record["damage"],
                                           truncated=record["truncated"])


def play_shard(engine, model, bank, catalog, public, archive, states, include=None):
    configs = [(m, future, arm) for m, future, arm in product(states, FUTURES, ARMS)
               if include is None or include(m, future, arm)]
    states_to_install = [paired_state(archive[m["state_id"]], m, future) for m, future, _ in configs]
    env = new_env(engine, len(configs))
    seats = capture.MappedSeats(env, bank, [m["hall"] for m, _, _ in configs],
                                [s["sampler_seed"] for s in states_to_install])
    filt = capture.action_filter(model, env.n_slots)
    rows, ledgers, traces = [], [], []
    for lane, ((m, future, arm), seal) in enumerate(zip(configs, states_to_install, strict=True)):
        rows.append(dict(state_id=m["state_id"], future=future, arm=arm, reached=[], combats={}, overrides=[],
                         restore_sha256=fork.install(env, lane, seal, seats, filt), growth_opportunities=[]))
        ledgers.append(recruit.RecruitTrace(catalog, m["root"]["turn"], 1))
        traces.append([])
    del states_to_install
    live = np.ones(len(configs), bool)
    refreshes = [set() for _ in configs]
    seen_growth = [set() for _ in configs]
    for _ in range(4000):
        obs, own, actions = capture.observation(env, seats, live)
        mask, scores = capture.policy_scores(model, obs, own, filt)
        for j, slot in enumerate(own):
            lane = int(slot) // capture.WIDTH
            m, _, arm = configs[lane]
            row, trace = rows[lane], traces[lane]
            f, cards = obs["features"][slot], obs["cards"][slot]
            turn, start = recruit._int(f[0], 20), m["root"]["turn"]
            elapsed, original = turn-start, int(scores[j].argmax())
            if not trace and (elapsed or original != m["preferred_action"]
                    or capture.array_sha(mask[j]) != m["filtered_mask_sha256"]
                    or capture.array_sha(obs["action_mask"][slot]) != m["native_mask_sha256"]
                    or capture.array_sha(scores[j]) != m["score_sha256"]
                    or recruit.visible_snapshot(f, cards, catalog) != m["root"]):
                raise ValueError(f"Root actions or state changed for {m['state_id']}")
            first_turn = not row["reached"] or turn != row["reached"][-1]
            if first_turn:
                row["reached"].append(turn)
            action, reason = select_plan(arm, len(trace), elapsed, f, cards, mask[j], scores[j],
                                         catalog, m, turn in refreshes[lane])
            if not mask[j, action]:
                raise ValueError("Plan selected an illegal action")
            if arm == "hold" and elapsed <= 1 and action == L.A_UPGRADE:
                raise ValueError("Hold plan upgraded in the intervention window")
            if action == L.A_REFRESH:
                refreshes[lane].add(turn)
            if elapsed <= 1 and action != original:
                row["overrides"].append(dict(turn=turn, step=len(trace), reason=reason,
                    policy=action_detail(original, f, cards, catalog), plan=action_detail(action, f, cards, catalog),
                    gold=recruit._int(f[7], 10)))
            if elapsed <= 1 and f[L.F["pending"][0]] and recruit._int(f[10], 6) >= 2:
                available, _, _ = action_context(f, cards, mask[j], catalog)
                for item in available:
                    key = (turn, item["action"], item["id"])
                    if item["tier"] >= 2 and item["eligible"] and (key not in seen_growth[lane] or action == item["action"]):
                        seen_growth[lane].add(key)
                        row["growth_opportunities"].append(dict(turn=turn, step=len(trace), card=item["id"],
                            policy=action_detail(original, f, cards, catalog), bought=action == item["action"]))
            if elapsed <= 2:
                native = None
                if (elapsed <= 1 and recruit.needs_entity_snapshot(action)) or first_turn and elapsed in (1, 2):
                    native = orjson.loads(env.save(lane))["game"]
                if first_turn and elapsed in (1, 2):
                    row["combats"].update(latest_combat(native, start))
                ledgers[lane].observe(f, cards, obs["action_mask"][slot], action, original,
                                      player=native["players"][0] if native is not None else None)
            trace.append(action)
            actions[slot] = action
        filt.record(own, actions[own])
        stopped, info = capture.step(env, live, actions, obs)
        for lane in stopped:
            m, future, arm = configs[lane]
            row, trace = rows[lane], traces[lane]
            row.update(placement=int(info["placement"][lane*capture.WIDTH]), trace=ledgers[lane].finish(),
                       action_count=len(trace), suffix_sha256=capture.sha(capture.canonical(trace)))
            if env.episode_index(int(lane)) == 0 and row["reached"][-1] <= m["root"]["turn"]+1:
                row["combats"].update(latest_combat(orjson.loads(env.save(int(lane)))["game"], m["root"]["turn"]))
            if future == 0 and arm == "model":
                reference = public["sources"][m["hall"]]
                if trace != reference["actions"][m["action_index"]:] or row["placement"] != reference["placement"]:
                    raise ValueError(f"Frozen model reference failed to replay {m['state_id']}")
        if not live.any():
            return rows
    raise ValueError("Continuation step limit reached")


def run(smoke):
    LOCAL.mkdir(exist_ok=True, parents=True)
    with run_lock(LOCAL):
        torch.set_num_threads(2)
        engine = capture.direct.run.exam.full_environment()
        protocol_hash = lock_protocol(engine)
        bank = capture.direct.pilot.validation_bank(engine, capture.direct.audit.read(capture.direct.PROTOCOL))
        catalog = recruit.RecruitCatalog(orjson.loads(engine.catalog_json()))
        for seed in capture.MODELS:
            path, fingerprint = capture.direct.get_weight("original", seed, BUDGET)
            model = capture.load_policy(path, "cuda")
            public, archive = capture_states(seed, engine, model, bank, catalog, protocol_hash)
            states = public["states"]
            print(f"{seed}: {len(states)} selected; eligible {public['eligible_halls']}", flush=True)
            if smoke:
                sample = [next(m for m in states if m["stratum"] == g) for g in STRATA]
                subset = lambda m, future, arm: future in (0, 1)
                rows = play_shard(engine, model, bank, catalog, public, archive, sample, subset)
                if len(rows) != 16:
                    raise ValueError("Incomplete smoke")
                print(f"{seed}: validated {len(rows)} smoke branches", flush=True)
            else:
                for start in range(0, len(states), 3):
                    clock = time.monotonic()
                    selected = states[start:start+3]
                    ids = [m["state_id"] for m in selected]
                    raw = REPORT / "raw" / f"{seed}-{start:03d}.json.gz"
                    receipt = raw.with_suffix(".receipt.json")
                    expected = dict(protocol_sha256=protocol_hash, policy_sha256=fingerprint, state_ids=ids,
                                    rows=len(selected)*len(FUTURES)*len(ARMS))
                    if receipt.exists():
                        if capture.direct.audit.read(receipt) != dict(**expected, sha256=store.FINGERPRINT(raw)):
                            raise ValueError(f"Committed shard failed verification: {raw}")
                        continue
                    rows = play_shard(engine, model, bank, catalog, public, archive, selected)
                    if len(rows) != expected["rows"]:
                        raise ValueError("Incomplete continuation shard")
                    for state_id, future in product(ids, FUTURES):
                        paired = [r for r in rows if (r["state_id"], r["future"]) == (state_id, future)]
                        if {r["arm"] for r in paired} != set(ARMS) or len({r["restore_sha256"] for r in paired}) != 1:
                            raise ValueError("Missing arm or unequal root state")
                    store.freeze(receipt, dict(**expected, sha256=capture.gzip_write(raw, rows)))
                    print(f"{seed}: {start+len(selected)}/{len(states)}, {len(rows)} branches "
                          f"in {time.monotonic()-clock:.1f}s", flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
