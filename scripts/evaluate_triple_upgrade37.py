"""Run a paired 2x2 trial of a visible shop triple and a same-turn tavern upgrade."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import evaluate_transition_followup37 as followup
import test_upgrade_routes37 as routes


fnd, c, L, np = routes.fnd, routes.c, routes.L, routes.np
OUT = routes.OUT.parent / "transition-followup" / "triple-upgrade-factorial-v2"
ARMS = {"neither": (False, False), "triple": (True, False),
        "upgrade": (False, True), "both": (True, True)}
STRATA = ("free", "paid")
PHASES = {
    "pilot": dict(starts={19001: 1_923_000_000, 29003: 1_924_000_000},
                  quota=2, futures=tuple(range(1, 5))),
    "confirm": dict(starts={19001: 1_925_000_000, 29003: 1_926_000_000},
                    quota=8, futures=tuple(range(101, 117))),
}
HALLS = 192
REWARD = "TB_BaconShop_Triples_01"


def own_minions(player):
    return [*player["board"], *(h["item"]["Minion"] for h in player["hand"] if "Minion" in h["item"])]


def golden_count(player, card):
    return sum(m["card"] == card and m["golden"] for m in own_minions(player))


def qualifying_offer(env, hall, feats, cards, mask, catalog):
    turn = routes.recruit._int(feats[0], 20)
    if not (5 <= turn <= 8 and routes.recruit._int(feats[10], 6) == 1
            and feats[L.F["pending"][0]] and mask[L.A_UPGRADE]):
        return None
    keys = routes.recruit._cards(cards, "shop")
    visible_owned = Counter(int(k) for zone in ("board", "hand")
                            for k in routes.recruit._cards(cards, zone) if k)
    shop = routes.recruit._rows(feats, "shop")
    budget = routes.recruit._int(feats[7], 10)
    price = routes.recruit._int(feats[11], 10)
    candidates = [
        (i, int(key)) for i, key in enumerate(keys)
        if key and visible_owned[int(key)] == 2 and mask[L.A_BUY + i]
        and shop[i, 1] and not shop[i, 14]
        and budget >= price + routes.recruit._int(shop[i, 2], 5)
    ]
    if not candidates:
        return None
    native = c.orjson.loads(env.save(hall))["game"]["players"][0]
    if native["actions_this_turn"] > 30 or native["health"] + native["armor"] < 18:
        return None
    for index, key in candidates:
        native_card = key - 1
        if sum(m["card"] == native_card and not m["golden"] for m in own_minions(native)) != 2:
            continue
        offer = native["shop"][index]["item"].get("Minion")
        if offer is None or offer["card"] != native_card or offer["golden"]:
            continue
        golden_id = catalog.cards[key]["golden_id"]
        if not golden_id:
            continue
        golden_card = catalog.by_id[golden_id]["cid"]
        # A native clone is used only to check that both interventions are feasible at selection.
        old_golden = golden_count(native, golden_card)
        for prefix in ((L.A_BUY + index,), (L.A_UPGRADE, L.A_BUY + index)):
            clone = env.game(hall)
            try:
                for action in prefix:
                    clone.step(0, action)
            except ValueError:
                break
            after = c.orjson.loads(clone.state_json())["players"][0]
            if after["tier"] != len(prefix) or golden_count(after, golden_card) <= old_golden:
                break
        else:
            return dict(
                group="free" if price == 0 else "paid", card_key=key,
                card=catalog.cards[key]["id"], title=catalog.cards[key]["name"],
                buy_action=L.A_BUY + index, upgrade_price=price, old_golden=old_golden, golden_card=golden_card,
                buy_price=routes.recruit._int(shop[index, 2], 5),
            )
    return None


def capture(phase, seed, engine, model, bank, catalog, spec, digest):
    destination = OUT / phase
    manifest_path = destination / f"roots-{seed}.json"
    archive_path = destination / f"states-{seed}.json.gz"
    if manifest_path.exists():
        manifest = routes.read(manifest_path)
        if manifest["protocol_sha256"] != digest or manifest["state_archive"] != routes.store.FINGERPRINT(archive_path):
            raise ValueError("State archive or experiment protocol mismatch")
        return manifest, c.read_gz(archive_path)
    start = spec["starts"][seed]
    env = fnd.env_at(engine, HALLS, start)
    seats = c.MappedSeats(env, bank, list(range(HALLS)), [start] * HALLS)
    filt = c.action_filter(model, env.n_slots)
    initial = [c.orjson.loads(env.save(hall)) for hall in range(HALLS)]
    if any(s["index"] or any(p["previous_warband"] for p in s["game"]["players"]) for s in initial):
        raise ValueError("Capture requires first lobbies with eight empty previous warbands")
    native_seeds = [s["game"]["seed"] for s in initial]
    del initial
    live = np.ones(HALLS, bool)
    seen_turn = np.zeros(HALLS, dtype=int)
    found = {}
    for _ in range(1200):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        chosen = scores.argmax(1)
        for j, slot in enumerate(own):
            hall = int(slot) // c.WIDTH
            features, cards = obs["features"][slot], obs["cards"][slot]
            turn = seen_turn[hall] = routes.recruit._int(features[0], 20)
            group = "free" if routes.recruit._int(features[11], 10) == 0 else "paid"
            if (hall, group) in found or turn > 8:
                continue
            offer = qualifying_offer(env, hall, features, cards, masks[j], catalog)
            if offer is None:
                continue
            snapshot, state_sha = fnd.snapshot_payload(env, hall, filt, seats)
            identity = f"{phase}.{seed}.{hall:03d}.t{turn}.{group}"
            found[hall, group] = (dict(
                offer, id=identity, seed=seed, hall=hall, native_seed=native_seeds[hall],
                root=fnd.visible(features, cards, catalog, masks[j]), state_sha256=state_sha,
                feature_sha256=c.array_sha(features), cards_sha256=c.array_sha(cards),
                effective_mask_sha256=c.array_sha(masks[j]),
                native_mask_sha256=c.array_sha(obs["action_mask"][slot]),
            ), snapshot)
        if (seen_turn[live] >= 9).all():
            break
        filt.record(own, chosen)
        actions[own] = chosen
        c.step(env, live, actions, obs)
    else:
        raise ValueError("Capture did not finish turn eight")
    availability = Counter(group for _, group in found)
    selected, used = [], set()
    # Select scarce paid roots first and take one root per independent lobby.
    for group in ("paid", "free"):
        ranked = sorted(
            (pair for (hall, g), pair in found.items() if g == group and hall not in used),
            key=lambda pair: fnd.keyed("triple-factorial-v1", "root", pair[0]["id"]),
        )[:spec["quota"]]
        if len(ranked) != spec["quota"]:
            raise ValueError(f"{phase}/{seed}: only {availability} eligible roots")
        selected.extend(ranked)
        used.update(m["hall"] for m, _ in ranked)
    archive = {m["id"]: snap for m, snap in selected}
    manifest = dict(protocol_sha256=digest, phase=phase, seed=seed, hall_batch_seed=start,
                    all_native_seeds=native_seeds, availability=dict(availability),
                    items=[m for m, _ in selected], state_archive=c.gzip_write(archive_path, archive))
    routes.store.freeze(manifest_path, manifest)
    return manifest, archive


def prepare(archive, meta, future):
    seat_stream = fnd.keyed("triple-factorial-v1", "opponent", meta["id"], future)
    seal = fnd.fork.rerandomized_data(archive[meta["id"]], meta, 0)
    game = dict(seal["native"]["game"], rng={"s": [
        fnd.keyed("triple-factorial-v1", "native", meta["id"], future, i) for i in range(4)
    ]})
    return dict(seal, native=dict(seal["native"], game=game), sampler_seed=seat_stream)


def choose(meta, arm, row, turn, features, cards, mask, scores, catalog, traits, tracker):
    triple, upgrade_now = ARMS[arm]
    elapsed = turn - meta["root"]["turn"]
    if turn != tracker["turn"]:
        tracker.update(turn=turn, leveled=False, refreshes=0, positioned=False)
    if elapsed == 0 and upgrade_now and not row["forced_upgrade"]:
        return L.A_UPGRADE, "upgrade"
    if elapsed == 0 and triple and not row["forced_buy"]:
        action = meta["buy_action"]
        if routes.recruit._cards(cards, "shop")[action - L.A_BUY] != meta["card_key"]:
            raise ValueError("Original offer moved before assigned buy")
        return action, "buy"
    if elapsed == 0:
        mask = mask.copy()
        scores = scores.copy()
        mask[L.A_UPGRADE] = False
        if not triple:
            shop = routes.recruit._cards(cards, "shop")
            mask[L.A_BUY:L.A_BUY + len(shop)] &= shop != meta["card_key"]
        scores[~mask] = -np.inf
    if elapsed >= 5:
        return int(scores.argmax()), None
    action, _ = routes.coaching.choose_action(
        features, cards, mask, scores, catalog, traits, "growth", tracker,
        allow_upgrade=elapsed > 0 and followup.reserve_after_level(features, cards),
    )
    if not mask[action]:
        raise ValueError("Assistant chose an action excluded by the treatment")
    return action, None


def rollout(engine, model, bank, catalog, archive, configs):
    env = fnd.env_at(engine, len(configs), 1_927_000_000)
    seals = [prepare(archive, m, future) for m, future, _ in configs]
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in seals], [s["sampler_seed"] for s in seals])
    filt = c.action_filter(model, env.n_slots)
    traits = routes.coaching.card_traits(catalog)
    live = np.ones(len(configs), bool)
    trackers = [dict(turn=0, leveled=False, refreshes=0, positioned=False) for _ in configs]
    rows = [
        dict(id=m["id"], future=future, arm=arm, seed=m["seed"], group=m["group"],
             root_sha=fnd.fork.install(env, lane, seal, seats, filt),
             forced_buy=False, forced_upgrade=False, bought_golden_verified=False,
             first_actions=[], root_end=None, combats={}, reward_casts=[], actions=0)
        for lane, ((m, future, arm), seal) in enumerate(zip(configs, seals, strict=True))
    ]
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        bought = []
        for j, slot in enumerate(own):
            lane = int(slot) // c.WIDTH
            meta, _, arm = configs[lane]
            row, tracker = rows[lane], trackers[lane]
            features, cards, mask = obs["features"][slot], obs["cards"][slot], masks[j]
            turn = routes.recruit._int(features[0], 20)
            tier = routes.recruit._int(features[10], 6)
            gold = routes.recruit._int(features[7], 10)
            root_turn = meta["root"]["turn"]
            if not row["actions"]:
                fnd.root_check(dict(meta, tempo_plan={"index": meta["buy_action"]},
                                    growth_plan={"index": L.A_UPGRADE}),
                               features, cards, mask, obs["action_mask"][slot], scores[j], catalog)
            elif root_turn < turn <= root_turn + 2 and tracker["turn"] != turn:
                game = c.orjson.loads(env.save(lane))["game"]
                row["combats"].update(routes.prior.latest_combat(game, root_turn))
            action, forced = choose(meta, arm, row, turn, features, cards, mask, scores[j], catalog, traits, tracker)
            if not mask[action]:
                raise ValueError(f"Assigned action {action} is unavailable at {row['id']}")
            if len(row["first_actions"]) < 5:
                row["first_actions"].append(action)
            if forced == "buy":
                bought.append(lane)
                row["forced_buy"] = True
            if forced == "upgrade":
                row["forced_upgrade"] = True
            if turn == root_turn and action == L.A_END:
                row["root_end"] = dict(gold=gold, tier=tier,
                                       life=routes.recruit._int(features[5], 40) + routes.recruit._int(features[6], 20))
            if L.A_PLAY <= action < L.A_MAGNETIZE and turn <= root_turn + 2:
                item = int(routes.recruit._cards(cards, "hand")[(action-L.A_PLAY)//L.N_POS])
                if item and catalog.cards[item]["id"] == REWARD:
                    row["reward_casts"].append(dict(turn=turn, tier=tier))
            row["actions"] += 1
            tracker["leveled"] |= action == L.A_UPGRADE
            tracker["refreshes"] += int(action == L.A_REFRESH)
            tracker["positioned"] |= action > L.A_MOVE
            actions[slot] = action
        filt.record(own, actions[own])
        ended, info = c.step(env, live, actions, obs)
        for lane in bought:
            meta = configs[lane][0]
            native = c.orjson.loads(env.save(lane))["game"]["players"][0]
            if golden_count(native, meta["golden_card"]) <= meta["old_golden"]:
                raise ValueError("Assigned third copy did not create the expected golden minion")
            rows[lane]["bought_golden_verified"] = True
        for lane in ended:
            row = rows[lane]
            expected = ARMS[row["arm"]]
            if (row["forced_buy"], row["forced_upgrade"]) != expected or row["bought_golden_verified"] != expected[0]:
                raise ValueError("Incomplete factorial intervention")
            row.update(placement=int(info["placement"][lane*c.WIDTH]), illegal=0, rejected=0)
        if not live.any():
            return rows
    raise ValueError("A paired continuation did not finish")


def run(mode):
    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, prior_digest = routes.items_and_bank()
    prior = routes.read(routes.OUT / "protocol.json")
    protocol = dict(
        native=prior["native"], build=prior["build"], weights=prior["weights"],
        train_bank=prior["training_bank"], prior_protocol_sha256=prior_digest,
        scripts={p.name: routes.store.FINGERPRINT(p) for p in
                 (Path(__file__), Path(followup.__file__), Path(routes.__file__))},
        capture_revision="Identify golden output by its distinct native card ID. The first dry capture "
                         "compared the base ID, selected zero roots and performed no rollout scoring.",
        capture_halls_per_stage_per_seed=HALLS, phases=PHASES, arms=ARMS,
        eligibility="Tier one ordinary recruit, turn 5-8, combined life >=18, no more than 30 prior "
                    "actions in turn. Exactly two visible uncombined copies and a legal affordable "
                    "third copy. Native clone verifies golden creation with and without an upgrade first.",
        assignment="Immediate arms force one upgrade first. Triple arms buy the fixed same shop offer "
                   "as the first action or immediately after upgrading. Decline arms veto buys of that "
                   "card for root turn. All arms disallow additional voluntary levels on root turn. "
                   "Next turn they all re-assess under the same five-turn visible growth assistant, "
                   "then resume the same frozen policy. Other sources of copies and card effects run normally.",
        pairing="One distinct native source lobby per root, separate pilot and confirm lobby seeds. "
                "All four arms share the restored initial bytes and the initial native RNG/opponent "
                "draw key per future. Different actions can consume random draws at different rates. "
                "Confirm every locked root regardless of pilot direction.",
        analysis="Primary: placement differences (positive = better). Triple main: mean of T-N and B-U "
                 "in performance = -rank. Upgrade main: mean of U-N and B-T. Interaction: B-T-U+N "
                 "in performance. Average futures within native root first. Equal weight to two seeds "
                 "and both price strata. 95% stratified paired bootstrap across roots (10000 draws). "
                 "Report conditional effects, top-four, first, and eighth. No promotion decision.",
        scope="Frozen original curriculum, 185 training replay sources only. No holdout play or training.",
    )
    routes.store.freeze(OUT / "protocol.json", protocol)
    digest = routes.store.FINGERPRINT(OUT / "protocol.json")
    names = ("pilot", "confirm") if mode == "run" else ("pilot",)
    previous = set()
    base = OUT.parent.parent
    for folder in (routes.OUT, routes.OUT / "stabilized", OUT.parent / "route-test",
                   base / "operations-foundation"):
        for path in folder.glob("*manifest.json" if folder.name == "operations-foundation" else "roots-*.json"):
            previous.update(m["native_seed"] for m in routes.read(path)["items"])
    # All chosen roots and the analysis protocol are frozen before any outcomes are simulated.
    for phase in names:
        for seed in routes.MODELS:
            model = c.load_policy(paths[seed][0], "cuda")
            manifest, _ = capture(phase, seed, engine, model, bank, catalog, PHASES[phase], digest)
            current = set(manifest["all_native_seeds"])
            if len(current) != HALLS or current & previous:
                raise ValueError("Repeated native source among captures or previous recorded roots")
            previous.update(current)
            print(f"{phase} {seed}: selected {len(manifest['items'])} roots from {manifest['availability']}", flush=True)
            del model
    for phase in names:
        spec = PHASES[phase]
        for seed in routes.MODELS:
            model = c.load_policy(paths[seed][0], "cuda")
            manifest, archive = capture(phase, seed, engine, model, bank, catalog, spec, digest)
            for offset in range(0, len(manifest["items"]), 2):
                roots = manifest["items"][offset:offset+2]
                configs = list(product(roots, spec["futures"], ARMS))
                shard = OUT / phase / "raw" / f"{seed}-{offset:02d}.json.gz"
                receipt = dict(protocol_sha256=digest, seed=seed, phase=phase, rows=len(configs),
                               roots=[m["id"] for m in roots])
                routes.replay_shard(shard, receipt, lambda: rollout(engine, model, bank, catalog, archive, configs))
                print(f"{phase} {seed}: completed {offset + len(roots)}/{len(manifest['items'])} roots", flush=True)
            del model
    print("All paired continuations reached a native terminal", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run"))
    run(parser.parse_args().mode)
