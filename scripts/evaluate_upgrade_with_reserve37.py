"""Pair one immediate tavern upgrade against waiting until the next turn, with matched board development."""

from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import evaluate_upgrade_stabilizer37 as prior
from train_stage_a import run_lock


post, routes, c, L, np, fnd, recruit = prior.post, prior.routes, prior.c, prior.L, prior.np, prior.fnd, prior.recruit
OUT = post.OUT.parent / "upgrade-with-reserve-v1"
STARTS = {19001: 2_082_000_000, 29003: 2_083_000_000}
ARENA = 2_084_000_000
HALLS, PER_PRICE = 144, 12
FUTURES = tuple(range(2401, 2409))
ARMS = ("upgrade-now", "stabilize-wait")
PRICES = ("paid", "free")
sha = routes.store.FINGERPRINT


def key(*parts):
    return fnd.keyed("upgrade-with-reserve-v1", *parts)


def power(player):
    return sum(m["atk"] + m["hp"] for m in player["board"])


def feasible(env, lane, target, immediate):
    if target["zone"] == "shop":
        return prior.native_feasible(env, lane, target, immediate)
    game = env.game(lane)
    if immediate:
        game.step(0, L.A_UPGRADE)
    before = c.orjson.loads(game.state_json())["players"][0]
    action = prior.play_action(before, target, game.legal_mask(0))
    if action is None or before["pending"]:
        return False
    game.step(0, action)
    after = c.orjson.loads(game.state_json())["players"][0]
    return not after["pending"] and prior.deployed(after, target) and power(after) > power(before)


def eligible(env, lane, f, cards, mask, catalog):
    turn, tier, gold, price = (recruit._int(f[i], n) for i, n in ((0, 20), (10, 6), (7, 10), (11, 10)))
    if (not 4 <= turn <= 8 or tier != 1 or not f[L.F["pending"][0]] or not mask[L.A_UPGRADE]
            or recruit._int(f[5], 40) + recruit._int(f[6], 20) < 18):
        return None
    board = recruit._cards(cards, "board")
    if np.count_nonzero(board) >= L.N_BOARD:
        return None
    player = prior.view(env, lane)
    if player["actions_this_turn"] > 24 or player["pending"]:
        return None
    copies = Counter(m["card"] for m in prior.base.own_minions(player) if not m["golden"])
    candidates = []
    for zone in ("hand", "shop"):
        page = player.get("hand_page", 0) * L.N_HAND if zone == "hand" else 0
        for j, (card, row) in enumerate(zip(recruit._cards(cards, zone), recruit._rows(f, zone), strict=True)):
            if not card or not row[1]:
                continue
            slot = player[zone][page + j]
            minion = slot["item"].get("Minion")
            if not minion or minion["golden"] or minion["card"] + 1 != card:
                continue
            target = dict(zone=zone, eid=minion["eid"], cid=minion["card"], card=catalog.cards[int(card)]["id"],
                          upgrade_price=price, slot=j)
            if zone == "shop":
                cost = recruit._int(row[2], 5)
                if not mask[L.A_BUY + j] or not 0 < cost <= gold - price or copies[minion["card"]] >= 2:
                    continue
                target.update(sid=slot["sid"], shown_cost=cost, first_action=L.A_BUY + j)
            else:
                play = prior.play_action(player, target, mask)
                if play is None:
                    continue
                target.update(shown_cost=0, first_action=int(play))
            target["strength"] = float(recruit._minion_score(row[9:], int(card), catalog, board))
            candidates.append(target)
    for target in sorted(candidates, key=lambda t: (-t["strength"], t["shown_cost"], t["slot"], t["zone"])):
        if feasible(env, lane, target, False) and feasible(env, lane, target, True):
            return target
    return None


def paired_state(archive, meta, future):
    seal = fnd.fork.rerandomized_data(archive[meta["id"]], meta, 0)
    game = dict(seal["native"]["game"], rng={"s": [key("native", meta["native_seed"], future, i) for i in range(4)]})
    return dict(seal, native=dict(seal["native"], game=game), sampler_seed=key("opponents", meta["native_seed"], future))


def prefix(meta, arm):
    stabilize = ("buy", "play") if meta["target"]["zone"] == "shop" else ("play",)
    return ("upgrade", *stabilize) if arm == ARMS[0] else stabilize


def next_action(stage, player, target, mask):
    if player["pending"]:
        return None
    if stage == "upgrade":
        return L.A_UPGRADE if mask[L.A_UPGRADE] else None
    resolve = prior.buy_action if stage == "buy" else prior.play_action
    return resolve(player, target, mask)


def rollout(engine, model, bank, catalog, archive, cases):
    env = fnd.env_at(engine, len(cases), ARENA)
    states = [paired_state(archive, m, future) for m, future, _ in cases]
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in states], [s["sampler_seed"] for s in states])
    filt = c.action_filter(model, env.n_slots)
    live = np.ones(len(cases), bool)
    rows, prefixes = [], []
    for lane, ((meta, future, arm), state) in enumerate(zip(cases, states, strict=True)):
        prefixes.append(prefix(meta, arm))
        rows.append(dict(id=meta["id"], seed=meta["seed"], arm=arm, future=future,
                         root_sha=fnd.fork.install(env, lane, state, seats, filt),
                         rng_sha256=c.sha(c.canonical(state["native"]["game"]["rng"])),
                         opponent_seed=state["sampler_seed"], target_eid=meta["target"]["eid"],
                         actions=[], upgrade_turns=[],
                         delivery=[], delivery_failure=None, model_upgrade_suppressed=0, next_turn_legal_upgrade=None))
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        pending = []
        for j, slot in enumerate(own):
            lane = int(slot) // c.WIDTH
            meta, _, arm = cases[lane]
            row, stages = rows[lane], prefixes[lane]
            f, cards, mask, score = obs["features"][slot], obs["cards"][slot], masks[j], scores[j]
            turn = recruit._int(f[0], 20)
            root_turn = meta["root"]["turn"]
            action = int(score.argmax())
            if not row["actions"]:
                fnd.root_check(dict(meta, tempo_plan={"index": meta["target"]["first_action"]}, growth_plan={"index": L.A_UPGRADE}),
                               f, cards, mask, obs["action_mask"][slot], score, catalog)
                if action != meta["model_action"]:
                    raise ValueError("Restored frozen policy differs from capture")
            if turn == root_turn and action == L.A_UPGRADE:
                legal_scores = score.copy()
                legal_scores[L.A_UPGRADE] = -np.inf
                action = int(legal_scores.argmax())
                row["model_upgrade_suppressed"] += 1
            if turn == root_turn + 1 and row["next_turn_legal_upgrade"] is None:
                row["next_turn_legal_upgrade"] = bool(mask[L.A_UPGRADE])
            if not row["delivery_failure"] and len(row["delivery"]) < len(stages):
                stage = stages[len(row["delivery"])]
                if turn != root_turn:
                    row["delivery_failure"] = "recruitment_closed"
                else:
                    player = prior.view(env, lane)
                    wanted = next_action(stage, player, meta["target"], mask)
                    if wanted is None:
                        row["delivery_failure"] = f"{stage}_unavailable"
                    else:
                        action = wanted
                        pending.append((lane, stage, int(wanted), player))
            if not mask[action]:
                raise ValueError(f"Selected action outside effective mask in {meta['id']}/{arm}")
            if action == L.A_UPGRADE:
                row["upgrade_turns"].append(turn)
            row["actions"].append(int(action))
            actions[slot] = action
        filt.record(own, actions[own])
        terminal, info = c.step(env, live, actions, obs)
        for lane, stage, action, before in pending:
            row, target = rows[lane], cases[lane][0]["target"]
            after = prior.view(env, lane)
            checks = {"upgrade": after["tier"] == before["tier"] + 1,
                      "buy": target["zone"] == "shop" and prior.purchased(after, target),
                      "play": prior.deployed(after, target) and power(after) > power(before)}
            row["delivery"].append(dict(stage=stage, action=action, verified=checks[stage],
                                        target_eid=target["eid"] if stage != "upgrade" else None,
                                        tier_before=before["tier"], tier_after=after["tier"],
                                        gold_before=before["gold"], gold_after=after["gold"],
                                        atk_hp_change=power(after)-power(before)))
            if not checks[stage]:
                row["delivery_failure"] = f"{stage}_not_delivered"
        for lane in terminal:
            row, meta = rows[lane], cases[lane][0]
            root_upgrades = row["upgrade_turns"].count(meta["root"]["turn"])
            if root_upgrades > int(row["arm"] == ARMS[0]):
                raise ValueError("Out-of-protocol tavern upgrade during the fork turn")
            if len(row["delivery"]) != len(prefixes[lane]) and row["delivery_failure"] is None:
                row["delivery_failure"] = "terminal_before_prefix"
            row.update(placement=int(info["placement"][lane*c.WIDTH]), illegal=0, rejected=0,
                       action_trace_sha256=c.sha(c.canonical(row["actions"])))
        if not live.any():
            return rows
    raise ValueError("Paired arms did not reach terminal")


def disjoint(manifests):
    known = post.previous_selected_seeds()
    for file in OUT.parent.rglob("roots-*.json"):
        if file.is_relative_to(OUT):
            continue
        data = routes.read(file)
        known.update(m["native_seed"] for m in data.get("items", []) if "native_seed" in m)
        known.update(data.get("initial_native_seeds", data.get("all_native_seeds", [])))
    for seed, (manifest, _) in manifests.items():
        actual = set(manifest["initial_native_seeds"])
        expected = c.direct.audit.episode_seeds(STARTS[seed], HALLS, HALLS)
        if actual != expected or actual.intersection(known):
            raise ValueError("Capture reuses native lobbies or differs from the locked seed schedule")
        known.update(actual)


def summarize(roots, table):
    out = {}
    metrics = {"rank_improvement": lambda p: -p, "top4": lambda p: p <= 4,
               "first": lambda p: p == 1, "avoid_eighth": lambda p: p != 8}
    groups = {"pooled": roots, **{str(s): [m for m in roots if m["seed"] == s] for s in routes.MODELS}}
    for group, items in groups.items():
        cells = [[m for m in items if m["seed"] == s and m["group"] == price]
                 for s, price in product(routes.MODELS, PRICES)]
        cells = [cell for cell in cells if cell]
        row = dict(roots=len(items), by_price=dict(Counter(m["group"] for m in items)),
                   by_target=dict(Counter(m["target"]["zone"] for m in items)), effects={}, arms={})
        for metric, score in metrics.items():
            deltas = [[np.mean([int(score(table[m["id"], f, ARMS[0]]["placement"]))
                                - int(score(table[m["id"], f, ARMS[1]]["placement"])) for f in FUTURES])
                       for m in cell] for cell in cells]
            row["effects"][metric] = prior.stratified(deltas, f"upgrade-with-reserve-v1/{group}/{metric}")
        for arm in ARMS:
            branches = [table[m["id"], f, arm] for m in items for f in FUTURES]
            row["arms"][arm] = dict(games=len(branches), mean_rank=float(np.mean([
                np.mean([table[m["id"], f, arm]["placement"] for m in cell for f in FUTURES]) for cell in cells])),
                top4=sum(r["placement"] <= 4 for r in branches), first=sum(r["placement"] == 1 for r in branches),
                eighth=sum(r["placement"] == 8 for r in branches),
                completed_prefix=sum(r["delivery_failure"] is None for r in branches),
                failure=dict(Counter(r["delivery_failure"] for r in branches if r["delivery_failure"])),
                upgrades_next_turn=sum(m["root"]["turn"]+1 in table[m["id"], f, arm]["upgrade_turns"]
                                       for m in items for f in FUTURES))
        out[group] = row
    return out


def run():
    routes.torch.set_num_threads(2)
    engine, bank, catalog, weights, ref = post.inputs()
    protocol = OUT/"protocol.json"
    deps = (__file__, prior.__file__, routes.__file__, post.__file__, c.__file__, fnd.__file__, fnd.fork.__file__)
    routes.store.freeze(protocol, dict(build=ref["build"], native=ref["native"], weights=ref["weights"],
        train_bank=ref["replay_banks"]["warmstart"], scope="185 train-only Firestone sources; sealed holdout untouched",
        starts=STARTS, arena=ARENA, lobbies_per_model=HALLS, max_per_price_and_model=PER_PRICE, futures=FUTURES, arms=ARMS,
        source_sha256={Path(p).name: sha(Path(p)) for p in deps},
        eligibility="Same original ordinary T4–8 Tier 1 state, life at least 18, open berth, at most 24 past actions. "
                    "The same legal non-golden held minion or non-triple visible affordable purchase must be deployable "
                    "with positive native board stat gain whether leveling first or not. Rank by visible fixed strength "
                    "then lower cost then slot. Select by fixed seeded order without terminal data, one root per lobby.",
        design="Force live Upgrade once then the exact matched stabilizer versus the stabilizer without Upgrade. "
               "After both prefixes the same frozen greedy model controls all legal actions, except further Upgrade "
               "is unavailable in the fork turn for either arm. The next turn and later are fully unrestricted. "
               "Pair exact original state, RNG and seven train-only recorded opponent draws. Any delivery failure "
               "stays in assigned group and is counted.",
        inference="Difference in terminal rank, positive favors immediate upgrade. Equal mean of futures per independent "
                  "lobby, then equal represented seed and fee cells. Paired 95% bootstrap over original lobby roots. "
                  "Report both seeds, pooled, and actual next-turn autonomous Upgrade."))
    digest = sha(protocol)
    manifests = {}
    with patch.multiple(prior, OUT=OUT, HALLS=HALLS, PHASES={"confirm": (STARTS, PER_PRICE, FUTURES)},
                        eligible=eligible, key=key):
        for seed in routes.MODELS:
            model = c.load_policy(weights[seed][0], "cuda")
            manifests[seed] = prior.capture("confirm", seed, engine, model, bank, catalog, digest)
            del model
            locked = manifests[seed][0]
            if not locked["items"]:
                raise ValueError(f"No qualifying fresh roots for seed {seed}")
            print(seed, "locked", len(locked["items"]), "roots from", locked["availability"], flush=True)
    disjoint(manifests)
    roots, all_rows, receipts = [], [], {}
    for seed, (manifest, archive) in manifests.items():
        items = manifest["items"]
        roots.extend(items)
        model = c.load_policy(weights[seed][0], "cuda")
        for offset in range(0, len(items), 2):
            selected = items[offset:offset+2]
            cases = list(product(selected, FUTURES, ARMS))
            shard = OUT/"confirm"/"raw"/f"{seed}-{offset:02}.json.gz"
            expected = dict(protocol_sha256=digest, seed=seed, roots=[m["id"] for m in selected], rows=len(cases))
            rows = routes.replay_shard(shard, expected, lambda: rollout(engine, model, bank, catalog, archive, cases))
            if set(routes.index_pairs(rows)) != set(product(expected["roots"], FUTURES, ARMS)):
                raise ValueError("Incomplete paired terminal grid")
            all_rows.extend(rows)
            receipt = shard.with_suffix(".receipt.json")
            receipts[receipt.relative_to(OUT).as_posix()] = sha(receipt)
            print(seed, f"{offset + len(selected)}/{len(items)} roots complete", flush=True)
        del model
    evidence = dict(protocol_sha256=digest, roots=len(roots), terminal_games=len(all_rows), raw_receipts=receipts,
                    results=summarize(roots, routes.index_pairs(all_rows)))
    routes.store.freeze(OUT/"evidence.json", evidence)
    print("Complete:", evidence["roots"], "roots and", evidence["terminal_games"], "terminal games", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with run_lock(OUT):
        run()
