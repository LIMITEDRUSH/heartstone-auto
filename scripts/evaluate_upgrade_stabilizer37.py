"""Paired train-only study of upgrade, buy a visible stabilizer, and deploy it."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import evaluate_post_triple37 as post
from report_post_triple37 import stratified


routes, c, L, np, fnd = post.routes, post.c, post.L, post.np, post.fnd
recruit, base = post.recruit, post.factorial
OUT = post.OUT.parent / "upgrade-stabilizer-route-v1"
ARMS = ("model", "upgrade", "buy-deploy", "upgrade-buy-deploy")
PHASES = {
    "pilot": ({19001: 2_035_000_000, 29003: 2_036_000_000}, 2, range(1, 5)),
    "confirm": ({19001: 2_037_000_000, 29003: 2_038_000_000}, 8, range(101, 113)),
}
HALLS = 104
CELLS = tuple(product(routes.MODELS, ("paid", "free")))


def key(*tokens):
    return fnd.keyed("upgrade-stabilizer-route-v1", *tokens)


def view(env, lane):
    return c.orjson.loads(env.save(lane))["game"]["players"][0]


def body(item, target):
    m = item.get("Minion", {})
    return m.get("eid") == target["eid"] and m.get("card") == target["cid"] and not m["golden"]


def purchased(player, target):
    return not any(s["sid"] == target["sid"] for s in player["shop"]) and any(
        body(h["item"], target) for h in player["hand"])


def deployed(player, target):
    return any(m["eid"] == target["eid"] and m["card"] == target["cid"] for m in player["board"])


def buy_action(player, target, mask):
    return next((L.A_BUY+i for i, slot in enumerate(player["shop"][:L.N_SHOP])
                 if slot["sid"] == target["sid"] and body(slot["item"], target) and mask[L.A_BUY+i]), None)


def play_action(player, target, mask):
    page = player.get("hand_page", 0)*L.N_HAND
    for i, hand in enumerate(player["hand"][page:page+L.N_HAND]):
        if body(hand["item"], target):
            start = L.A_PLAY+i*L.N_POS
            action = start+len(player["board"])
            return action if action < start+L.N_POS and mask[action] else None
    return None


def native_feasible(env, lane, target, upgrade):
    clone = env.game(lane)
    if upgrade:
        clone.step(0, L.A_UPGRADE)
    player = c.orjson.loads(clone.state_json())["players"][0]
    initial_power = sum(m["atk"]+m["hp"] for m in player["board"])
    buy = buy_action(player, target, clone.legal_mask(0))
    if buy is None or player["pending"] or player["gold"] < target["shown_cost"]:
        return False
    clone.step(0, buy)
    player = c.orjson.loads(clone.state_json())["players"][0]
    if not purchased(player, target) or player["pending"]:
        return False
    play = play_action(player, target, clone.legal_mask(0))
    if play is None:
        return False
    clone.step(0, play)
    after = c.orjson.loads(clone.state_json())["players"][0]
    return deployed(after, target) and not after["pending"] and sum(m["atk"]+m["hp"] for m in after["board"]) > initial_power


def eligible(env, lane, f, cards, mask, catalog):
    turn, tier, gold, price = (recruit._int(f[i], scale) for i, scale in ((0, 20), (10, 6), (7, 10), (11, 10)))
    board = recruit._cards(cards, "board")
    if (not 5 <= turn <= 8 or tier != 1 or not f[L.F["pending"][0]] or not mask[L.A_UPGRADE]
            or np.count_nonzero(board) >= L.N_BOARD or recruit._int(f[5], 40)+recruit._int(f[6], 20)<18):
        return None
    shop = recruit._cards(cards, "shop")
    rows = recruit._rows(f, "shop")
    candidates = []
    for j, card in enumerate(shop):
        if card and rows[j, 1] and not rows[j, 14] and mask[L.A_BUY+j]:
            cost = recruit._int(rows[j, 2], 5)
            if cost > 0 and gold-price >= cost:
                strength = recruit._minion_score(rows[j, 9:], int(card), catalog, board)
                candidates.append((strength, -cost, -j, int(card)))
    if not candidates:
        return None
    player = view(env, lane)
    if player["actions_this_turn"] > 30:
        return None
    copies = Counter(m["card"] for m in base.own_minions(player) if not m["golden"])
    for strength, cost, offset, card in sorted(candidates, reverse=True):
        slot = player["shop"][-offset]
        m = slot["item"].get("Minion")
        if m and m["card"] == card-1 and not m["golden"] and copies[card-1]<2:
            target = dict(sid=slot["sid"], eid=m["eid"], cid=m["card"], card=catalog.cards[card]["id"],
                          strength=float(strength), shown_cost=-cost, upgrade_price=price, buy=L.A_BUY-offset)
            if all(native_feasible(env, lane, target, up) for up in (False, True)):
                return target
    return None


def capture(phase, seed, engine, model, bank, catalog, digest):
    start, quota, _ = PHASES[phase]
    directory = OUT / phase
    path, archive = directory / f"roots-{seed}.json", directory / f"states-{seed}.json.gz"
    if path.exists():
        metadata = routes.read(path)
        if metadata["protocol_sha256"] != digest or metadata["archive_sha256"] != routes.store.FINGERPRINT(archive):
            raise ValueError("Stabilizer capture changed")
        return metadata, c.read_gz(archive)
    env = fnd.env_at(engine, HALLS, start[seed])
    seats = c.MappedSeats(env, bank, list(range(HALLS)), [start[seed]]*HALLS)
    filt = c.action_filter(model, env.n_slots)
    native = [c.orjson.loads(env.save(i)) for i in range(HALLS)]
    if any(s["index"] or any(p["previous_warband"] for p in s["game"]["players"]) for s in native):
        raise ValueError("Source halls must be fresh first episodes")
    ids = [s["game"]["seed"] for s in native]
    live = np.ones(HALLS, bool)
    current_t = np.zeros(HALLS, int)
    found = {}
    for _ in range(2500):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        for j, slot in enumerate(own):
            lane = int(slot)//c.WIDTH
            f, cards, mask = obs["features"][slot], obs["cards"][slot], masks[j]
            turn = current_t[lane] = recruit._int(f[0], 20)
            group = "free" if recruit._int(f[11], 10) == 0 else "paid"
            if (lane, group) in found or turn > 8:
                continue
            target = eligible(env, lane, f, cards, mask, catalog)
            if target is None:
                continue
            state, sha = fnd.snapshot_payload(env, lane, filt, seats)
            ident = f"{phase}.{seed}.{lane:03d}.t{turn}.{group}"
            found[lane, group] = (dict(id=ident, seed=seed, hall=lane, group=group, native_seed=ids[lane],
                root=fnd.visible(f, cards, catalog, mask), target=target, model_action=int(scores[j].argmax()), state_sha256=sha,
                feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards), effective_mask_sha256=c.array_sha(mask),
                native_mask_sha256=c.array_sha(obs["action_mask"][slot])), state)
        if (current_t[live] >= 9).all():
            break
        actions[own] = scores.argmax(1)
        filt.record(own, actions[own])
        c.step(env, live, actions, obs)
    else:
        raise ValueError("Capture did not leave turn 8")
    used, selected = set(), []
    counts = Counter(g for _, g in found)
    for group in ("paid", "free"):
        cell = [pair for (lane, g), pair in found.items() if lane not in used and g == group]
        chosen = sorted(cell, key=lambda pair: key("select", pair[0]["id"]))[:quota]
        selected.extend(chosen)
        used.update(m["hall"] for m, _ in chosen)
    states = {m["id"]: s for m, s in selected}
    recorded = dict(protocol_sha256=digest, phase=phase, seed=seed, items=[m for m, _ in selected], initial_native_seeds=ids,
                    availability=dict(counts), archive_sha256=c.gzip_write(archive, states))
    routes.store.freeze(path, recorded)
    return recorded, states


def branch_state(archive, m, future):
    snap = fnd.fork.rerandomized_data(archive[m["id"]], m, 0)
    game = dict(snap["native"]["game"], rng={"s": [key("native", m["id"], future, i) for i in range(4)]})
    return dict(snap, native=dict(snap["native"], game=game), sampler_seed=key("seats", m["id"], future))


def rollout(engine, model, bank, catalog, archive, configs):
    prefixes = {"model": (), "upgrade": ("upgrade",), "buy-deploy": ("buy", "deploy"),
                "upgrade-buy-deploy": ("upgrade", "buy", "deploy")}
    env = fnd.env_at(engine, len(configs), 2_039_000_000)
    prepared = [branch_state(archive, m, future) for m, future, _ in configs]
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in prepared], [s["sampler_seed"] for s in prepared])
    filt = c.action_filter(model, env.n_slots)
    live = np.ones(len(configs), bool)
    rows = [dict(id=m["id"], seed=m["seed"], group=m["group"], future=future, arm=arm,
                 root_sha=fnd.fork.install(env, i, s, seats, filt), actions=[], assigned=[], verified=[], delivery_failure=None,
                 target_purchase_tier=None, target_deploy_tier=None)
            for i, ((m, future, arm), s) in enumerate(zip(configs, prepared, strict=True))]
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        for j, slot in enumerate(own):
            lane = int(slot)//c.WIDTH
            meta, _, arm = configs[lane]
            target, root = meta["target"], meta["root"]
            row, prefix = rows[lane], prefixes[arm]
            f, cards, mask = obs["features"][slot], obs["cards"][slot], masks[j]
            turn, tier = recruit._int(f[0], 20), recruit._int(f[10], 6)
            action = int(scores[j].argmax())
            if not row["actions"]:
                fnd.root_check(dict(meta, tempo_plan={"index": target["buy"]}, growth_plan={"index": L.A_UPGRADE}),
                               f, cards, mask, obs["action_mask"][slot], scores[j], catalog)
                if action != meta["model_action"]:
                    raise ValueError("Restored model action differs")
            if (len(row["verified"]) < len(prefix) or row["target_deploy_tier"] is None) and turn == root["turn"]:
                player = view(env, lane)
                if purchased(player, target) and row["target_purchase_tier"] is None:
                    row["target_purchase_tier"] = tier
                if deployed(player, target):
                    row["target_deploy_tier"] = tier
                if len(row["verified"]) < len(row["assigned"]) and row["delivery_failure"] is None:
                    prev = row["assigned"][-1]
                    success = {"upgrade": tier == root["tier"]+1,
                               "buy": purchased(player, target), "deploy": deployed(player, target)}[prev]
                    if success:
                        row["verified"].append(prev)
                    else:
                        row["delivery_failure"] = f"{prev}_did_not_deliver"
                if len(row["assigned"]) < len(prefix) and row["delivery_failure"] is None:
                    assigned = prefix[len(row["assigned"])]
                    wanted = (L.A_UPGRADE if assigned == "upgrade" else buy_action(player, target, mask)
                              if assigned == "buy" else play_action(player, target, mask))
                    if assigned == "buy" and wanted is not None:
                        shown_cost = recruit._int(recruit._rows(f, "shop")[wanted-L.A_BUY, 2], 5)
                        if shown_cost > player["gold"]:
                            wanted = None
                    if wanted is None or not mask[wanted] or player["pending"]:
                        row["delivery_failure"] = f"{assigned}_not_legal_under_future"
                    else:
                        row["assigned"].append(assigned)
                        action = wanted
            elif len(row["verified"]) < len(prefix) and row["delivery_failure"] is None:
                row["delivery_failure"] = "recruitment_turn_closed"
            if not mask[action]:
                raise ValueError("Stabilizer rollout selected an invalid action")
            row["actions"].append(action)
            actions[slot] = action
        filt.record(own, actions[own])
        terminal, info = c.step(env, live, actions, obs)
        for lane in terminal:
            row = rows[lane]
            if len(row["verified"]) < len(prefixes[row["arm"]]) and not row["delivery_failure"]:
                raise ValueError("Missing audit of incomplete route")
            row.update(placement=int(info["placement"][lane*c.WIDTH]), illegal=0, rejected=0,
                       action_trace_sha256=c.sha(c.canonical(row["actions"])))
        if not live.any():
            return rows
    raise ValueError("A stabilizer branch did not finish")


def report(table, roots, futures, phase):
    outcomes = {"placement": lambda x: -x, "top4": lambda x: x<=4, "first": lambda x: x==1, "avoid_eighth": lambda x: x!=8}
    conditions = (("upgrade-buy-deploy", "model"), ("upgrade-buy-deploy", "buy-deploy"),
                  ("upgrade-buy-deploy", "upgrade"), ("upgrade", "model"), ("buy-deploy", "model"))
    cells = [[m for m in roots if (m["seed"], m["group"]) == cell] for cell in CELLS]
    rates, effects = {}, {}
    for name, outcome in outcomes.items():
        arm_values = {arm: {m["id"]: np.mean([outcome(table[m["id"], f, arm]["placement"]) for f in futures]) for m in roots}
                      for arm in ARMS}
        rates[name] = {a: float(np.mean([np.mean([values[m["id"]] for m in cell]) for cell in cells if cell]))
                       * (-1 if name == "placement" else 1)
                       for a, values in arm_values.items()}
        effects[name] = {}
        for a, b in conditions:
            values = [[arm_values[a][m["id"]]-arm_values[b][m["id"]] for m in cell] for cell in cells if cell]
            effects[name][f"{a}_vs_{b}"] = stratified(values, f"stabilizer.{phase}.{name}.{a}.{b}")
    delivery = {}
    for arm in ARMS:
        rows = [table[m["id"], f, arm] for m, f in product(roots, futures)]
        delivery[arm] = dict(terminal_rows=len(rows), failures=dict(Counter(x["delivery_failure"] for x in rows if x["delivery_failure"])),
                             purchased_tiers=dict(Counter(x["target_purchase_tier"] for x in rows if x["target_purchase_tier"] is not None)),
                             deployed_tiers=dict(Counter(x["target_deploy_tier"] for x in rows if x["target_deploy_tier"] is not None)))
    return dict(rates=rates, effects=effects, delivery=delivery, roots=len(roots), terminal_rows=len(table),
                by_cell={f"{s}.{g}": len(x) for (s,g),x in zip(CELLS,cells,strict=True)})


def cpu_check(engine, catalog):
    from evaluate_triple_controller37 import old_inputs

    _, _, roots, archives, _ = old_inputs()
    env = fnd.env_at(engine, len(roots), 2_039_000_000)
    for i, m in enumerate(roots):
        env.load(i, c.orjson.dumps(archives[m["seed"]][m["id"]]["native"]).decode())
    obs = env.observe()
    found = Counter()
    for i, m in enumerate(roots):
        slot = i*c.WIDTH
        offer = eligible(env, i, obs["features"][slot], obs["cards"][slot], obs["action_mask"][slot], catalog)
        if offer:
            found[m["seed"], m["group"]] += 1
    if not found:
        raise ValueError("CPU smoke found no legal buy/deploy prefix")
    print(f"CPU feasibility on {len(roots)} existing train-side pre-buy roots: {dict(found)}", flush=True)


def run(mode):
    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, ref = post.inputs()
    if mode == "cpu-check":
        cpu_check(engine, catalog)
        return
    protocol = OUT / "protocol.json"
    routes.store.freeze(protocol, dict(
        native=ref["native"], build=ref["build"], weights=ref["weights"], train_bank=ref["replay_banks"]["warmstart"],
        source_sha256={Path(p).name: routes.store.FINGERPRINT(Path(p)) for p in (__file__, post.__file__, c.__file__)},
        starts={name: dict(starts=starts, quota=quota, futures=list(futures)) for name,(starts,quota,futures) in PHASES.items()},
        arms=ARMS, halls_per_seed_phase=HALLS,
        eligibility="T5–8 ordinary tier-one recruit, life at least 18, no more than 30 past root-turn actions, open board slot, "
                    "effective legal Upgrade and enough remaining gold for actual positive displayed cost. Highest visible "
                    "stat/keyword score then lowest cost and position. Exact original non-triple shop SID/minion EID. "
                    "Outcome-blind native clone checks both prefixes consume the same offer and land "
                    "that EID on board with positive net attack+health. Exclude unresolved decisions during feasibility.",
        design="Independent pilot/confirm native lobbies, two checkpoints and paid/free costs, one root per lobby, "
               "keyed order and quota, freeze all routine eligibility before any terminal outcomes. Compare free frozen "
               "model, upgrade only, buy/deploy at current tier, upgrade then buy/deploy. All resume the same unrestricted "
               "frozen greedy policy immediately after assigned prefix, including upgrades or buying the target later. "
               "Unexpected delivery failures remain in assigned group and fall back to legal frozen play.",
        primary="On 12 fresh confirmation streams, mean terminal placement for upgrade-buy-deploy relative to both "
                "unrestricted frozen model and buy-deploy matched prefix. Positive means better placement. Average streams "
                "within native lobby then weight represented seed-price cells equally. Paired 10,000 draw root bootstrap. "
                "Report top-four, first, avoiding eighth, upgrade-only contrasts and entity landmark delivery.",
        scope="185 historical training replay opponents only, no candidate labels or sealed data. Firestone winner sequences "
              "supply candidate inspiration, not simulated outcomes or reconstructed data rows.",
    ))
    digest = routes.store.FINGERPRINT(protocol)
    phases = ("pilot",) if mode == "pilot" else ("pilot", "confirm")
    previous = post.previous_selected_seeds()
    folders = (post.OUT/"pilot", post.OUT/"confirm", post.OUT.parent/"post-upgrade-buy-v1")
    previous.update(m["native_seed"] for d in folders for p in d.glob("roots-*.json") for m in routes.read(p)["items"])
    roots, archives, result, receipts = {}, {}, {}, {}
    for phase, seed in product(phases, routes.MODELS):
        model = c.load_policy(paths[seed][0], "cuda")
        m, archive = capture(phase, seed, engine, model, bank, catalog, digest)
        current = set(m["initial_native_seeds"])
        if len(current) != HALLS or current & previous:
            raise ValueError("New stabilizer lobbies overlap earlier roots")
        previous.update(current)
        roots[phase, seed], archives[phase, seed] = m["items"], archive
        print(f"{phase} {seed}: locked {len(m['items'])} from {m['availability']}", flush=True)
    for phase in phases:
        rows, members = [], []
        futures = PHASES[phase][2]
        for seed in routes.MODELS:
            model = c.load_policy(paths[seed][0], "cuda")
            items = roots[phase, seed]
            members.extend(items)
            for offset in range(0, len(items), 2):
                part = items[offset:offset+2]
                cases = list(product(part, futures, ARMS))
                shard = OUT/phase/"raw"/f"{seed}-{offset:02d}.json.gz"
                expected = dict(protocol_sha256=digest, seed=seed, phase=phase, rows=len(cases), roots=[m["id"] for m in part])
                batch = routes.replay_shard(shard, expected, lambda: rollout(engine, model, bank, catalog, archives[phase, seed], cases))
                if set(routes.index_pairs(batch)) != set(product(expected["roots"], futures, ARMS)):
                    raise ValueError("Missing or mismatched stabilizer fork")
                rows.extend(batch)
                rpath = shard.with_suffix(".receipt.json")
                receipts[rpath.relative_to(OUT).as_posix()] = routes.store.FINGERPRINT(rpath)
                print(f"{phase} {seed}: {offset+len(part)}/{len(items)} roots", flush=True)
        if len(members) < 4:
            raise ValueError("Very sparse source pool did not support the locked comparison")
        result[phase] = report(routes.index_pairs(rows), members, futures, phase)
    routes.store.freeze(OUT/f"{mode}-evidence.json", dict(protocol_sha256=digest, raw_receipts=receipts, outcomes=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu-check", "pilot", "run"))
    run(parser.parse_args().mode)
