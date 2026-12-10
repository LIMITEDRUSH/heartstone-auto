"""Fork recruit decisions after a verified third-copy Triple Reward."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import evaluate_triple_controller37 as bridge
from report_post_triple37 import stratified


base, routes, c, L, np = bridge.base, bridge.routes, bridge.c, bridge.L, bridge.np
fnd, recruit = routes.fnd, routes.recruit
OUT = base.OUT.parent / "triple-reward-followup-v1"
SCAN, EXACT, ROUTE = tuple(range(401, 405)), tuple(range(801, 813)), tuple(range(901, 909))
FAMILIES = ("field_discovery", "buy_before_search", "clear_for_discovery")
CELLS = tuple(product(routes.MODELS, base.STRATA))


def key(*tokens):
    return fnd.keyed("triple-reward-followup-v1", *tokens)


def player_at(env, lane):
    return c.orjson.loads(env.save(lane))["game"]["players"][0]


def reward_hids(player, cid):
    return {h["hid"] for h in player["hand"] if h["item"].get("Spell", {}).get("card") == cid}


class Chain:
    def __init__(self, original, golden, reward):
        self.golden, self.reward = golden, reward
        self.old = {m["eid"] for m in base.own_minions(original) if m["card"] == golden}
        self.before_reward = None
        self.expected_reward = None
        self.reward_checked = False
        self.before_pick = None
        self.events = {}

    def observe(self, player):
        if "golden_eid" not in self.events:
            new = [m["eid"] for m in base.own_minions(player)
                   if m["golden"] and m["card"] == self.golden and m["eid"] not in self.old]
            if len(new) != 1:
                raise ValueError("Cannot identify the assigned purchase's new golden")
            self.events["golden_eid"] = new[0]
        if self.before_reward is not None and not self.reward_checked:
            new = reward_hids(player, self.reward)-self.before_reward
            if new or not player["pending"]:
                self.reward_checked = True
                if len(new) == 1:
                    self.expected_reward = next(iter(new))
        if self.before_pick is not None:
            new = [m["eid"] for m in base.own_minions(player)
                   if m["card"] == self.events["picked_cid"] and m["eid"] not in self.before_pick]
            if len(new) == 1:
                self.events["picked_eid"] = new[0]
            else:
                self.events["pick_entity_unresolved"] = True
            self.before_pick = None

    def record(self, player, action, step):
        if L.A_PLAY <= action < L.A_MAGNETIZE:
            slot = (action-L.A_PLAY)//L.N_POS+player.get("hand_page", 0)*L.N_HAND
            held = player["hand"][slot]
            if self.before_reward is None and held["item"].get("Minion", {}).get("eid") == self.events["golden_eid"]:
                self.before_reward = reward_hids(player, self.reward)
                self.events["golden_play_step"] = step
            spell = held["item"].get("Spell", {})
            if "reward_hid" not in self.events and spell.get("card") == self.reward and held["hid"] == self.expected_reward:
                self.events.update(reward_hid=held["hid"], reward_step=step, reward_tier=spell["data"])
        if L.A_CHOOSE <= action < L.A_PLAY and "reward_hid" in self.events and "picked_cid" not in self.events:
            pending = player["pending"][-1].get("Discover", {}) if player["pending"] else {}
            if pending.get("source") == self.reward and step == self.events["reward_step"]+1:
                picked = pending["options"][action-L.A_CHOOSE].get("Minion")
                if picked:
                    self.events.update(picked_cid=picked["card"], pick_step=step)
                    self.before_pick = {m["eid"] for m in base.own_minions(player)}


def actions_for(f, cards, mask, proposed, player, picked, catalog):
    if not f[L.F["pending"][0]]:
        return {}
    board, hand = [recruit._cards(cards, z) for z in ("board", "hand")]
    size = np.count_nonzero(board)
    page = player.get("hand_page", 0)*L.N_HAND
    slot = next((i for i, h in enumerate(player["hand"][page:page+L.N_HAND])
                 if h["item"].get("Minion", {}).get("eid") == picked), None)
    search = proposed == L.A_REFRESH or proposed > L.A_MOVE
    choices = {}
    if slot is not None:
        start = L.A_PLAY+slot*L.N_POS
        positions = np.flatnonzero(mask[start:start+L.N_POS])
        if size < L.N_BOARD and len(positions) and (search or proposed in (L.A_END, L.A_FREEZE)
                                                    or L.A_BUY <= proposed < L.A_SELL):
            choices["field_discovery"] = int(start+positions[-1])
        if size == L.N_BOARD and search:
            target = recruit._minion_score(recruit._rows(f, "hand")[slot, 9:], int(hand[slot]), catalog, board)
            weaker = [(recruit._minion_score(row, int(k), catalog, np.delete(board, i)), L.A_SELL+i)
                      for i, (k, row) in enumerate(zip(board, recruit._rows(f, "board"), strict=True))
                      if k and mask[L.A_SELL+i] and not row[5] and not row[-2] and not catalog.growth[int(k)]]
            if weaker and target >= min(weaker)[0]+3:
                choices["clear_for_discovery"] = min(weaker)[1]
    if size < L.N_BOARD and search:
        shop, rows = recruit._cards(cards, "shop"), recruit._rows(f, "shop")
        offers = [(recruit._minion_score(rows[i, 9:], int(k), catalog, board), -i)
                  for i, k in enumerate(shop) if k and rows[i, 1] and mask[L.A_BUY+i]
                  and np.count_nonzero(board == k)+np.count_nonzero(hand == k)<2]
        if offers:
            choices["buy_before_search"] = L.A_BUY-max(offers)[1]
    if any(a == proposed or not mask[a] for a in choices.values()):
        raise ValueError("Ineligible post-Discover action")
    return choices


def greedy(features, cards, mask, scores, catalog, traits, profile, tracker, allow_upgrade):
    return int(scores.argmax()), "frozen_policy"


def trunks(engine, model, bank, catalog, archive, configs, scan=False):
    original_install, original_choose, original_step = fnd.fork.install, base.choose, c.step
    lanes, stop, seen = {}, set(), {}
    arena = None

    def install(env, lane, seal, seats, filt):
        nonlocal arena
        arena = (env, seats, filt)
        m, future, arm = configs[lane]
        chain = Chain(seal["native"]["game"]["players"][0], m["golden_card"], catalog.by_id[base.REWARD]["cid"])
        lanes[m["id"], future, arm] = (lane, chain)
        return original_install(env, lane, seal, seats, filt)

    def step(env, live, actions, obs):
        if scan and stop:
            live[list(stop)] = False
            if not live.any():
                return [], None
        return original_step(env, live, actions, obs)

    def choose(m, arm, row, turn, f, cards, mask, scores, catalogue, traits, tracker):
        treatment = "neither" if arm == "neither" else "both"
        action, forced = original_choose(m, treatment, row, turn, f, cards, mask, scores, catalogue, traits, tracker)
        lane, chain = lanes[m["id"], row["future"], arm]
        row["chain"] = chain.events
        row.setdefault("intervened", False)
        if treatment == "both" and row["forced_buy"] and turn == m["root"]["turn"]:
            env, seats, filt = arena
            player = player_at(env, lane)
            chain.observe(player)
            picked = chain.events.get("picked_eid")
            options = actions_for(f, cards, mask, action, player, picked, catalog) if picked is not None else {}
            if scan:
                snapshots = seen.setdefault((m["id"], row["future"]), {})
                for family in options.keys() - snapshots.keys():
                    state, digest = fnd.snapshot_payload(env, lane, filt, seats)
                    native_mask = env.observe()["action_mask"][lane*c.WIDTH]
                    identity = f"{m['id']}.{row['future']}.{family}"
                    info = dict(id=identity, source_id=m["id"], native_seed=m["native_seed"], hall=m["hall"],
                                seed=m["seed"], group=m["group"], family=family, root=fnd.visible(f, cards, catalog, mask),
                                capture_future=row["future"], chain=dict(chain.events), step=row["actions"],
                                model_action=action, intervention_action=options[family], state_sha256=digest,
                                feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
                                effective_mask_sha256=c.array_sha(mask), native_mask_sha256=c.array_sha(native_mask))
                    snapshots[family] = (info, state)
            elif arm in options and not row["intervened"]:
                row.update(intervened=True, model_action=action, intervention_action=options[arm], step=row["actions"])
                action = options[arm]
            chain.record(player, action, row["actions"])
        if scan and (action == L.A_END or turn != m["root"]["turn"]):
            stop.add(lane)
        return action, forced

    aliases = {family: base.ARMS["both"] for family in FAMILIES}
    with patch.object(fnd.fork, "install", install), patch.object(base, "choose", choose), patch.object(c, "step", step), \
            patch.object(base, "ARMS", {**base.ARMS, **aliases}), patch.object(routes.coaching, "choose_action", greedy):
        rows = base.rollout(engine, model, bank, catalog, archive, configs)
    if scan and any("placement" in row for row in rows):
        raise ValueError("Outcomes must be absent from opportunity selection")
    return rows, seen


def exact(engine, model, bank, catalog, archive, configs):
    env = fnd.env_at(engine, len(configs), 1_938_000_000)
    seals = []
    for m, f, _ in configs:
        snap = fnd.fork.rerandomized_data(archive[m["id"]], m, 0)
        game = dict(snap["native"]["game"], rng={"s": [key("atomic-rng", m["id"], f, i) for i in range(4)]})
        seals.append(dict(snap, native=dict(snap["native"], game=game), sampler_seed=key("atomic-seats", m["id"], f)))
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in seals], [s["sampler_seed"] for s in seals])
    filt = c.action_filter(model, env.n_slots)
    active = np.ones(len(configs), bool)
    rows = [dict(id=m["id"], future=f, arm=a, root_sha=fnd.fork.install(env, i, s, seats, filt), actions=[])
            for i, ((m, f, a), s) in enumerate(zip(configs, seals, strict=True))]
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, active)
        masks, scores = c.policy_scores(model, obs, own, filt)
        for j, slot in enumerate(own):
            lane = int(slot)//c.WIDTH
            m, _, arm = configs[lane]
            row = rows[lane]
            f, cards, mask = obs["features"][slot], obs["cards"][slot], masks[j]
            allowed = scores[j].copy()
            if recruit._int(f[0], 20) == m["root"]["turn"]:
                allowed[L.A_UPGRADE] = -np.inf
            action = int(allowed.argmax())
            if not row["actions"]:
                a, b = m["model_action"], m["intervention_action"]
                fnd.root_check(dict(m, tempo_plan={"index": a}, growth_plan={"index": b}),
                               f, cards, mask, obs["action_mask"][slot], scores[j], catalog)
                options = actions_for(f, cards, mask, action, player_at(env, lane), m["chain"]["picked_eid"], catalog)
                if action != a or options.get(m["family"]) != b:
                    raise ValueError("Restored post-Discover action pair differs")
                action = b if arm == "intervene" else a
            if not mask[action]:
                raise ValueError("Post-Discover branch action failed the effective mask")
            actions[slot] = action
            row["actions"].append(action)
        filt.record(own, actions[own])
        ended, info = c.step(env, active, actions, obs)
        for lane in ended:
            row = rows[lane]
            row.update(placement=int(info["placement"][lane*c.WIDTH]), illegal=0, rejected=0,
                       action_trace_sha256=c.sha(c.canonical(row["actions"])))
        if not active.any():
            return rows
    raise ValueError("A post-Discover branch did not reach terminal")


def coverage(engine, bank, catalog, models, roots, archives, digest):
    directory = OUT / "coverage.json"
    archive = OUT / "exact-states.json.gz"
    if directory.exists():
        frozen = routes.read(directory)
        if frozen["protocol_sha256"] != digest or frozen["archive_sha256"] != routes.store.FINGERPRINT(archive):
            raise ValueError("Post-Discover coverage changed")
        return frozen["selected"], c.read_gz(archive)
    ledger, snapshots = [], []
    for seed in routes.MODELS:
        cases = list(product([m for m in roots if m["seed"] == seed], SCAN, ("both",)))
        rows, found = trunks(engine, models[seed], bank, catalog, archives[seed], cases, scan=True)
        for row in rows:
            options = found.get((row["id"], row["future"]), {})
            row["eligible"] = sorted(options)
            snapshots.extend(options.values())
        ledger.extend(rows)
    chosen, states, counts = [], {}, {}
    for family, (seed, group) in product(FAMILIES, CELLS):
        cell = [(m, s) for m, s in snapshots if (m["family"], m["seed"], m["group"]) == (family, seed, group)]
        unique = {}
        for item, state in sorted(cell, key=lambda pair: key("assign", pair[0]["id"])):
            unique.setdefault(item["native_seed"], (item, state))
        counts[f"{family}.{seed}.{group}"] = len(unique)
        for item, state in list(unique.values())[:2]:
            chosen.append(item)
            states[item["id"]] = state
    routes.store.freeze(directory, dict(protocol_sha256=digest, archive_sha256=c.gzip_write(archive, states),
                        selected=chosen, availability=counts, scan_paths=ledger))
    print(f"Coverage: {len(chosen)} decisions from {len(ledger)} outcome-blind trunks; {counts}", flush=True)
    return chosen, states


def batches(phase, cases_by_seed, digest, execute):
    rows = []
    for seed, cases in cases_by_seed.items():
        for offset in range(0, len(cases), 96):
            shard = OUT / phase / "raw" / f"{seed}-{offset:04d}.json.gz"
            batch = cases[offset:offset+96]
            coords = [(m["id"], f, a) for m, f, a in batch]
            receipt = dict(protocol_sha256=digest, phase=phase, seed=seed, rows=len(coords), coordinates=[list(x) for x in coords])
            recorded = routes.replay_shard(shard, receipt, lambda: execute(seed, batch))
            if set(routes.index_pairs(recorded)) != set(coords):
                raise ValueError("Post-Discover branch coordinates changed")
            rows.extend(recorded)
            print(f"{phase} {seed}: {offset+len(batch)}/{len(cases)} branches", flush=True)
    return routes.index_pairs(rows)


def effect(table, members, futures, left, right, name):
    cells = [[routes.pair_delta(table, r["id"], left, right, futures).mean() for r in members
              if (r["seed"], r["group"]) == (seed, group)] for seed, group in CELLS]
    return stratified([x for x in cells if x], name) if members else None


def run(mode):
    routes.torch.set_num_threads(2)
    old, old_digest, roots, archives, archive_shas = bridge.old_inputs()
    engine, bank, catalog, paths, foundation = bridge.post.inputs()
    if (old["native"], old["weights"], old["train_bank"]) != (foundation["native"], foundation["weights"],
                                                              foundation["replay_banks"]["warmstart"]):
        raise ValueError("Frozen experiment field changed")
    old_futures = {f for p in old["phases"].values() for f in p["futures"]} | set(bridge.FUTURES)
    if old_futures.intersection(SCAN+ROUTE):
        raise ValueError("Historical RNG streams overlap probe streams")
    protocol_path = OUT / "protocol.json"
    routes.store.freeze(protocol_path, dict(
        original_protocol_sha256=old_digest, archived_roots=archive_shas, train_bank=old["train_bank"],
        weights=old["weights"], native=old["native"],
        source_sha256={Path(p).name: routes.store.FINGERPRINT(Path(p)) for p in (__file__, bridge.__file__, base.__file__, c.__file__)},
        supporting_reports={p.parent.name: routes.store.FINGERPRINT(p) for p in
                            (bridge.OUT/"evidence.json", bridge.post.OUT/"path-diagnostics.json")},
        scan_futures=SCAN, exact_futures=EXACT, route_futures=ROUTE, families=FAMILIES,
        coverage="Original frozen upgrade-then-buy trunk, exact generated golden EID, resulting new reward HID and "
                 "native reward Discover choice; verify unique acquired picked entity. First qualifying ordinary "
                 "root-turn decision per family per stream. Stop before observing outcomes. Keyed selection up to "
                 "two unique source lobbies per seed-price cell, per family. Sparse cells stay sparse.",
        compare="Force one action against the exact frozen proposal and immediately resume matched frozen play "
                "under the original root-turn upgrade veto. Test (1) field the exact Discover pick vs spend, move, "
                "refresh, freeze or end; (2) buy highest visible-scoring affordable non-triple body with room vs "
                "move or refresh; (3) on full board, sell weakest non-golden/non-mission/non-growth minion at least "
                "three value below the visible pick vs move or refresh. No opponent-hidden features select actions.",
        route="Only test a family end to end if its exact-state effect has at least 6 source lobbies and its paired "
              "95% lower bound above zero. Compare its full route with frozen both and frozen neither on all 32 "
              "historical states using separate original-root streams, including all paths where it does not trigger.",
        inference="Positive is better placement, average paired streams within source lobby first, then stratified "
                  "percentile interval across represented seed-price cells. Diagnostic families and reused source "
                  "lobbies, no automatic training labels or sealed holdout access.",
    ))
    digest = routes.store.FINGERPRINT(protocol_path)
    models = {s: c.load_policy(paths[s][0], "cuda") for s in routes.MODELS}
    selected, snapshots = coverage(engine, bank, catalog, models, roots, archives, digest)
    if mode == "coverage":
        return
    table = batches("atomic", {s: list(product([m for m in selected if m["seed"] == s], EXACT, ("model", "intervene")))
                               for s in routes.MODELS}, digest,
                    lambda s, items: exact(engine, models[s], bank, catalog, snapshots, items))
    effects = {family: effect(table, [m for m in selected if m["family"] == family], EXACT, "intervene", "model",
                             f"after_reward.{family}") for family in FAMILIES}
    qualify = [family for family, e in effects.items() if e and e["independent_roots"] >= 6 and e["ci95"][0] > 0]
    routes.store.freeze(OUT / "atomic-evidence.json", dict(protocol_sha256=digest, effects=effects,
                        route_families=qualify, terminal_rows=len(table)))
    print(f"Atomic effects {effects}; route shortlist {qualify}", flush=True)
    if mode == "atomic":
        return
    result = {}
    if qualify:
        table = batches("route", {s: list(product([m for m in roots if m["seed"] == s], ROUTE, ("both", "neither", *qualify)))
                                  for s in routes.MODELS}, digest,
                        lambda s, items: trunks(engine, models[s], bank, catalog, archives[s], items)[0])
        for family in qualify:
            effects = {arm: effect(table, roots, ROUTE, family, arm, f"full_route.{family}.{arm}") for arm in ("both", "neither")}
            result[family] = dict(effects=effects, triggers=sum(table[m["id"], f, family]["intervened"]
                                  for m, f in product(roots, ROUTE)), futures=len(ROUTE), roots=len(roots),
                                  passed=all(e["ci95"][0] > 0 for e in effects.values()))
    routes.store.freeze(OUT / "route-evidence.json", dict(protocol_sha256=digest, families=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("coverage", "atomic", "run"))
    run(parser.parse_args().mode)
