"""Paired terminal forks after a verified third-copy purchase on the 37.2 train field."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import evaluate_transition_followup37 as followup
import evaluate_triple_upgrade37 as factorial
import test_upgrade_routes37 as routes


fnd, c, L, np = routes.fnd, routes.c, routes.L, routes.np
recruit, coaching = routes.recruit, routes.coaching
OUT = routes.OUT.parent / "transition-followup" / "post-triple-upgrade-v1"
HALLS = 192
PHASES = {
    "pilot": dict(starts={19001: 1_932_000_000, 29003: 1_933_000_000}, quota=2,
                  futures=tuple(range(1, 5))),
    "confirm": dict(starts={19001: 1_934_000_000, 29003: 1_935_000_000}, quota=8,
                    futures=tuple(range(101, 117))),
}
ARM_MAP = {"up-model": (True, False, True), "defer-model": (False, False, True),
           "up-growth": (True, True, True), "defer-growth": (False, True, True),
           "up-atomic": (True, False, False), "defer-atomic": (False, False, False)}
ARMS = tuple(ARM_MAP)[:4]
ATOMIC_ARMS = tuple(ARM_MAP)[4:]
ATOMIC_FUTURES = tuple(range(301, 317))


def key(*tokens):
    return fnd.keyed("post-triple-upgrade-v1", *tokens)


def inputs():
    """Load the exact archived train bank and both historical weights only."""
    direct = c.direct
    engine = direct.run.exam.full_environment()
    foundation = routes.read(fnd.OUT / "protocol.json")
    if (engine.game_version(), engine.build_info()["source_hash"]) != (foundation["build"], foundation["native"]):
        raise ValueError("Simulator differs from the frozen curriculum")
    paths = {seed: direct.get_weight("original", seed, routes.prior.BUDGET) for seed in routes.MODELS}
    if {str(seed): value[1] for seed, value in paths.items()} != foundation["weights"]:
        raise ValueError("Training-seed checkpoint has changed")
    provenance = foundation["replay_banks"]["warmstart"]
    bank_path = direct.pilot.DATA / "banks/train.json"
    routes.store.old.expect_sha(bank_path, provenance["bank_sha256"])
    raw = routes.read(bank_path)
    sources = set(raw["source_games"])
    if (raw["role"] != "train" or raw["build"] != 258741 or len(sources) != provenance["source_games"]
            or len(raw["rows"]) != provenance["boards"]
            or any(r["game"] not in sources or r["split"] != "train" for r in raw["rows"])):
        raise ValueError("Training role, build, source count or row count failed verification")
    catalog_data = c.orjson.loads(engine.catalog_json())
    bank, info = direct.exam.diag.load_exam(bank_path, catalog_data)
    if info["rejected"] or info["unique_boards"] != provenance["boards"]:
        raise ValueError("Training bank failed native readback")
    catalog = recruit.RecruitCatalog(catalog_data)
    catalog.by_id = {card["id"]: card for card in catalog.cards.values()}
    return engine, bank, catalog, paths, foundation


def protocol(foundation):
    dependencies = (Path(__file__), Path(__file__).with_name("report_post_triple37.py"),
                    Path(followup.__file__), Path(factorial.__file__), Path(routes.__file__),
                    Path(fnd.__file__), Path(fnd.fork.__file__), Path(c.__file__), Path(coaching.__file__))
    spec = dict(
        native=foundation["native"], build=foundation["build"], weights=foundation["weights"],
        train_bank=foundation["replay_banks"]["warmstart"],
        prior_factorial_sha256=routes.store.FINGERPRINT(factorial.OUT / "protocol.json"),
        source_sha256={p.name: routes.store.FINGERPRINT(p) for p in dependencies},
        halls_per_seed_phase=HALLS, phases=PHASES, arms=ARM_MAP, atomic_futures=ATOMIC_FUTURES,
        capture="Run the frozen greedy policy in fresh native lobbies through turn 8. Force at most "
                "one purchase in each lobby. At the first ordinary T5–8 tier-one decision with life >=18, "
                "at most 30 prior turn decisions, an affordable legal upgrade and affordable legal third "
                "copy, buy the lowest legal slot with exactly two visible owned normal copies confirmed by "
                "native state. Verify that actual native batch purchase created a golden. Capture only the "
                "very next learner decision with the same turn/tier, ordinary recruit choice, effective/legal "
                "upgrade and a distinct non-upgrade action. The latter is highest ranked by the frozen model "
                "with upgrade masked. End turn and position changes are eligible ordinary actions. "
                "Stratify by post-purchase upgrade price paid/free; take key-sorted lobbies within each cell. "
                "All selected data and both action choices precede outcome rollouts.",
        treatment="Primary four arms force immediate Upgrade or the same locked visible non-upgrade action "
                  "in both continuation profiles. All arms suppress subsequent root-turn upgrade. At later "
                  "turns the paired policy is free to upgrade. Growth uses the existing visible reserve rule "
                  "and assistant for elapsed turns 0–4, then resumes the same frozen model. Atomic arms force "
                  "only step one and then permit every action allowed by the same frozen model and native masks. "
                  "Elapsed turn thresholds use each branch's current turn; no branch receives future state.",
        pairing="All arms for a root/future restore the same verified native bytes and external counters after "
                "rerandomizing only a fresh independent RNG state and opponent draw key. Later stream consumption "
                "can diverge. Terminal rank has lower-is-better convention; paired effects are positive for up.",
        analysis="Pilot lobbies/streams are engineering only. Report full confirm set using last 12 futures, "
                 "average within native lobby first, equally weight four seed-price cells, and bootstrap "
                 "10,000 resamples stratified by these cells. Report marginal and stratum effects for placement, "
                 "top four, first, and eighth. Screen the first 4 futures of each confirm root for either matched "
                 "direction with mean advantage >=0.25 places and at least 2 wins in both profiles. "
                 "Atomic shortlist requires same direction, mean advantage >=0.50 and positive in both halves "
                 "of the 12 confirm streams in both primary profiles. Select at most two per seed-price cell "
                 "ordered by the smaller of the two matched advantages then locked root ID. "
                 "Atomic preference requires >=0.50-place advantage, paired percentile 95% lower bound >0, "
                 "positive means in both eight-future halves, and one-sided exact conditional sign test with "
                 "Holm 0.05 familywise cutoff across all shortlisted roots. These are direct labels only for "
                 "the common root's two chosen actions and put both directions through the same gates.",
        scope="Frozen original curriculum; only 185 local training replay sources. No sealed holdout access or play.",
    )
    routes.store.freeze(OUT / "protocol.json", spec)
    return routes.store.FINGERPRINT(OUT / "protocol.json")


def triple_offer(env, hall, f, cards, mask, catalog):
    turn, gold, tier, price = (recruit._int(f[i], scale) for i, scale in ((0, 20), (7, 10), (10, 6), (11, 10)))
    if not (5 <= turn <= 8 and tier == 1 and f[L.F["pending"][0]] and mask[L.A_UPGRADE]
            and recruit._int(f[5], 40) + recruit._int(f[6], 20) >= 18):
        return None
    owned = Counter(int(k) for z in ("board", "hand") for k in recruit._cards(cards, z) if k)
    shop = recruit._rows(f, "shop")
    candidates = [(i, int(k)) for i, k in enumerate(recruit._cards(cards, "shop"))
                  if k and owned[int(k)] == 2 and shop[i, 1] and not shop[i, 14]
                  and mask[L.A_BUY + i] and gold >= price + recruit._int(shop[i, 2], 5)]
    if not candidates:
        return None
    native = c.orjson.loads(env.save(hall))["game"]["players"][0]
    if native["actions_this_turn"] > 30:
        return None
    for i, card in candidates:
        offer = native["shop"][i]["item"].get("Minion")
        golden_id = catalog.cards[card]["golden_id"]
        if (golden_id and offer and offer["card"] == card - 1 and not offer["golden"]
                and sum(m["card"] == card - 1 and not m["golden"] for m in factorial.own_minions(native)) == 2):
            golden = catalog.by_id[golden_id]["cid"]
            return dict(turn=turn, base_id=catalog.cards[card]["id"], golden_id=golden_id, golden_cid=golden,
                        old_golden=factorial.golden_count(native, golden), action=L.A_BUY + i,
                        buy_price=recruit._int(shop[i, 2], 5), pre_gold=gold, pre_upgrade_price=price)
    return None


def non_upgrade(scores):
    alternative = scores.copy()
    alternative[L.A_UPGRADE] = -np.inf
    return int(alternative.argmax()) if np.isfinite(alternative).any() else None


def capture(phase, seed, engine, model, bank, catalog, digest):
    spec = PHASES[phase]
    destination = OUT / phase
    manifest_path = destination / f"roots-{seed}.json"
    archive_path = destination / f"states-{seed}.json.gz"
    if manifest_path.exists():
        manifest = routes.read(manifest_path)
        if manifest["protocol_sha256"] != digest or manifest["state_archive"] != routes.store.FINGERPRINT(archive_path):
            raise ValueError("State archive or protocol mismatch")
        return manifest, c.read_gz(archive_path)
    start = spec["starts"][seed]
    env = fnd.env_at(engine, HALLS, start)
    seats = c.MappedSeats(env, bank, list(range(HALLS)), [start] * HALLS)
    filt = c.action_filter(model, env.n_slots)
    native_seeds = []
    for hall in range(HALLS):
        saved = c.orjson.loads(env.save(hall))
        if saved["index"] or any(p["previous_warband"] for p in saved["game"]["players"]):
            raise ValueError("Source is not a fresh native lobby")
        native_seeds.append(saved["game"]["seed"])
    live = np.ones(HALLS, bool)
    seen_turn = np.zeros(HALLS, dtype=int)
    found, pending, attempted = {}, {}, set()
    dropped = Counter()
    for _ in range(2000):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        chosen = scores.argmax(1)
        for j, slot in enumerate(own):
            hall = int(slot) // c.WIDTH
            f, cards, mask = obs["features"][slot], obs["cards"][slot], masks[j]
            turn = seen_turn[hall] = recruit._int(f[0], 20)
            if hall in pending:
                purchase = pending.pop(hall)
                native = c.orjson.loads(env.save(hall))["game"]["players"][0]
                golden = purchase["golden_cid"]
                if factorial.golden_count(native, golden) <= purchase["old_golden"]:
                    dropped["golden_missing"] += 1
                    continue
                alternative = non_upgrade(scores[j])
                if (turn != purchase["turn"] or recruit._int(f[10], 6) != 1 or not f[L.F["pending"][0]]
                        or not mask[L.A_UPGRADE] or alternative is None):
                    dropped["post_buy_eligibility"] += 1
                    continue
                if not (obs["action_mask"][slot, [L.A_UPGRADE, alternative]]).all():
                    raise ValueError("Effective intervention disagrees with native root mask")
                state, state_sha = fnd.snapshot_payload(env, hall, filt, seats)
                price = recruit._int(f[11], 10)
                group = "free" if price == 0 else "paid"
                identity = f"{phase}.{seed}.{hall:03d}.t{turn}.{group}"
                detail = routes.prior.action_detail(alternative, f, cards, catalog)
                golden_eids = [m["eid"] for m in factorial.own_minions(native) if m["card"] == golden and m["golden"]]
                found[hall] = (dict(
                    id=identity, phase=phase, seed=seed, hall=hall, native_seed=native_seeds[hall],
                    group=group, purchase=dict(purchase, golden_after=len(golden_eids), golden_eids=golden_eids),
                    root=fnd.visible(f, cards, catalog, mask), upgrade_price=price,
                    post_upgrade_gold=recruit._int(f[7], 10)-price, alternative=detail,
                    first_model_action=int(chosen[j]), model_preference_gap=float(scores[j, L.A_UPGRADE]-scores[j, alternative]),
                    state_sha256=state_sha, feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
                    effective_mask_sha256=c.array_sha(mask), native_mask_sha256=c.array_sha(obs["action_mask"][slot]),
                    observation=dict(features=f.tolist(), cards=cards.tolist(), mask=mask.tolist()),
                ), state)
            elif hall not in attempted:
                buy = triple_offer(env, hall, f, cards, mask, catalog)
                if buy is not None:
                    attempted.add(hall)
                    pending[hall] = buy
                    chosen[j] = buy["action"]
        if (seen_turn[live] >= 9).all():
            break
        filt.record(own, chosen)
        actions[own] = chosen
        c.step(env, live, actions, obs)
    else:
        raise ValueError("Capture did not leave turn eight")
    available = Counter(m["group"] for m, _ in found.values())
    chosen = []
    for group in ("paid", "free"):
        eligible = sorted((pair for pair in found.values() if pair[0]["group"] == group),
                          key=lambda pair: key("select", pair[0]["id"]))
        if len(eligible) < spec["quota"]:
            raise ValueError(f"{phase}/{seed}: only {available} eligible roots from {len(attempted)} buys")
        chosen.extend(eligible[:spec["quota"]])
    archive = {m["id"]: state for m, state in chosen}
    manifest = dict(protocol_sha256=digest, phase=phase, seed=seed, hall_batch_seed=start,
                    all_native_seeds=native_seeds, attempted=len(attempted), dropped=dict(dropped),
                    available=dict(available), items=[m for m, _ in chosen],
                    state_archive=c.gzip_write(archive_path, archive))
    routes.store.freeze(manifest_path, manifest)
    return manifest, archive


def pair_seal(state, meta, future):
    seal = fnd.fork.rerandomized_data(state, meta, 0)
    rng = {"s": [key("native", meta["id"], future, j) for j in range(4)]}
    native = dict(seal["native"], game=dict(seal["native"]["game"], rng=rng))
    return dict(seal, native=native, sampler_seed=key("seats", meta["id"], future))


def continuation(assisted, embargo, elapsed, f, cards, mask, scores, catalog, traits, tracker):
    if embargo and elapsed == 0:
        mask, scores = mask.copy(), scores.copy()
        mask[L.A_UPGRADE] = False
        scores[L.A_UPGRADE] = -np.inf
    if assisted and elapsed < coaching.HORIZON["growth"]:
        return coaching.choose_action(f, cards, mask, scores, catalog, traits, "growth", tracker,
                                      allow_upgrade=elapsed > 0 and followup.reserve_after_level(f, cards))
    return int(scores.argmax()), "frozen_policy"


def rollout(engine, model, bank, catalog, archive, configs):
    env = fnd.env_at(engine, len(configs), 1_936_000_000)
    seals = [pair_seal(archive[m["id"]], m, future) for m, future, _ in configs]
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in seals], [s["sampler_seed"] for s in seals])
    filt = c.action_filter(model, env.n_slots)
    traits = coaching.card_traits(catalog)
    live = np.ones(len(configs), bool)
    trackers = [dict(turn=0, leveled=False, refreshes=0, positioned=False) for _ in configs]
    rows = [dict(id=m["id"], future=future, arm=arm, seed=m["seed"], group=m["group"],
                 root_sha=fnd.fork.install(env, lane, seal, seats, filt),
                 rng_sha256=c.sha(c.canonical(seal["native"]["game"]["rng"])),
                 opponent_draw_seed=seal["sampler_seed"], actions=[], events=[], combats={}, root_end=None,
                 first_later_upgrade=None, assistant_overrides=0, root_upgrade_retries=0)
            for lane, ((m, future, arm), seal) in enumerate(zip(configs, seals, strict=True))]
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        for j, slot in enumerate(own):
            lane = int(slot) // c.WIDTH
            meta, _, arm = configs[lane]
            upgrade, assisted, embargo = ARM_MAP[arm]
            row, tracker = rows[lane], trackers[lane]
            f, cards, mask = obs["features"][slot], obs["cards"][slot], masks[j]
            turn = recruit._int(f[0], 20)
            root_turn = meta["root"]["turn"]
            elapsed = turn - root_turn
            tier, gold = recruit._int(f[10], 6), recruit._int(f[7], 10)
            step = len(row["actions"])
            proposed = int(scores[j].argmax())
            if turn != tracker["turn"]:
                if 0 < elapsed <= 2:
                    game = c.orjson.loads(env.save(lane))["game"]
                    row["combats"].update(routes.prior.latest_combat(game, root_turn))
                tracker.update(turn=turn, leveled=False, refreshes=0, positioned=False)
            if step == 0:
                alt = meta["alternative"]["index"]
                fnd.root_check(dict(meta, tempo_plan={"index": alt}, growth_plan={"index": L.A_UPGRADE}),
                               f, cards, mask, obs["action_mask"][slot], scores[j], catalog)
                if elapsed or proposed != meta["first_model_action"] or non_upgrade(scores[j]) != alt:
                    raise ValueError("Root action scores changed in paired restoration")
                action, reason = (L.A_UPGRADE if upgrade else alt), "assigned_root_action"
            else:
                action, reason = continuation(assisted, embargo, elapsed, f, cards, mask,
                                              scores[j], catalog, traits, tracker)
                if elapsed == 0 and proposed == L.A_UPGRADE:
                    row["root_upgrade_retries"] += 1
                if action == L.A_UPGRADE and row["first_later_upgrade"] is None:
                    row["first_later_upgrade"] = dict(turn=turn, step=step, tier=tier, gold=gold)
            if not mask[action] or (step and embargo and elapsed == 0 and action == L.A_UPGRADE):
                raise ValueError(f"Illegal or prohibited action {action} at {meta['id']}")
            if elapsed == 0 and action == L.A_END:
                row["root_end"] = dict(gold=gold, tier=tier, board_size=int(np.count_nonzero(recruit._cards(cards, "board"))))
            permitted_model = non_upgrade(scores[j]) if (embargo and elapsed == 0 and proposed == L.A_UPGRADE) else proposed
            override = bool(step and assisted and elapsed < 5 and action != permitted_model)
            row["assistant_overrides"] += int(override)
            if elapsed <= 1 or override or action == L.A_UPGRADE:
                event = routes.prior.action_detail(action, f, cards, catalog)
                # Later overrides retain enough visible context to formulate a separate fork.
                event.update(turn=turn, step=step, tier=tier, gold=gold, reason=reason, model_action=permitted_model)
                if override:
                    event["model_alternative"] = routes.prior.action_detail(permitted_model, f, cards, catalog)
                    event["board_size"] = int(np.count_nonzero(recruit._cards(cards, "board")))
                row["events"].append(event)
            row["actions"].append(action)
            tracker["leveled"] |= action == L.A_UPGRADE
            tracker["refreshes"] += int(action == L.A_REFRESH)
            tracker["positioned"] |= action > L.A_MOVE
            actions[slot] = action
        filt.record(own, actions[own])
        stopped, info = c.step(env, live, actions, obs)
        for lane in stopped:
            row = rows[lane]
            placement = int(info["placement"][lane*c.WIDTH])
            row.update(placement=placement, reward=1-2*(placement-1)/7, illegal=0, rejected=0,
                       action_trace_sha256=c.sha(c.canonical(row["actions"])))
        if not live.any():
            return rows
    raise ValueError("Paired continuation did not reach native terminal")


def previous_selected_seeds():
    folders = (routes.OUT, routes.OUT / "stabilized", OUT.parent / "route-test",
               factorial.OUT / "pilot", factorial.OUT / "confirm")
    prior = {m["native_seed"] for folder in folders for path in folder.glob("roots-*.json")
             for m in routes.read(path)["items"]}
    # The earlier training-only root manifest supplies a disjointness check without opening any exam file.
    prior.update(m["native_seed"] for m in routes.read(fnd.OUT / "warmstart-manifest.json")["items"])
    return prior


def batches(phase, seed, engine, model, bank, catalog, roots, archive, digest, futures, arms):
    for offset in range(0, len(roots), 2):
        subset = roots[offset:offset+2]
        configs = list(product(subset, futures, arms))
        shard = OUT / phase / "raw" / f"{seed}-{offset:02d}.json.gz"
        receipt = dict(protocol_sha256=digest, seed=seed, phase=phase, rows=len(configs),
                       roots=[m["id"] for m in subset])
        rows = routes.replay_shard(shard, receipt, lambda: rollout(engine, model, bank, catalog, archive, configs))
        table = routes.index_pairs(rows)
        if len(table) != len(configs):
            raise ValueError("Incomplete paired receipt")
        print(f"{phase} {seed}: completed {offset + len(subset)}/{len(roots)} roots", flush=True)


def run(mode):
    from report_post_triple37 import finish, shortlist

    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, foundation = inputs()
    digest = protocol(foundation)
    phases = ("pilot", "confirm") if mode == "run" else ("pilot",)
    previous = previous_selected_seeds()
    roots, archives = {}, {}
    for phase, seed in product(phases, routes.MODELS):
        model = c.load_policy(paths[seed][0], "cuda")
        manifest, archive = capture(phase, seed, engine, model, bank, catalog, digest)
        current = set(manifest["all_native_seeds"])
        if len(current) != HALLS or current & previous:
            raise ValueError("Capture overlaps a previous source lobby")
        previous |= current
        roots[phase, seed], archives[phase, seed] = manifest["items"], archive
        print(f"{phase} {seed}: selected {len(manifest['items'])}, available {manifest['available']}, "
              f"dropped {manifest['dropped']}", flush=True)
    for phase, seed in product(phases, routes.MODELS):
        model = c.load_policy(paths[seed][0], "cuda")
        batches(phase, seed, engine, model, bank, catalog, roots[phase, seed], archives[phase, seed],
                digest, PHASES[phase]["futures"], ARMS)
    if mode == "run":
        picks = shortlist(digest, roots)
        for seed in routes.MODELS:
            selected = {p["id"] for p in picks if p["seed"] == seed}
            subset = [m for m in roots["confirm", seed] if m["id"] in selected]
            if subset:
                model = c.load_policy(paths[seed][0], "cuda")
                batches("atomic", seed, engine, model, bank, catalog, subset, archives["confirm", seed],
                        digest, ATOMIC_FUTURES, ATOMIC_ARMS)
        routes.torch.cuda.synchronize()
        finish(digest, roots, picks)
    print("All requested paired continuations reached native terminals", flush=True)


if __name__ == "__main__":
    # Ensure this unqualified import resolves to the same instance when run as a script.
    import sys

    sys.modules["evaluate_post_triple37"] = sys.modules[__name__]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "run"))
    run(parser.parse_args().mode)
