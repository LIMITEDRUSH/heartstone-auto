"""Test the immediate third-copy purchase after a real Upgrade under raw model continuation."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import evaluate_post_triple37 as post
import report_post_triple37 as stats


routes, c, L, np, fnd = post.routes, post.c, post.L, post.np, post.fnd
base, recruit = post.factorial, post.recruit
OUT = post.OUT.parent / "post-upgrade-buy-v1"
STARTS = {19001: 2_015_000_000, 29003: 2_016_000_000}
ARENA, HALLS = 2_017_000_000, 192
FUTURES = tuple(range(1201, 1213))
ARMS, PRICES = ("buy-now", "alternative-now"), ("paid", "free")
QUOTAS = {"model-declines": 6, "model-buys": 2}


def key(*tokens):
    return fnd.keyed("post-upgrade-buy-v1", *tokens)


def protocol(reference):
    sources = (Path(__file__), Path(post.__file__), Path(stats.__file__), Path(base.__file__),
               Path(c.__file__), Path(fnd.__file__), Path(fnd.fork.__file__), Path(routes.__file__))
    spec = dict(
        build=reference["build"], native=reference["native"], weights=reference["weights"],
        train_bank=reference["replay_banks"]["warmstart"], native_starts=STARTS, fork_arena=ARENA,
        halls_per_seed=HALLS, arms=ARMS, futures=FUTURES, roots_per_seed_price=QUOTAS,
        source_sha256={p.name: routes.store.FINGERPRINT(p) for p in sources},
        capture="First episode, original frozen greedy policy until its first T5–8 ordinary tier-one "
                "decision with legal Upgrade, life at least 18, at most 30 prior turn actions and an "
                "affordable legal third normal copy with exactly two matching visible owned copies. "
                "Require enough gold for both actions. Deliver one actual native Upgrade. Capture the "
                "very next learner decision only if still on the same recruit turn, at tier two, and "
                "the original normal ShopSlot and minion entity survive as a legal purchase. Snapshot "
                "before observing any branch outcome. Deterministic seed-keyed selection within each "
                "checkpoint × immediate Upgrade price × raw-model action cell. Sparse cells stay sparse.",
        intervention="From the exact post-Upgrade state, buy the original shop entity or take the raw "
                     "greedy alternative chosen with just that action excluded from the unmodified policy "
                     "scores. Both arms freely follow the same raw masked frozen model after step one, "
                     "including buying the original entity in a later decision. Verify consumption of "
                     "the original shop entity and creation of a new native golden entity in Buy-Now.",
        pairing="Each pair starts with identical native bytes, opponent bookkeeping and action-filter "
                "counters, after independently keyed replacement of native RNG and seat draw stream for "
                "each lobby and future. Each branch reaches an actual terminal. The two paths may "
                "consume random draws differently after the first action.",
        primary="Terminal placement improvement for Buy-Now when the raw model actually declines the "
                "buy on the common root. Average futures within native lobby, then equally weight "
                "represented checkpoint-price cells. 10,000 root-bootstrap resamples within each cell. "
                "Report root and matched-pair counts and show all cells. Already-buying roots are a "
                "descriptive buy-removal comparison, because Buy-Now follows their greedy default.",
        secondary="Top four, first, avoiding eighth, root-turn purchase crossover, and descriptive "
                  "groups by initial Upgrade price, checkpoint, recruit turn and alternative action kind.",
        scope="Two fixed parent checkpoints and 185 train replay sources. No training, label export, "
              "validation board data or sealed holdout access.")
    path = OUT / "protocol.json"
    routes.store.freeze(path, spec)
    return routes.store.FINGERPRINT(path)


def player(env, lane):
    return c.orjson.loads(env.save(lane))["game"]["players"][0]


def identify_offer(env, lane, offer):
    before = player(env, lane)
    slot = before["shop"][offer["action"] - L.A_BUY]
    target = slot["item"]["Minion"]
    owned_eids = sorted(m["eid"] for m in base.own_minions(before)
                        if m["card"] == target["card"] and not m["golden"])
    if len(owned_eids) != 2 or target["golden"] or before["tier"] != 1:
        raise ValueError("Source does not contain two owned copies and the original third-copy offer")
    return dict(offer, original_shop_sid=slot["sid"], original_minion_eid=target["eid"],
                target_native_card=target["card"], owned_eids=owned_eids)


def same_shop_action(after, target):
    for i, slot in enumerate(after["shop"][:L.N_SHOP]):
        if slot["sid"] != target["original_shop_sid"]:
            continue
        minion = slot["item"].get("Minion")
        if (minion and minion["eid"] == target["original_minion_eid"]
                and minion["card"] == target["target_native_card"] and not minion["golden"]):
            return L.A_BUY + i
    return None


def golden_entities(current, native_card):
    return {m["eid"] for m in base.own_minions(current) if m["card"] == native_card and m["golden"]}


def owned_normal_entities(current, native_card):
    return sorted(m["eid"] for m in base.own_minions(current) if m["card"] == native_card and not m["golden"])


def confirm_purchase(before, after, target):
    before_target = same_shop_action(before, target)
    new_goldens = golden_entities(after, target["golden_cid"]) - golden_entities(before, target["golden_cid"])
    copy_eids = owned_normal_entities(before, target["target_native_card"])
    if (before_target is None or any(s["sid"] == target["original_shop_sid"] for s in after["shop"])
            or len(copy_eids) != 2 or len(new_goldens) != 1
            or set(copy_eids) & set(owned_normal_entities(after, target["target_native_card"]))):
        raise ValueError("Immediate native purchase did not form the assigned third copy's golden")
    return new_goldens.pop()


def alternative(scores, buy):
    options = scores.copy()
    options[buy] = -np.inf
    return int(options.argmax()) if np.isfinite(options).any() else None


def observe_root(env, lane, target, bank_seats, filt, f, cards, native_mask, mask, scores, catalog):
    after = player(env, lane)
    if (recruit._int(f[0], 20) != target["turn"] or recruit._int(f[10], 6) != 2
            or after["tier"] != 2 or not f[L.F["pending"][0]]):
        return None, "post_upgrade_not_ordinary_tier_two"
    buy = same_shop_action(after, target)
    if (buy is None or not mask[buy] or not native_mask[buy]
            or int(recruit._cards(cards, "shop")[buy - L.A_BUY]) != target["target_native_card"] + 1):
        return None, "original_offer_unavailable"
    if owned_normal_entities(after, target["target_native_card"]) != target["owned_eids"]:
        return None, "owned_copy_entities_changed"
    alt = alternative(scores, buy)
    if alt is None or not native_mask[alt] or not mask[alt]:
        return None, "missing_legal_alternative"
    # Native feasibility only, with no continuation or terminal ranking.
    clone = env.game(lane)
    clone.step(0, buy)
    clone_after = c.orjson.loads(clone.state_json())["players"][0]
    try:
        confirm_purchase(after, clone_after, target)
    except ValueError:
        return None, "native_clone_did_not_form_golden"
    raw = int(scores.argmax())
    if raw != buy and raw != alt:
        raise ValueError("Excluding only the target changed an already distinct greedy action")
    probs = np.exp(scores.astype(np.float64) - scores.max())
    probs /= probs.sum()
    snapshot, snap_sha = fnd.snapshot_payload(env, lane, filt, bank_seats)
    meta = dict(
        target, buy_action=buy, alternative_action=alt, model_action=raw,
        buy_probability=float(probs[buy]), alternative_probability=float(probs[alt]),
        buy_logit=float(scores[buy]), alternative_logit=float(scores[alt]),
        choice="model-buys" if raw == buy else "model-declines",
        alternative=routes.prior.action_detail(alt, f, cards, catalog),
        price_group="free" if target["pre_upgrade_price"] == 0 else "paid",
        root=fnd.visible(f, cards, catalog, mask), state_sha256=snap_sha, score_sha256=c.array_sha(scores),
        feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
        effective_mask_sha256=c.array_sha(mask), native_mask_sha256=c.array_sha(native_mask))
    return (meta, snapshot), None


def capture(seed, engine, model, bank, catalog, digest):
    manifest_path = OUT / f"roots-{seed}.json"
    archive_path = OUT / f"states-{seed}.json.gz"
    if manifest_path.exists():
        manifest = routes.read(manifest_path)
        if manifest["protocol_sha256"] != digest or manifest["archive_sha256"] != routes.store.FINGERPRINT(archive_path):
            raise ValueError("Source capture differs from the frozen post-upgrade buy experiment")
        archive = c.read_gz(archive_path)
        if set(archive) != {r["id"] for r in manifest["items"]}:
            raise ValueError("Capture receipt and archived exact states disagree")
        return manifest, archive
    start = STARTS[seed]
    env = fnd.env_at(engine, HALLS, start)
    seats = c.MappedSeats(env, bank, list(range(HALLS)), [start] * HALLS)
    filt = c.action_filter(model, env.n_slots)
    initial = [c.orjson.loads(env.save(h)) for h in range(HALLS)]
    if any(s["index"] or any(p["previous_warband"] for p in s["game"]["players"]) for s in initial):
        raise ValueError("Source field must start at episode zero with eight empty previous warbands")
    native_ids = [s["game"]["seed"] for s in initial]
    del initial
    if set(native_ids) != c.direct.audit.episode_seeds(start, HALLS, HALLS):
        raise ValueError("New source field's native seeds do not follow its prespecified schedule")
    live = np.ones(HALLS, bool)
    pending, found, dropped = {}, [], Counter()
    for _ in range(2500):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        chosen = scores.argmax(1)
        for j, slot in enumerate(own):
            lane = int(slot) // c.WIDTH
            f, cards, native_mask, mask = (obs["features"][slot], obs["cards"][slot],
                                           obs["action_mask"][slot], masks[j])
            if lane in pending:
                target = pending.pop(lane)
                root, reason = observe_root(env, lane, target, seats, filt,
                                            f, cards, native_mask, mask, scores[j], catalog)
                live[lane] = False
                if root is None:
                    dropped[reason] += 1
                else:
                    meta, snapshot = root
                    meta.update(id=f"{seed}.{lane:03d}.t{meta['turn']}", seed=seed, hall=lane,
                                native_seed=native_ids[lane])
                    found.append((meta, snapshot))
                continue
            if recruit._int(f[0], 20) > 8:
                live[lane] = False
                continue
            offer = post.triple_offer(env, lane, f, cards, mask, catalog)
            if offer is not None:
                pending[lane] = identify_offer(env, lane, offer)
                chosen[j] = L.A_UPGRADE
        if not live.any():
            break
        still = live[own // c.WIDTH]
        filt.record(own[still], chosen[still])
        actions[own[still]] = chosen[still]
        actions[~np.repeat(live, c.WIDTH)] = 0
        ended, _ = c.step(env, live, actions, obs)
        for lane in ended:
            if int(lane) in pending:
                pending.pop(int(lane))
                dropped["terminal_before_next_learner_decision"] += 1
    else:
        raise ValueError("Outcome-blind source capture did not leave turn eight")
    chosen = []
    availability = {}
    for price, (choice, quota) in product(PRICES, QUOTAS.items()):
        group = [r for r in found if (r[0]["price_group"], r[0]["choice"]) == (price, choice)]
        availability[f"{price}.{choice}"] = len(group)
        chosen.extend(sorted(group, key=lambda r: key("selection", r[0]["id"]))[:quota])
    archive = {m["id"]: s for m, s in chosen}
    manifest = dict(protocol_sha256=digest, seed=seed, all_native_seeds=native_ids, availability=availability,
                    drops=dict(dropped), items=[m for m, _ in chosen],
                    archive_sha256=c.gzip_write(archive_path, archive))
    routes.store.freeze(manifest_path, manifest)
    print(f"{seed}: selected {len(chosen)} from {availability}; capture drops {dict(dropped)}", flush=True)
    return manifest, archive


def seal_for(archive, meta, future):
    seal = fnd.fork.rerandomized_data(archive[meta["id"]], meta, 0)
    rng = {"s": [key("rng", meta["id"], future, i) for i in range(4)]}
    native = dict(seal["native"], game=dict(seal["native"]["game"], rng=rng))
    return dict(seal, native=native, sampler_seed=key("opponents", meta["id"], future))


def rollout(engine, model, bank, catalog, archive, cases):
    env = fnd.env_at(engine, len(cases), ARENA)
    seals = [seal_for(archive, m, future) for m, future, _ in cases]
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in seals], [s["sampler_seed"] for s in seals])
    filt = c.action_filter(model, env.n_slots)
    live = np.ones(len(cases), bool)
    rows = [
        dict(id=m["id"], future=future, arm=arm, seed=m["seed"],
             root_sha=fnd.fork.install(env, lane, seal, seats, filt),
             rng_sha256=c.sha(c.canonical(seal["native"]["game"]["rng"])), opponent_seed=seal["sampler_seed"],
             action_trace=[], raw_greedy_trace=[], original_entity_purchase=None, immediate_golden_eid=None)
        for lane, ((m, future, arm), seal) in enumerate(zip(cases, seals, strict=True))
    ]
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        buys = {}
        for j, slot in enumerate(own):
            lane = int(slot) // c.WIDTH
            meta, _, arm = cases[lane]
            row = rows[lane]
            f, cards, mask, native = (obs["features"][slot], obs["cards"][slot],
                                       masks[j], obs["action_mask"][slot])
            chosen = raw = int(scores[j].argmax())
            buy, alt = meta["buy_action"], meta["alternative_action"]
            step = len(row["action_trace"])
            turn = recruit._int(f[0], 20)
            if step == 0:
                fnd.root_check(dict(meta, tempo_plan={"index": alt}, growth_plan={"index": buy}),
                               f, cards, mask, native, scores[j], catalog)
                if (turn != meta["turn"] or raw != meta["model_action"] or alternative(scores[j], buy) != alt
                        or c.array_sha(scores[j]) != meta["score_sha256"]):
                    raise ValueError(f"Restored root scores or first-action pair changed for {meta['id']}")
                chosen = buy if arm == "buy-now" else alt
                if same_shop_action(player(env, lane), meta) != buy:
                    raise ValueError("Restored root does not contain the original legal shop entity")
            if not mask[chosen]:
                raise ValueError(f"Action {chosen} is outside its effective mask")
            row["action_trace"].append(chosen)
            row["raw_greedy_trace"].append(raw)
            actions[slot] = chosen
            if (turn == meta["turn"] and L.A_BUY <= chosen < L.A_SELL
                    and int(recruit._cards(cards, "shop")[chosen - L.A_BUY]) == meta["target_native_card"] + 1):
                before = player(env, lane)
                if same_shop_action(before, meta) == chosen:
                    buys[lane] = (step, before)
                elif step == 0:
                    row["alternative_bought_same_type"] = True
        filt.record(own, actions[own])
        ended, info = c.step(env, live, actions, obs)
        for lane, (step, before) in buys.items():
            meta, _, arm = cases[lane]
            row = rows[lane]
            after = player(env, lane)
            if any(slot["sid"] == meta["original_shop_sid"] for slot in after["shop"]):
                raise ValueError("Accepted target buy did not consume the original shop entity")
            golden = sorted(golden_entities(after, meta["golden_cid"]) - golden_entities(before, meta["golden_cid"]))
            row["original_entity_purchase"] = dict(step=step, created_golden_eids=golden)
            if step == 0 and arm == "buy-now":
                row["immediate_golden_eid"] = confirm_purchase(before, after, meta)
        for lane in ended:
            row = rows[lane]
            place = int(info["placement"][lane * c.WIDTH])
            row.update(placement=place, reward=1 - 2 * (place - 1) / 7, illegal=0, rejected=0,
                       trace_sha256=c.sha(c.canonical(row["action_trace"])))
        if not live.any():
            return rows
    raise ValueError("Paired branches did not reach a native terminal")


def read_pair_rows(rows, members):
    table = routes.index_pairs(rows)
    lookup = {m["id"]: m for m in members}
    if set(table) != set(product(lookup, FUTURES, ARMS)):
        raise ValueError("Raw terminal coordinates differ from the frozen launch plan")
    for (root_id, future, arm), row in table.items():
        meta = lookup[root_id]
        expected = meta["buy_action"] if arm == "buy-now" else meta["alternative_action"]
        trace, proposals, place = row["action_trace"], row["raw_greedy_trace"], row["placement"]
        if (row["illegal"] or row["rejected"] or row["seed"] != meta["seed"] or not 1 <= place <= 8
                or row["reward"] != 1 - 2 * (place - 1) / 7 or not trace or trace[0] != expected
                or proposals[0] != meta["model_action"] or trace[1:] != proposals[1:]
                or row["trace_sha256"] != c.sha(c.canonical(trace))
                or row["opponent_seed"] != key("opponents", meta["id"], future)
                or row["rng_sha256"] != c.sha(c.canonical({"s": [key("rng", meta["id"], future, i)
                                                                  for i in range(4)]}))):
            raise ValueError(f"Raw terminal or unassisted continuation failed audit at {root_id}/{future}/{arm}")
        purchase = row["original_entity_purchase"]
        if arm == "buy-now":
            if not purchase or purchase["step"] != 0 or purchase["created_golden_eids"] != [row["immediate_golden_eid"]]:
                raise ValueError("Immediate target golden evidence is missing")
        elif row["immediate_golden_eid"] is not None or purchase and purchase["step"] == 0:
            raise ValueError("Control took the target action at the common root")
    return table


def summarize(members, table):
    endpoints = {"placement": lambda p: -p, "top_four": lambda p: p <= 4,
                 "first": lambda p: p == 1, "avoid_eighth": lambda p: p != 8}
    cells = tuple(product(STARTS, PRICES))
    by_root = {}
    for m in members:
        rows = {a: [table[m["id"], f, a] for f in FUTURES] for a in ARMS}
        by_root[m["id"]] = dict(
            root_id=m["id"], native_seed=m["native_seed"], seed=m["seed"], price_group=m["price_group"],
            choice=m["choice"], turn=m["turn"], raw_buy_probability=m["buy_probability"],
            alternative=m["alternative"], placements={a: [r["placement"] for r in items] for a, items in rows.items()},
            effect={name: float(np.mean([int(fn(a["placement"])) - int(fn(b["placement"]))
                                        for a, b in zip(rows["buy-now"], rows["alternative-now"], strict=True)]))
                    for name, fn in endpoints.items()},
            control_original_same_turn=sum(r["original_entity_purchase"] is not None for r in rows["alternative-now"]),
            control_same_type_first=sum(r.get("alternative_bought_same_type", False) for r in rows["alternative-now"]))

    def effect(rows, name):
        strata = [[r for r in rows if (r["seed"], r["price_group"]) == cell] for cell in cells]
        observed = [s for s in strata if s]
        if not observed:
            return dict(roots=0, matched_pairs=0)
        results = {metric: stats.stratified([[r["effect"][metric] for r in s] for s in observed],
                                           f"post-upgrade-buy-v1.{name}.{metric}")
                   for metric in endpoints}
        return dict(roots=len(rows), matched_pairs=len(rows) * len(FUTURES), represented_cells=len(observed),
                    outcomes=results, sources_by_seed_price={f"{seed}.{price}": len(s)
                        for (seed, price), s in zip(cells, strata, strict=True)},
                    control_original_same_turn=sum(r["control_original_same_turn"] for r in rows),
                    control_same_type_first=sum(r["control_same_type_first"] for r in rows))

    primary = [r for r in by_root.values() if r["choice"] == "model-declines"]
    controls = [r for r in by_root.values() if r["choice"] == "model-buys"]
    subsets = {
        "seed_price": {f"{s}.{p}": [r for r in primary if (r["seed"], r["price_group"]) == (s, p)]
                       for s, p in cells},
        "turn": {str(t): [r for r in primary if r["turn"] == t] for t in range(5, 9)},
        "alternative": {kind: [r for r in primary if r["alternative"]["kind"] == kind]
                        for kind in sorted({r["alternative"]["kind"] for r in primary})},
    }
    return dict(
        model_declines=effect(primary, "declines"), model_already_buys=effect(controls, "already-buys"),
        primary_subgroups={g: {name: effect(rows, f"{g}.{name}") for name, rows in subs.items()}
                           for g, subs in subsets.items()}, roots=list(by_root.values()))


def audit_native_lobbies(manifests):
    known = post.previous_selected_seeds()
    historical = (post.OUT / "pilot", post.OUT / "confirm", base.OUT / "pilot", base.OUT / "confirm")
    for folder in historical:
        for path in folder.glob("roots-*.json"):
            known.update(routes.read(path)["all_native_seeds"])
    for manifest in manifests.values():
        native_ids = set(manifest["all_native_seeds"])
        if (len(native_ids) != HALLS or known & native_ids
                or not {m["native_seed"] for m in manifest["items"]} <= native_ids
                or len({m["native_seed"] for m in manifest["items"]}) != len(manifest["items"])):
            raise ValueError("New post-upgrade buy sources repeat other local training-side lobbies")
        known.update(native_ids)


def run(mode):
    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, reference = post.inputs()
    digest = protocol(reference)
    if mode == "prepare":
        print("Frozen post-upgrade third-copy purchase diagnostic. No source rollouts run.", flush=True)
        return
    manifests, archives, raw_shas, rows = {}, {}, {}, []
    for seed in STARTS:
        model = c.load_policy(paths[seed][0], "cuda")
        manifests[seed], archives[seed] = capture(seed, engine, model, bank, catalog, digest)
        del model
    audit_native_lobbies(manifests)
    if mode == "capture":
        return
    for seed, manifest in manifests.items():
        model = c.load_policy(paths[seed][0], "cuda")
        for i in range(0, len(manifest["items"]), 2):
            members = manifest["items"][i:i + 2]
            cases = list(product(members, FUTURES, ARMS))
            path = OUT / "raw" / f"{seed}-{i:02d}.json.gz"
            want = dict(protocol_sha256=digest, seed=seed, roots=[m["id"] for m in members], rows=len(cases))
            shard = routes.replay_shard(path, want, lambda: rollout(engine, model, bank, catalog, archives[seed], cases))
            read_pair_rows(shard, members)
            rows.extend(shard)
            raw_shas[path.name] = routes.store.FINGERPRINT(path.with_suffix(".receipt.json"))
            print(f"{seed}: {i + len(members)}/{len(manifest['items'])} paired roots complete", flush=True)
        del model
    members = [m for manifest in manifests.values() for m in manifest["items"]]
    table = read_pair_rows(rows, members)
    evidence = summarize(members, table)
    routes.store.freeze(OUT / "evidence.json", dict(
        protocol_sha256=digest, raw_receipt_sha256=raw_shas, terminal_rows=len(rows),
        source_manifests={str(s): routes.store.FINGERPRINT(OUT / f"roots-{s}.json") for s in STARTS},
        availability={str(s): m["availability"] for s, m in manifests.items()}, **evidence))
    print(f"Complete: {len(members)} independent lobbies, {len(rows)} native terminals.", flush=True)


def smoke():
    """Check the native intervention on archived training-only fixtures without recording outcomes."""
    routes.torch.set_num_threads(1)
    engine, bank, catalog, paths, _ = post.inputs()
    verified = 0
    for seed in STARTS:
        manifest = routes.read(base.OUT / "confirm" / f"roots-{seed}.json")
        snapshots = base.OUT / "confirm" / f"states-{seed}.json.gz"
        if manifest["state_archive"] != routes.store.FINGERPRINT(snapshots):
            raise ValueError("Training-side mechanics fixture archive differs")
        archive = c.read_gz(snapshots)
        model = c.load_policy(paths[seed][0], "cpu")
        for group in PRICES:
            m = next(x for x in manifest["items"] if x["group"] == group)
            env = fnd.env_at(engine, 1, ARENA)
            seal = fnd.fork.rerandomized_data(archive[m["id"]], m, 0)
            seats = c.MappedSeats(env, bank, [seal["logical_hall"]], [seal["sampler_seed"]])
            filt = c.action_filter(model, env.n_slots)
            fnd.fork.install(env, 0, seal, seats, filt)
            live = np.ones(1, bool)
            obs, own, actions = c.observation(env, seats, live)
            assert own.tolist() == [0] and obs["action_mask"][0, L.A_UPGRADE]
            offer = post.triple_offer(env, 0, obs["features"][0], obs["cards"][0], obs["action_mask"][0], catalog)
            target = identify_offer(env, 0, offer)
            filt.record(own, np.array([L.A_UPGRADE]))
            actions[0] = L.A_UPGRADE
            c.step(env, live, actions, obs)
            obs, own, actions = c.observation(env, seats, live)
            before = player(env, 0)
            buy = same_shop_action(before, target)
            mask = filt.apply(obs["features"][own], obs["action_mask"][own], own)[0]
            assert own.tolist() == [0] and before["tier"] == 2 and buy is not None and mask[buy]
            assert recruit._int(obs["features"][0, 0], 20) == target["turn"]
            deterministic_scores = np.where(mask, -np.arange(L.N_ACTIONS, dtype=np.float32), -np.inf)
            alt = alternative(deterministic_scores, buy)
            assert alt is not None and alt != buy and mask[alt]
            filt.record(own, np.array([buy]))
            actions[0] = buy
            c.step(env, live, actions, obs)
            confirm_purchase(before, player(env, 0), target)
            verified += 1
    print(f"CPU mechanics smoke verified real Upgrade, same shop entity, legal alternative, "
          f"and immediate new golden on {verified} archived training states. No terminal effects measured.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "prepare", "capture", "run"))
    mode = parser.parse_args().mode
    smoke() if mode == "smoke" else run(mode)
