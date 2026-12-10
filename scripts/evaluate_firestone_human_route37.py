"""Pair a verified train-side human recruit route against a frozen native policy."""

import argparse
from collections import Counter
import importlib
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import evaluate_post_triple37 as prior
import report_post_triple37 as analysis


c, fnd, routes, recruit, L, np = prior.c, prior.fnd, prior.routes, prior.recruit, prior.L, prior.np
PROJECT = prior.OUT.parent / "firestone-human-routes-v1"
OUT = PROJECT / "evaluation"
ARENA = 2_068_000_000
PHASES = {
    "pilot": ({19001: 2_064_000_000, 29003: 2_065_000_000}, 128, 2, tuple(range(1801, 1805))),
    "confirm": ({19001: 2_066_000_000, 29003: 2_067_000_000}, 256, 8, tuple(range(1901, 1909))),
}
GROUPS = ("paid", "free")
sha = routes.store.FINGERPRINT


def key(*tokens):
    return fnd.keyed("firestone-human-route-transfer-v1", *tokens)


def observations(features, cards, mask, scores):
    turn, tier, gold, price = (recruit._int(features[i], n) for i, n in ((0, 20), (10, 6), (7, 10), (11, 10)))
    return dict(features=features, cards=cards, mask=mask, scores=scores, raw=int(scores.argmax()), turn=turn,
                tier=tier, gold=gold, price=price, ordinary=bool(features[L.F["pending"][0]]),
                life=recruit._int(features[5], 40) + recruit._int(features[6], 20))


def native_self(env, lane):
    raw = c.orjson.loads(env.save(lane))["game"]["players"][0]
    start = raw.get("hand_page", 0) * L.N_HAND
    visible_hand = raw["hand"][start:start + L.N_HAND]
    return dict(gold=raw["gold"], tier=raw["tier"], actions_this_turn=raw["actions_this_turn"],
                board=raw["board"], shop=raw["shop"][:L.N_SHOP], hand=[{}] * start + visible_hand,
                visible_hand=visible_hand, hand_count=len(raw["hand"]),
                hand_page=raw.get("hand_page", 0), pending=raw["pending"])


def proof_path(text):
    path = Path(text).resolve()
    root = PROJECT.resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source proof must be a scoped, train-side human-route extraction or mapping artifact")
    return path


def protocol(module, proofs, reference):
    if (module.ARMS[0] != "model" or len(set(module.ARMS)) != len(module.ARMS)
            or not module.CONTRASTS or any(left not in module.ARMS or right not in module.ARMS or left == right
                                           for left, right in module.CONTRASTS)):
        raise ValueError("A mapped route needs a raw model baseline and declared paired contrasts")
    paths = [proof_path(p) for p in proofs]
    if not paths:
        raise ValueError("Need an explicit locked human-route proof before any source capture")
    source_dir = PROJECT.resolve()
    proof_digests = {p.relative_to(source_dir).as_posix(): sha(p) for p in paths}
    rule = module.protocol(paths)
    files = (Path(__file__), Path(module.__file__), Path(prior.__file__), Path(analysis.__file__),
             Path(c.__file__), Path(fnd.__file__), Path(fnd.fork.__file__))
    spec = dict(
        build=reference["build"], native=reference["native"], parent_sha256=reference["weights"],
        training_bank=reference["replay_banks"]["warmstart"], human_and_mapping_sha256=proof_digests,
        source_sha256={p.name: sha(p) for p in (*files, *map(Path, getattr(module, "DEPENDENCIES", ())))},
        mapped_rule=rule, arms=module.ARMS, contrasts=module.CONTRASTS, phases=PHASES,
        max_capture_recruit_turn=module.CAPTURE_THROUGH_TURN,
        root_quotas={p: root_quotas(p, module) for p in PHASES}, arena=ARENA,
        selection="Normal first-episode starts. Frozen raw greedy policy to the first eligible decision. "
                  "Outcome-blind native purchase and holding predicates use only the visible learner state. "
                  "Deterministic cap per producer seed and initial upgrade-price cell. One root per lobby.",
        pairing="At a common exact native root, branches share action-filter state and remapped recorded "
                "opponent bookkeeping. Seeded independent future streams only rerandomize native RNG and "
                "future recorded opponent draws. Every assigned branch reaches native terminal.",
        measurement="Primary mapped route minus unrestricted frozen model by placement. "
                    "Interpret each diagnostic contrast relative to its locked intervention sequence. Average futures in each "
                    "lobby before clustered bootstrap, equally weight represented seed-price cells. "
                    "Report full path, partial delivery and raw fallback without conditioning placement on success.",
        scope="Firestone train side and fresh simulator roots only. Empty held-out inputs. No training labels.")
    path = OUT / "protocol.json"
    routes.store.freeze(path, spec)
    return sha(path)


def root_quotas(phase, module):
    default = {g: PHASES[phase][2] for g in GROUPS}
    quotas = getattr(module, "ROOT_QUOTAS", {}).get(phase, default)
    if (not quotas or set(quotas) - set(GROUPS) or any(type(q) is not int or q <= 0 for q in quotas.values())
            or sum(quotas.values()) > sum(default.values())):
        raise ValueError("Mapped root strata exceed the fixed study scope")
    return quotas


def capture(phase, seed, engine, model, bank, catalog, module, protocol_sha):
    seeds, halls, _, _ = PHASES[phase]
    quotas = root_quotas(phase, module)
    folder = OUT / phase
    manifest_path, state_path = folder / f"roots-{seed}.json", folder / f"states-{seed}.json.gz"
    if manifest_path.exists():
        manifest = routes.read(manifest_path)
        if manifest["protocol_sha256"] != protocol_sha or manifest["archive_sha256"] != sha(state_path):
            raise ValueError("Locked native roots or saved states changed")
        archive = c.read_gz(state_path)
        if set(archive) != {m["id"] for m in manifest["items"]}:
            raise ValueError("Exact states differ from source manifest")
        return manifest, archive
    start = seeds[seed]
    env = fnd.env_at(engine, halls, start)
    seats = c.MappedSeats(env, bank, list(range(halls)), [start] * halls)
    filt = c.action_filter(model, env.n_slots)
    native_seeds = []
    for lane in range(halls):
        initial = c.orjson.loads(env.save(lane))
        if initial["index"] or any(p["previous_warband"] for p in initial["game"]["players"]):
            raise ValueError("Expected cold episode-zero starts")
        native_seeds.append(initial["game"]["seed"])
    if set(native_seeds) != c.direct.audit.episode_seeds(start, halls, halls):
        raise ValueError("Fresh roots differ from the locked native schedule")
    live = np.ones(halls, bool)
    captured = []
    for _ in range(2500):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        greedy = scores.argmax(1)
        for j, slot in enumerate(own):
            lane = int(slot) // c.WIDTH
            f, cards, native_mask = (obs[k][slot] for k in ("features", "cards", "action_mask"))
            view = observations(f, cards, masks[j], scores[j])
            if view["turn"] > module.CAPTURE_THROUGH_TURN:
                live[lane] = False
                continue
            if not view["ordinary"] or not module.prefilter(view, catalog):
                continue
            view["native"] = native_self(env, lane)
            context = module.eligible(view, catalog)
            if context is None:
                continue
            if not isinstance(context, dict):
                raise ValueError("Source eligibility must yield a JSON-native context dictionary")
            saved, state_sha = fnd.snapshot_payload(env, lane, filt, seats)
            identity = f"{phase}.{seed}.{lane:03d}.t{view['turn']}"
            meta = dict(
                id=identity, seed=seed, hall=lane, native_seed=native_seeds[lane], context=context,
                turn=view["turn"], tier=view["tier"], initial_gold=view["gold"], upgrade_price=view["price"],
                group="paid" if view["price"] else "free", model_action=view["raw"],
                root=fnd.visible(f, cards, catalog, masks[j]), state_sha256=state_sha,
                feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
                effective_mask_sha256=c.array_sha(masks[j]), native_mask_sha256=c.array_sha(native_mask),
                score_sha256=c.array_sha(scores[j]),
                raw_upgrade_probability=float(np.exp(scores[j, L.A_UPGRADE] - scores[j].max())
                                              / np.exp(scores[j] - scores[j].max()).sum()))
            captured.append((meta, saved))
            live[lane] = False
        if not live.any():
            break
        active = live[own // c.WIDTH]
        actions[own[active]] = greedy[active]
        filt.record(own[active], actions[own[active]])
        actions[~np.repeat(live, c.WIDTH)] = 0
        c.step(env, live, actions, obs)
    else:
        raise ValueError("Fresh capture did not exit its bounded recruit window")
    selected, availability = [], {}
    for group in GROUPS:
        eligible = [r for r in captured if r[0]["group"] == group]
        availability[group] = len(eligible)
        selected.extend(sorted(eligible, key=lambda r: key("capture", r[0]["id"]))[:quotas.get(group, 0)])
    archive = {m["id"]: saved for m, saved in selected}
    manifest = dict(phase=phase, seed=seed, protocol_sha256=protocol_sha, all_native_seeds=native_seeds,
                    items=[m for m, _ in selected], availability=availability,
                    archive_sha256=c.gzip_write(state_path, archive))
    routes.store.freeze(manifest_path, manifest)
    print(f"{phase} {seed}: {len(selected)} frozen native roots from {availability}", flush=True)
    return manifest, archive


def prepare_state(archive, meta, future):
    seal = fnd.fork.rerandomized_data(archive[meta["id"]], meta, 0)
    rng = {"s": [key("rng", meta["id"], future, i) for i in range(4)]}
    native = dict(seal["native"], game=dict(seal["native"]["game"], rng=rng))
    return dict(seal, native=native, sampler_seed=key("seats", meta["id"], future))


def native_action_receipt(action, before, after):
    result = dict(gold_before=before["gold"], gold_after=after["gold"],
                  tier_before=before["tier"], tier_after=after["tier"])
    if action == L.A_UPGRADE:
        result["verified"] = after["tier"] == before["tier"] + 1
    elif action == L.A_REFRESH:
        old_sids = {s["sid"] for s in before["shop"]}
        new_sids = {s["sid"] for s in after["shop"]}
        result.update(verified=bool(new_sids - old_sids), replaced_shop_entities=len(old_sids - new_sids),
                      new_shop_entities=len(new_sids - old_sids))
    elif L.A_BUY <= action < L.A_SELL:
        slot = before["shop"][action - L.A_BUY]
        minion = slot["item"].get("Minion", {})
        result.update(verified=all(s["sid"] != slot["sid"] for s in after["shop"]),
                      shop_sid=slot["sid"], native_card=minion.get("card"), native_eid=minion.get("eid"))
    elif L.A_PLAY <= action < L.A_MAGNETIZE:
        hand = before["visible_hand"][(action - L.A_PLAY) // L.N_POS]["item"]
        minion = hand.get("Minion", {})
        result.update(verified=any(m["eid"] == minion.get("eid") for m in after["board"]),
                      native_card=minion.get("card"), native_eid=minion.get("eid"),
                      board_size_before=len(before["board"]), board_size_after=len(after["board"]))
    else:
        result["verified"] = True
    return result


def ensure_legal(command, view, native_mask):
    action = command["action"]
    if type(action) is not int or not 0 <= action < L.N_ACTIONS or not view["mask"][action] or not native_mask[action]:
        raise ValueError(f"Mapped route proposed an illegal action: {command}")
    if not view["ordinary"] and not command.get("verified_choice_prompt", False):
        raise ValueError(f"Mapped route emitted an action in a pending prompt: {command}")


def rollout(engine, model, bank, catalog, module, archive, cases):
    env = fnd.env_at(engine, len(cases), ARENA)
    prepared = [prepare_state(archive, m, fut) for m, fut, _ in cases]
    seats = c.MappedSeats(env, bank, [s["logical_hall"] for s in prepared], [s["sampler_seed"] for s in prepared])
    filt = c.action_filter(model, env.n_slots)
    live = np.ones(len(cases), bool)
    rows = [dict(id=m["id"], seed=m["seed"], future=fut, arm=arm,
                 root_sha=fnd.fork.install(env, lane, seal, seats, filt),
                 rng_sha256=c.sha(c.canonical(seal["native"]["game"]["rng"])), opponent_seed=seal["sampler_seed"],
                 actions=[], raw_greedy=[], turns=[], interventions=[], deliveries=[],
                 path_status="unassisted" if arm == "model" else "in-progress", stop_reason=None,
                 first_fights={})
            for lane, ((m, fut, arm), seal) in enumerate(zip(cases, prepared, strict=True))]
    for _ in range(4000):
        obs, own, actions = c.observation(env, seats, live)
        masks, scores = c.policy_scores(model, obs, own, filt)
        accepted = {}
        for j, slot in enumerate(own):
            lane = int(slot) // c.WIDTH
            meta, _, arm = cases[lane]
            row = rows[lane]
            f, cards, native_mask = (obs[k][slot] for k in ("features", "cards", "action_mask"))
            view = observations(f, cards, masks[j], scores[j])
            chosen = view["raw"]
            step = len(row["actions"])
            if (view["turn"] > meta["turn"] and len(row["first_fights"]) < 2
                    and (not row["turns"] or row["turns"][-1] != view["turn"])):
                game = c.orjson.loads(env.save(lane))["game"]
                row["first_fights"].update(routes.prior.latest_combat(game, meta["turn"]))
            if step == 0:
                actual = [c.array_sha(x) for x in (f, cards, masks[j], native_mask, scores[j])]
                expected = [meta[k] for k in ("feature_sha256", "cards_sha256", "effective_mask_sha256",
                                             "native_mask_sha256", "score_sha256")]
                view["native"] = native_self(env, lane)
                if actual != expected or module.eligible(view, catalog) != meta["context"]:
                    raise ValueError(f"Restored learner observation or route eligibility changed at {meta['id']}")
            if row["path_status"] == "in-progress":
                if "native" not in view:
                    view["native"] = native_self(env, lane)
                command = module.choose(arm, meta, view, row["deliveries"], catalog)
                if command.get("wait"):
                    pass
                elif "stop" in command:
                    row["path_status"] = "complete" if command.get("complete") else (
                        "partial" if row["deliveries"] else "fallback")
                    row["stop_reason"] = command["stop"]
                else:
                    ensure_legal(command, view, native_mask)
                    chosen = command["action"]
                    accepted[lane] = (command, view["native"], step, view["turn"])
                    if chosen != view["raw"]:
                        row["interventions"].append(dict(step=step, turn=view["turn"], action=chosen,
                                                         raw=view["raw"], phase=command["phase"]))
            if not masks[j, chosen] or not native_mask[chosen]:
                raise ValueError(f"Final learner action left its original legal support at {meta['id']}")
            row["actions"].append(chosen)
            row["raw_greedy"].append(view["raw"])
            row["turns"].append(view["turn"])
            actions[slot] = chosen
        filt.record(own, actions[own])
        finished, info = c.step(env, live, actions, obs)
        for lane, (command, before, step, turn) in accepted.items():
            meta, _, arm = cases[lane]
            row = rows[lane]
            after = native_self(env, lane)
            proof = native_action_receipt(command["action"], before, after)
            if hasattr(module, "verify"):
                proof = module.verify(arm, meta, command, before, after, proof)
            row["deliveries"].append(dict(command=command, step=step, turn=turn, proof=proof))
            if not proof["verified"]:
                row["path_status"] = "partial"
                row["stop_reason"] = proof.get("reason", "native_delivery_unverified")
            elif command.get("complete_after"):
                row["path_status"] = "complete"
                row["stop_reason"] = "planned_native_route_delivered"
        for lane in finished:
            row, meta = rows[lane], cases[lane][0]
            if len(row["first_fights"]) < 2:
                game = c.orjson.loads(env.save(lane))["game"]
                row["first_fights"].update(routes.prior.latest_combat(game, meta["turn"]))
            if row["path_status"] == "in-progress":
                row["path_status"] = "partial" if row["deliveries"] else "fallback"
                row["stop_reason"] = "terminal_before_route_complete"
            place = int(info["placement"][lane * c.WIDTH])
            row.update(placement=place, reward=1 - 2 * (place - 1) / 7, illegal=0, rejected=0,
                       trace_sha256=c.sha(c.canonical(row["actions"])))
        if not live.any():
            return rows
    raise ValueError("A mapped route branch did not reach a native terminal")


def index_rows(rows, roots, futures, module):
    table = routes.index_pairs(rows)
    mapping = {m["id"]: m for m in roots}
    if set(table) != set(product(mapping, futures, module.ARMS)):
        raise ValueError("Incomplete native terminals for the prescribed root/future/arm coordinates")
    for (root, future, arm), row in table.items():
        m = mapping[root]
        actions, raw, turns = (row[k] for k in ("actions", "raw_greedy", "turns"))
        place = row["placement"]
        deviations = {x["step"]: x for x in row["interventions"]}
        if (not actions or len(actions) != len(raw) or len(actions) != len(turns) or row["seed"] != m["seed"]
                or not 1 <= place <= 8 or row["reward"] != 1 - 2 * (place - 1) / 7
                or row["illegal"] or row["rejected"] or row["trace_sha256"] != c.sha(c.canonical(actions))
                or row["opponent_seed"] != key("seats", root, future)
                or row["rng_sha256"] != c.sha(c.canonical({"s": [key("rng", root, future, i) for i in range(4)]}))
                or set(deviations) != {i for i, (a, b) in enumerate(zip(actions, raw, strict=True)) if a != b}
                or any(actions[i] != d["action"] or raw[i] != d["raw"] or turns[i] != d["turn"]
                       for i, d in deviations.items())
                or (arm == "model" and (deviations or row["deliveries"] or row["path_status"] != "unassisted"))):
            raise ValueError(f"A raw route terminal failed its continuation ledger: {root}/{future}/{arm}")
        if row["path_status"] == "complete" and (
                not row["deliveries"] or not all(e["proof"]["verified"] for e in row["deliveries"])):
            raise ValueError("The completed-route flag requires verified native delivery")
    return table


def summary(phase, roots, table, futures, module):
    cells = tuple(product(routes.MODELS, GROUPS))
    measures = dict(placement=lambda p: -p, top_four=lambda p: p <= 4,
                    first=lambda p: p == 1, avoid_eighth=lambda p: p != 8)
    effects, counts = {}, {}
    for left, right in module.CONTRASTS:
        effect = {}
        for name, fn in measures.items():
            values = [[np.mean([int(fn(table[m["id"], f, left]["placement"]))
                                - int(fn(table[m["id"], f, right]["placement"])) for f in futures])
                       for m in roots if (m["seed"], m["group"]) == cell] for cell in cells]
            present = [x for x in values if x]
            effect[name] = analysis.stratified(present, f"human-transfer.{phase}.{name}.{left}.{right}") if present else None
            if name == "placement":
                effect["by_seed_price"] = {
                    f"{seed}.{group}": dict(n=len(v), mean=float(np.mean(v)) if v else None)
                    for (seed, group), v in zip(cells, values, strict=True)}
                effect["by_seed"] = {
                    str(seed): analysis.stratified(
                        [v for (s, _), v in zip(cells, values, strict=True) if s == seed and v],
                        f"human-transfer.{phase}.{seed}.{left}.{right}")
                    if any(s == seed and v for (s, _), v in zip(cells, values, strict=True)) else None
                    for seed in routes.MODELS}
        effects[f"{left}-minus-{right}"] = effect
    first_divergences = []
    for a in module.ARMS:
        outcomes = [r for (_, _, arm), r in table.items() if arm == a]
        phases = Counter((event["command"]["phase"], bool(event["proof"]["verified"]))
                         for r in outcomes for event in r["deliveries"])
        places = Counter(r["placement"] for r in outcomes)
        fights = {offset: Counter() for offset in (0, 1)}
        for row in outcomes:
            for offset, fight_counts in fights.items():
                turn = str(row["turns"][0] + offset)
                if turn in row["first_fights"]:
                    e = row["first_fights"][turn]
                    fight_counts["observed"] += 1
                    fight_counts["truncated" if e["truncated"] else e["outcome"]] += 1
        counts[a] = dict(terminal_rows=len(outcomes), mean_placement=float(np.mean([r["placement"] for r in outcomes]))
                         if outcomes else None, rank_counts={str(k): v for k, v in sorted(places.items())},
                         top_four=sum(n for p, n in places.items() if p <= 4), first=places[1], eighth=places[8],
                         early_fights={str(k): dict(v) for k, v in fights.items()},
                         paths=dict(Counter(r["path_status"] for r in outcomes)),
                         fallbacks=dict(Counter(r["stop_reason"] for r in outcomes if r["stop_reason"])),
                         deviations=sum(len(r["interventions"]) for r in outcomes),
                         deliveries={f"{name}:{flag}": n for (name, flag), n in phases.items()})
        for r in outcomes:
            baseline = table[r["id"], r["future"], "model"]
            index = next((i for i, (left, right) in enumerate(zip(r["actions"], baseline["actions"]))
                          if left != right), None)
            if index is not None:
                first_divergences.append(dict(id=r["id"], future=r["future"], arm=a, step=index,
                                              turn=r["turns"][index], action=r["actions"][index],
                                              baseline_action=baseline["actions"][index]))
    return dict(roots=len(roots), futures=len(futures), terminal_rows=len(table), effects=effects,
                counts=counts, first_divergences=first_divergences)


def audit_native(manifests, seen):
    for m in manifests.values():
        ids = set(m["all_native_seeds"])
        selected = {r["native_seed"] for r in m["items"]}
        if len(ids) != len(m["all_native_seeds"]) or ids & seen or not selected <= ids or len(selected) != len(m["items"]):
            raise ValueError("Fresh route study reused a native source lobby")
        seen.update(ids)


def run(mode, rule_name, proof_files):
    module = importlib.import_module(rule_name)
    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, reference = prior.inputs()
    if hasattr(module, "verify_engine"):
        module.verify_engine(engine)
    digest = protocol(module, proof_files, reference)
    if mode == "prepare":
        print(f"Frozen native route transfer protocol {digest}", flush=True)
        return
    selected_phases = ("pilot",) if mode == "pilot" else tuple(PHASES)
    seen = prior.previous_selected_seeds()
    for old in ("post-triple-upgrade-v1", "post-upgrade-buy-v1", "upgrade-stabilizer-route-v1"):
        for path in (prior.OUT.parent / old).rglob("roots-*.json"):
            data = routes.read(path)
            seen.update(data.get("all_native_seeds", data.get("initial_native_seeds", [])))
            seen.update(m["native_seed"] for m in data["items"])
    for phase in selected_phases:
        manifests, archives = {}, {}
        for seed in routes.MODELS:
            model = c.load_policy(paths[seed][0], "cuda")
            manifests[seed], archives[seed] = capture(phase, seed, engine, model, bank, catalog, module, digest)
            del model
        audit_native(manifests, seen)
        futures = PHASES[phase][3]
        if mode == "capture":
            continue
        roots = [r for manifest in manifests.values() for r in manifest["items"]]
        rows, receipts = [], {}
        for seed in routes.MODELS:
            model = c.load_policy(paths[seed][0], "cuda")
            group = manifests[seed]["items"]
            for i in range(0, len(group), 2):
                members = group[i:i+2]
                configs = list(product(members, futures, module.ARMS))
                path = OUT / phase / "raw" / f"{seed}-{i:02d}.json.gz"
                receipt = dict(protocol_sha256=digest, phase=phase, seed=seed, roots=[m["id"] for m in members],
                               rows=len(configs))
                raw = routes.replay_shard(path, receipt, lambda: rollout(
                    engine, model, bank, catalog, module, archives[seed], configs))
                index_rows(raw, members, futures, module)
                rows.extend(raw)
                receipts[path.name] = sha(path.with_suffix(".receipt.json"))
                print(f"{phase} {seed}: {i + len(members)}/{len(group)} paired roots complete", flush=True)
            del model
        table = index_rows(rows, roots, futures, module)
        report = summary(phase, roots, table, futures, module)
        routes.store.freeze(OUT / phase / "evidence.json", dict(
            protocol_sha256=digest, availability={str(s): m["availability"] for s, m in manifests.items()},
            source_manifest_sha256={str(s): sha(OUT / phase / f"roots-{s}.json") for s in manifests},
            raw_receipt_sha256=receipts, **report))
        print(f"{phase}: {report['roots']} roots, {report['terminal_rows']} native terminals", flush=True)


def cpu_scores(model, obs, slots, filt):
    f, cards = obs["features"][slots], obs["cards"][slots]
    mask = filt.apply(f, obs["action_mask"][slots], slots)
    scores = np.empty(mask.shape, np.float32)
    torch = routes.torch
    with torch.inference_mode():
        for start in range(0, len(slots), c.INFERENCE):
            n = min(c.INFERENCE, len(slots) - start)
            take = start + np.minimum(np.arange(c.INFERENCE), n - 1)
            values = model(*(torch.from_numpy(x[take]) for x in (f, cards, mask)))[0]
            scores[start:start+n] = values[:n].numpy()
    if not np.array_equal(np.isfinite(scores), mask):
        raise ValueError("CPU smoke scores disagree with native action support")
    return mask, scores


def smoke():
    """Exercise root restoration and one verified action without writing scientific evidence."""
    routes.torch.set_num_threads(1)
    engine, bank, catalog, paths, _ = prior.inputs()
    seed = next(iter(paths))
    model = c.load_policy(paths[seed][0], "cpu")
    start = 2_063_000_000
    env = fnd.env_at(engine, 1, start)
    seats = c.MappedSeats(env, bank, [0], [start])
    filt = c.action_filter(model, env.n_slots)
    live = np.ones(1, bool)

    def eligible(view, _catalog):
        return {"smoke": True} if (view["turn"] == 2 and view["tier"] == 1 and view["ordinary"]
                                   and view["mask"][L.A_UPGRADE]) else None

    def choose(_arm, _meta, _view, _history, _catalog):
        return dict(phase="upgrade-fixture", action=L.A_UPGRADE, complete_after=True)

    fixture = SimpleNamespace(ARMS=("model", "route"), eligible=eligible, choose=choose)
    for _ in range(300):
        obs, own, actions = c.observation(env, seats, live)
        mask, score = cpu_scores(model, obs, own, filt)
        if len(own):
            f, cards, native = (obs[k][0] for k in ("features", "cards", "action_mask"))
            view = observations(f, cards, mask[0], score[0])
            if eligible(view, catalog):
                snap, state_sha = fnd.snapshot_payload(env, 0, filt, seats)
                meta = dict(id="cpu-smoke", seed=seed, hall=0, turn=view["turn"], context={"smoke": True},
                            state_sha256=state_sha, feature_sha256=c.array_sha(f), cards_sha256=c.array_sha(cards),
                            effective_mask_sha256=c.array_sha(mask[0]), native_mask_sha256=c.array_sha(native),
                            score_sha256=c.array_sha(score[0]))
                configs = [(meta, 0, "model"), (meta, 0, "model"), (meta, 0, "route")]
                with patch.object(c, "policy_scores", cpu_scores):
                    base_a, base_b, route = rollout(engine, model, bank, catalog, fixture, {"cpu-smoke": snap}, configs)
                if base_a != base_b or route["root_sha"] != base_a["root_sha"] or route["path_status"] != "complete":
                    raise ValueError("CPU fixture failed duplicate raw-lane restore or command delivery")
                index_rows([base_a, route], [meta], (0,), fixture)
                print("CPU smoke passed duplicate raw-lane identity, paired RNG, ordinary action and native delivery.", flush=True)
                return
        if not live.any():
            break
        actions[own] = score.argmax(1)
        filt.record(own, actions[own])
        c.step(env, live, actions, obs)
    raise ValueError("CPU mechanics fixture did not expose a legal early upgrade")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("smoke", "prepare", "capture", "pilot", "run"))
    cli.add_argument("--rule", help="Imported source-backed decision-rule module.")
    cli.add_argument("--proof", action="append", help="Scoped human or mapping proof artifact.")
    args = cli.parse_args()
    if args.mode == "smoke":
        smoke()
    elif not args.rule or not args.proof:
        cli.error("Locked evaluation needs a rule module and train-side proof artifact.")
    else:
        run(args.mode, args.rule, args.proof)
