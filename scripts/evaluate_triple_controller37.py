"""Repeat the locked three-copy/upgrade factorial under two continuation policies."""
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import evaluate_post_triple37 as post
import evaluate_triple_upgrade37 as base
from report_post_triple37 import stratified


routes, c, L, np = post.routes, post.c, post.L, post.np
OUT = base.OUT.parent / "triple-controller-bridge-v1"
FUTURES = tuple(range(201, 209))
CONTROLLERS = ("model", "growth")
ARMS = {f"{arm}-{controller}": treatment for arm, treatment in base.ARMS.items() for controller in CONTROLLERS}
CONTRASTS = {
    "both_minus_neither": (-1, 0, 0, 1),
    "triple_without_upgrade": (-1, 1, 0, 0),
    "upgrade_without_triple": (-1, 0, 1, 0),
    "triple_with_upgrade": (0, 0, -1, 1),
    "upgrade_with_triple": (0, -1, 0, 1),
    "triple_main": (-.5, .5, -.5, .5),
    "upgrade_main": (-.5, -.5, .5, .5),
    "triple_upgrade_interaction": (1, -1, -1, 1),
}


def old_inputs():
    old_path = base.OUT / "protocol.json"
    old = routes.read(old_path)
    digest = routes.store.FINGERPRINT(old_path)
    used = {f for z in old["phases"].values() for f in z["futures"]}
    if set(FUTURES) & used or old["arms"] != {a: list(x) for a, x in base.ARMS.items()}:
        raise ValueError("New futures overlap old trials, or historical arms changed")
    for script, sha in old["scripts"].items():
        path = Path(__file__).with_name(script)
        if routes.store.FINGERPRINT(path) != sha:
            raise ValueError(f"Historical factorial driver changed: {path}")
    archive_by_seed, roots, archive_shas = {}, [], {}
    for seed in routes.MODELS:
        manifest_path = base.OUT / "confirm" / f"roots-{seed}.json"
        state_path = base.OUT / "confirm" / f"states-{seed}.json.gz"
        manifest = routes.read(manifest_path)
        state_sha = routes.store.FINGERPRINT(state_path)
        if manifest["protocol_sha256"] != digest or manifest["state_archive"] != state_sha:
            raise ValueError("Invalid historical archive")
        items = manifest["items"]
        if Counter(r["group"] for r in items) != {group: 8 for group in base.STRATA}:
            raise ValueError("Wrong original root balance")
        archive_by_seed[seed] = c.read_gz(state_path)
        if set(archive_by_seed[seed]) != {r["id"] for r in items} or any(r["seed"] != seed for r in items):
            raise ValueError("Wrong state archives or roots")
        roots.extend(items)
        archive_shas[str(seed)] = dict(manifest=routes.store.FINGERPRINT(manifest_path), archive=state_sha)
    if len({r["native_seed"] for r in roots}) != 32:
        raise ValueError("Expected 32 distinct historical source roots")
    return old, digest, roots, archive_by_seed, archive_shas


def rollout(engine, model, bank, catalog, archive, configs):
    """Use the old runner and change only the downstream decision callback for the model arm."""
    original_choose = base.choose
    original_growth = routes.coaching.choose_action
    model_arm = False

    def policy(features, cards, mask, scores, catalogue, traits, profile, tracker, allow_upgrade):
        if model_arm:
            return int(scores.argmax()), "frozen_policy"
        return original_growth(features, cards, mask, scores, catalogue, traits, profile, tracker, allow_upgrade)

    def choose(meta, arm, row, turn, features, cards, mask, scores, catalogue, traits, tracker):
        nonlocal model_arm
        intervention, controller = arm.rsplit("-", 1)
        model_arm = controller == "model"
        action, forced = original_choose(meta, intervention, row, turn, features, cards, mask, scores,
                                         catalogue, traits, tracker)
        if L.A_PLAY <= action < L.A_MAGNETIZE and turn <= meta["root"]["turn"] + 2:
            slot = (action-L.A_PLAY)//L.N_POS
            item = int(routes.recruit._cards(cards, "hand")[slot])
            if item == meta["golden_card"] + 1:
                row.setdefault("target_golden_type_plays", []).append(dict(
                    turn=turn, tier=routes.recruit._int(features[10], 6), step=row["actions"], action=action,
                ))
        return action, forced

    with patch.object(base, "ARMS", {**base.ARMS, **ARMS}), patch.object(base, "choose", choose), \
            patch.object(routes.coaching, "choose_action", policy):
        return base.rollout(engine, model, bank, catalog, archive, configs)


def analysis(roots, table):
    cells = [[r for r in roots if r["seed"] == seed and r["group"] == group]
             for seed, group in product(routes.MODELS, base.STRATA)]
    matrices = {p: np.array([[[np.mean([table[r["id"], f, f"{arm}-{p}"]["placement"] for f in FUTURES])
                               for arm in base.ARMS] for r in cell] for cell in cells]) for p in CONTROLLERS}
    effects = {}
    for name, weights in CONTRASTS.items():
        values = {p: -x @ weights for p, x in matrices.items()}
        values["growth_minus_model"] = values["growth"]-values["model"]
        effects[name] = {p: stratified(x, f"controller_bridge.{name}.{p}") for p, x in values.items()}
        effects[name]["by_seed_price"] = {
            f"{seed}.{group}": {p: float(x[i].mean()) for p, x in values.items()}
            for i, (seed, group) in enumerate(product(routes.MODELS, base.STRATA))
        }
    arms = {}
    for arm, (forced_buy, _) in ARMS.items():
        sample = [(r, table[r["id"], f, arm]) for r, f in product(roots, FUTURES)]
        ranks = [row["placement"] for _, row in sample]
        casts = [cast["tier"] for r, row in sample for cast in row["reward_casts"] if cast["turn"] == r["root"]["turn"]]
        played = [p["tier"] for r, row in sample for p in row.get("target_golden_type_plays", [])
                  if p["turn"] == r["root"]["turn"]]
        p_rows = [(r, row) for r, row in sample if any(p["turn"] == r["root"]["turn"]
                                                       for p in row.get("target_golden_type_plays", []))]
        arms[arm] = dict(n=len(sample), mean_rank=float(np.mean(ranks)),
                         first_count=ranks.count(1), top4_count=sum(x <= 4 for x in ranks), eighth_count=ranks.count(8),
                         assigned_target_buys_verified=sum(row["bought_golden_verified"] for _, row in sample),
                         old_matching_golden_rows=sum(r["old_golden"] > 0 for r, _ in sample),
                         matching_golden_type_play_rows=len(p_rows),
                         matching_golden_type_play_events_by_tier=dict(Counter(played)),
                         triple_reward_type_cast_rows=sum(any(x["turn"] == r["root"]["turn"] for x in row["reward_casts"])
                                                          for r, row in sample),
                         triple_reward_type_cast_events_by_tier=dict(Counter(casts)))
        if forced_buy and arms[arm]["assigned_target_buys_verified"] != len(sample):
            raise ValueError("Missing forced purchase verification")
    return dict(first_order=effects, arms=arms)


def run():
    routes.torch.set_num_threads(2)
    old, old_digest, roots, archives, archive_shas = old_inputs()
    engine, bank, catalog, paths, foundation = post.inputs()
    old_bank = old["train_bank"]
    if (old["native"], old["weights"], old_bank) != (foundation["native"], foundation["weights"],
                                                     foundation["replay_banks"]["warmstart"]):
        raise ValueError("Historical simulator, model or training replay bank changed")
    source_files = (Path(__file__), Path(base.__file__), Path(post.__file__), Path(routes.coaching.__file__),
                    Path(c.__file__), Path(post.fnd.fork.__file__))
    protocol = dict(
        source_sha256={p.name: routes.store.FINGERPRINT(p) for p in source_files},
        original_protocol_sha256=old_digest, original_confirm_archives=archive_shas,
        native=old["native"], build=old["build"], train_bank=old_bank, weights=old["weights"],
        futures=FUTURES, arms=ARMS, contrasts=CONTRASTS,
        scope="Diagnostic reused original formal roots. Native sources are independent lobbies from two original "
              "checkpoints, reused in this new-stream contrast. Only historical 185 training replay sources; "
              "no validation or sealed holdout access. No ranking or training labels.",
        assignment="Run the four exact original interventions unchanged, with original masked growth or "
                   "frozen model argmax under exactly the same masks for subsequent choices. Both forces "
                   "upgrade before the same buy. Every arm forbids voluntary root-round upgrades and "
                   "no-buy arms forbid buying the target base card until the next round. All eight arms "
                   "share the original state and fresh per-root native RNG and opponent draws on each future.",
        analysis="Primary both-minus-neither placement improvement per controller and difference-of-contrasts. "
                 "Report factorial interaction, standalone and averaged effects under each controller and "
                 "controller differences. Average within root first; bootstrap 10,000 draws of roots stratified "
                 "by checkpoint seed and starting price. Golden deployment and reward spell casts are tracked "
                 "by visible card type, not entity ID or creation reason, and described all paths per arm.",
    )
    path = OUT / "protocol.json"
    routes.store.freeze(path, protocol)
    digest = routes.store.FINGERPRINT(path)
    table, raw_receipts = {}, {}
    for seed in routes.MODELS:
        model = c.load_policy(paths[seed][0], "cuda")
        own = [r for r in roots if r["seed"] == seed]
        for start in range(0, len(own), 2):
            subset = own[start:start+2]
            configs = list(product(subset, FUTURES, ARMS))
            shard = OUT / "raw" / f"{seed}-{start:02d}.json.gz"
            receipt = dict(protocol_sha256=digest, seed=seed, rows=len(configs), roots=[r["id"] for r in subset])
            rows = routes.replay_shard(shard, receipt, lambda: rollout(engine, model, bank, catalog, archives[seed], configs))
            indexed = routes.index_pairs(rows)
            if (set(indexed) != set(product(receipt["roots"], FUTURES, ARMS)) or set(table) & set(indexed)
                    or any(not 1 <= row["placement"] <= 8 or (row["forced_buy"], row["forced_upgrade"]) != ARMS[row["arm"]]
                           for row in rows)):
                raise ValueError("Invalid action delivery or unmatched terminal futures")
            table.update(indexed)
            rpath = shard.with_suffix(".receipt.json")
            raw_receipts[rpath.relative_to(OUT).as_posix()] = routes.store.FINGERPRINT(rpath)
            print(f"{seed}: completed {start + len(subset)}/{len(own)} roots", flush=True)
    if len({row["root_sha"] for row in table.values()}) != len(roots)*len(FUTURES):
        raise ValueError("Duplicate native start for distinct root/future pair")
    result = analysis(roots, table)
    routes.store.freeze(OUT / "evidence.json", dict(protocol_sha256=digest, terminal_rows=len(table),
                        reused_independent_roots=len(roots), new_futures=len(FUTURES), raw_receipts=raw_receipts,
                        **result))
    print(f"Finished {len(table)} paired terminal continuations", flush=True)


if __name__ == "__main__":
    run()
