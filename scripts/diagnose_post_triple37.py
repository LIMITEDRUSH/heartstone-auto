"""Describe visible follow-up paths in the locked post-triple trial."""
from collections import Counter

import evaluate_post_triple37 as trial
import report_post_triple37 as report


OUT = trial.OUT
routes, np = trial.routes, trial.np
FUTURES = trial.PHASES["confirm"]["futures"][4:]


def root_alternative(item):
    alternative = item["alternative"]
    if alternative["kind"] == "play" and alternative["card"] == item["purchase"]["golden_id"]:
        return "play_purchased_golden"
    if alternative["index"] == trial.L.A_MOVE:
        return "flip_hand_page"
    if alternative["index"] > trial.L.A_MOVE:
        return "move"
    return alternative["kind"]


def first_fight(row, root_turn):
    return row["combats"].get(str(root_turn), {})


def root_path(row, root):
    turn = root["root"]["turn"]
    events = [e for e in row["events"] if e["turn"] == turn]
    # The same card ID cannot distinguish old golden instances from the newly bought copy.
    golden_play = root["purchase"]["old_golden"] == 0 and any(
        e["kind"] == "play" and e["card"] == root["purchase"]["golden_id"] for e in events)
    reward = [e for e in events if e["kind"] == "play" and e["card"] == trial.factorial.REWARD]
    combat = first_fight(row, turn)
    combat_observed = bool(combat and not combat["truncated"])
    return dict(golden_play=golden_play, triple_reward_cast=bool(reward),
                reward_at_tier_two=any(e["tier"] == 2 for e in reward),
                upgrade_suppressed=row["root_upgrade_retries"] > 0,
                combat_observed=combat_observed,
                damage_taken=combat["damage"] if combat_observed and combat["outcome"] == "loss" else 0)


def describe_arm(table, roots, arm):
    metrics = Counter()
    for root in roots:
        for future in FUTURES:
            metrics.update(root_path(table[root["id"], future, arm], root))
    return dict(terminal_rows=len(roots)*len(FUTURES), **metrics)


def run():
    evidence = OUT / "evidence.json"
    digest = routes.store.FINGERPRINT(OUT / "protocol.json")
    roots = {}
    for seed in routes.MODELS:
        manifest = routes.read(OUT / "confirm" / f"roots-{seed}.json")
        if manifest["protocol_sha256"] != digest:
            raise ValueError("Manifest protocol mismatch")
        roots["confirm", seed] = manifest["items"]
    table = report.table_for(digest, "confirm", roots)
    members = [r for group in roots.values() for r in group]
    cells = [[r for r in roots["confirm", seed] if r["group"] == price] for seed, price in report.CELLS]
    means = {}
    for direction in ("up", "defer"):
        means[direction] = [[routes.pair_delta(table, r["id"], f"{direction}-growth", f"{direction}-model",
                                             FUTURES).mean() for r in cell] for cell in cells]
    main = (np.array(means["up"]) + np.array(means["defer"])) / 2
    directions = {k: report.stratified(v, f"whole_controller.{k}") for k, v in means.items()}
    directions["pooled"] = report.stratified(main, "whole_controller.pooled")
    result = dict(
        protocol_sha256=digest, evidence_sha256=routes.store.FINGERPRINT(evidence),
        scope="Exploratory whole-controller placement contrast under each assigned plan using primary confirm rows. "
              "Action traces, golden plays, reward casts, and combat damage describe observed paths after assignment.",
        matched_whole_controller_effects=directions,
        by_seed_price={f"{seed}.{price}": {k: float(np.mean(v[i])) for k, v in means.items()}
                       for i, (seed, price) in enumerate(report.CELLS)},
        roots=len(members), futures=len(FUTURES),
        root_alternatives=dict(Counter(root_alternative(m) for m in members)),
        root_alternatives_by_seed={str(seed): dict(Counter(root_alternative(m) for m in roots["confirm", seed]))
                                   for seed in routes.MODELS},
        root_turns_by_price={price: dict(Counter(m["root"]["turn"] for m in members if m["group"] == price))
                             for price in ("paid", "free")},
        frozen_root_prefers_upgrade=sum(m["first_model_action"] == trial.L.A_UPGRADE for m in members),
        root_turn_paths={arm: describe_arm(table, members, arm) for arm in trial.ARMS},
    )
    routes.store.freeze(OUT / "path-diagnostics.json", result)


if __name__ == "__main__":
    run()
