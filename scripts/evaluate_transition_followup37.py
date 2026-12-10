"""Compare immediate and one-turn-delayed transitions on new training-side roots."""
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import report_upgrade_routes37 as report
import test_upgrade_routes37 as routes


BASE = routes.OUT
DEST = BASE.parent / "transition-followup" / "route-test"
STARTS = {19001: 1_907_000_000, 29003: 1_908_000_000}
ARMS = ("free-model", "free-assisted", "wait-model", "wait-assisted", "up-model", "up-assisted")
SCREEN = tuple(range(1, 5))
CONFIRM = tuple(range(101, 117))
L, recruit, np = routes.L, routes.recruit, routes.np


def reserve_after_level(f, cards):
    tier = recruit._int(f[10], 6)
    gold = recruit._int(f[7], 10)
    price = recruit._int(f[11], 10)
    board = recruit._cards(cards, "board")
    return (np.count_nonzero(board) >= 5 and
            (price == 0 or gold - price >= (6 if tier >= 2 else 4)))


def next_action(meta, arm, step, turn, feats, cards, mask, scores, catalog, traits, tracker):
    direction, policy = arm.split("-")
    elapsed = turn - meta["root"]["turn"]
    if turn != tracker["turn"]:
        tracker.update(turn=turn, leveled=False, refreshes=0, positioned=False)
    if step == 0 and direction == "up":
        return L.A_UPGRADE, "decision_to_upgrade"
    if step == 0 and direction == "wait":
        return meta["hold_action"], "decision_to_hold_and_spend"
    if direction == "wait" and elapsed == 0:
        mask = mask.copy()
        scores = scores.copy()
        mask[L.A_UPGRADE] = False
        scores[L.A_UPGRADE] = -np.inf
    if policy == "model" or elapsed >= 5:
        return int(scores.argmax()), "frozen_policy"
    return routes.coaching.choose_action(
        feats, cards, mask, scores, catalog, traits, "growth", tracker,
        allow_upgrade=reserve_after_level(feats, cards),
    )


def screen_choices(index, manifest):
    picks = []
    for root in manifest["items"]:
        identity = root["id"]

        def average(arm):
            return np.mean([index[identity, f, arm]["placement"] for f in SCREEN])

        best_up = min((arm for arm in ARMS if arm.startswith("up-")), key=average)
        best_other = min((arm for arm in ARMS if not arm.startswith("up-")), key=average)
        lead = routes.pair_delta(index, identity, best_up, best_other, SCREEN)
        if lead.mean() >= 0.25 and (lead > 0).sum() >= 2:
            picks.append(dict(id=identity, direction="up", group=root["group"],
                              winner=best_up, opponent=best_other,
                              screen_lead=float(lead.mean())))
    return sorted(picks, key=lambda x: (x["group"], -x["screen_lead"], x["id"]))


def confirm(index, candidate):
    identity, winner = candidate["id"], candidate["winner"]
    baselines = dict.fromkeys((candidate["opponent"], "free-model"))
    effects = {}
    for arm in baselines:
        change = routes.pair_delta(index, identity, winner, arm, CONFIRM)
        interval = report.ops.interval(change)
        effects[arm] = dict(interval, half_means=[float(np.mean(x)) for x in np.split(change, 2)])
    retained = sum(
        all(index[identity, f, winner]["placement"] < index[identity, f, a]["placement"] for a in baselines)
        and report.development(index[identity, f, winner])["retained"] > 0 for f in CONFIRM
    )
    passed = bool(retained and all(
        v["mean"] >= 0.5 and v["ci95"][0] > 0 and min(v["half_means"]) > 0 for v in effects.values()
    ))
    places = {arm: [index[identity, f, arm]["placement"] for f in CONFIRM] for arm in (winner, *baselines)}
    return dict(candidate, effects=effects, successful_retained_futures=retained, passed=passed,
                placements=places)


def run():
    routes.torch.set_num_threads(2)
    engine, bank, catalog, paths, original_digest = routes.items_and_bank()
    base_protocol = routes.read(BASE / "protocol.json")
    protocol = dict(
        version=base_protocol["build"], engine=base_protocol["native"], weights=base_protocol["weights"],
        source_sha256=routes.store.FINGERPRINT(Path(__file__)), original_protocol=original_digest,
        training_bank=base_protocol["training_bank"], source_seeds=STARTS, halls_per_seed=64,
        roots_per_seed=dict(paid=8, ready=8), arms=ARMS, screen=SCREEN, confirmation=CONFIRM,
        controller="Existing visible growth controller for five rounds, with at least five bodies. Further "
                   "paid levels preserve four gold at tier one and six gold at tier two or above. "
                   "Free starts naturally. Wait takes the visible alternative and blocks leveling on root "
                   "round only. Up levels immediately. Model or assisted continuation is matched by arm.",
        selection="Screen all roots, keep each best immediate-up arm with >=0.25 lead and >=2 wins against "
                  "best non-forced-up arm. Confirm each screened candidate on all fresh streams against "
                  "that comparator and unrestricted frozen model. On both require >=0.5 lead, 95% lower "
                  "bound >0 and both halves positive. At least one dual-win path fields and keeps a matched card.",
        scope="Training-side replay opponents only. No operations exam or reserved Firestone data used.",
    )
    routes.store.freeze(DEST / "protocol.json", protocol)
    digest = routes.store.FINGERPRINT(DEST / "protocol.json")
    prior_roots = {
        item["native_seed"]
        for folder in (BASE, BASE / "stabilized")
        for path in folder.glob("roots-*.json")
        for item in routes.read(path)["items"]
    }
    results = {}
    with patch.multiple(
        routes, OUT=DEST, STARTS=STARTS, HALLS=64, ARMS=ARMS, SCREEN=SCREEN,
        key=lambda *tokens: routes.fnd.keyed("transition-followup-v1", *tokens),
        make_move=next_action,
    ):
        for seed in routes.MODELS:
            model = routes.c.load_policy(paths[seed][0], "cuda")
            manifest, archive = routes.capture(seed, engine, model, bank, catalog, digest)
            new_roots = {m["native_seed"] for m in manifest["items"]}
            if len(new_roots) != 16 or new_roots & prior_roots:
                raise ValueError("Selected roots overlap an earlier experiment")
            prior_roots.update(new_roots)
            print(f"{seed}: captured {len(new_roots)} new roots", flush=True)
            rows = routes.screen(seed, engine, model, bank, catalog, manifest, archive, digest)
            index = routes.index_pairs(rows)
            choices = screen_choices(index, manifest)
            routes.store.freeze(DEST / f"confirm-plan-{seed}.json",
                                dict(protocol_sha256=digest, candidates=choices))
            lookup = {m["id"]: m for m in manifest["items"]}
            confirmations = []
            for i, candidate in enumerate(choices):
                arms = tuple(dict.fromkeys((candidate["winner"], candidate["opponent"], "free-model")))
                configs = list(product((lookup[candidate["id"]],), CONFIRM, arms))
                receipt = dict(protocol_sha256=digest, seed=seed, candidate=candidate, rows=len(configs))
                raw = routes.replay_shard(
                    DEST / "raw" / f"confirmation-{seed}-{i:02d}.json.gz", receipt,
                    lambda: routes.terminal_routes(engine, model, bank, catalog, archive, configs),
                )
                result = confirm(routes.index_pairs(raw), candidate)
                confirmations.append(result)
                print(f"{seed}: confirmation {i+1}/{len(choices)} {candidate['id']} {result['passed']}", flush=True)
            results[str(seed)] = dict(
                roots=len(new_roots), screen_rows=len(rows), confirmation=confirmations,
                screen_means={group: {
                    arm: float(np.mean([v["placement"] for (_, _, a), v in index.items()
                                       if a == arm and lookup[v["id"]]["group"] == group]))
                    for arm in ARMS} for group in ("paid", "ready")},
                passed=dict(Counter(x["group"] for x in confirmations if x["passed"])),
            )
            del model
            routes.torch.cuda.empty_cache()
    routes.store.freeze(DEST / "summary.json", dict(protocol_sha256=digest, seeds=results))


if __name__ == "__main__":
    run()
