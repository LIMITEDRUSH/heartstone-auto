"""Paired normal-start development evaluation for a 37.2 PPO preference trial."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import evaluate_midgame_ab37 as prior
import report_midgame_ab37 as metrics
import test_upgrade_routes37 as routes
from evaluate_triple_upgrade37 import REWARD, golden_count


fnd, c, np, L = routes.fnd, routes.c, routes.np, routes.L
ROOT = prior.train.ROOT.parent / "triple-action-preference-ab-v1"
RESULTS = fnd.OUT.parent / "triple-action-preference-ab"
OUT = RESULTS / "development"
FIELDS = {"recorded": (1_971_000_000, 256), "script": (1_972_000_000, 128)}
BLOCK = 32
MIN_DEVELOPMENT_GAIN = 0.20


class RecruitLedger(c.direct.UpgradeLobbies):
    """Verify native golden creations and track when the unassisted policy upgrades."""

    def __init__(self, env, n, catalog):
        super().__init__(env, n)
        self.catalog = catalog
        self.triples = [[] for _ in range(n)]
        self.reward_turns = [[] for _ in range(n)]
        self.opportunities = [set() for _ in range(n)]
        self.free = [{} for _ in range(n)]
        self.three = [None] * n
        self.local_upgrades = [[] for _ in range(n)]
        self.visible_triple_offers_on_upgrade = [[] for _ in range(n)]

    def step(self, actions):
        purchases = []
        for raw_lane in np.flatnonzero(self.live & self.obs["ready"][::self.width]):
            lane = int(raw_lane)
            slot = lane * self.width
            f = self.obs["features"][slot]
            if f[1]:
                continue
            turn = routes.recruit._int(f[0], 20)
            tier = routes.recruit._int(f[10], 6)
            action = int(actions[slot])
            decision = int(self.actions[lane])
            legal = self.obs["action_mask"][slot]
            cards = self.obs["cards"][slot]
            if action == L.A_UPGRADE:
                self.local_upgrades[lane].append(dict(turn=turn, tier_before=tier, decision=decision))
            if tier >= 3 or (tier == 2 and action == L.A_UPGRADE):
                if self.three[lane] is None:
                    self.three[lane] = turn
            if tier == 1 and f[11] == 0 and legal[L.A_UPGRADE]:
                self.free[lane][turn] = self.free[lane].get(turn, False) or action == L.A_UPGRADE
            if not 4 <= turn <= 12:
                continue
            if L.A_PLAY <= action < L.A_MAGNETIZE:
                hand = routes.recruit._cards(cards, "hand")
                key = int(hand[(action - L.A_PLAY) // L.N_POS])
                if key and self.catalog.cards[key]["id"] == REWARD:
                    self.reward_turns[lane].append(turn)
            if not f[L.F["pending"][0]]:
                continue
            owned = Counter(
                int(k) for zone in ("hand", "board") for k in routes.recruit._cards(cards, zone) if k
            )
            shop = routes.recruit._cards(cards, "shop")
            offers = {
                L.A_BUY + index: int(key) for index, key in enumerate(shop)
                if key and legal[L.A_BUY + index] and owned[int(key)] == 2
                and self.catalog.cards[int(key)]["golden_id"]
            }
            self.opportunities[lane].update((turn, self.catalog.cards[key]["id"]) for key in offers.values())
            if action == L.A_UPGRADE and offers:
                player = c.orjson.loads(self.env.save(lane))["game"]["players"][0]
                self.visible_triple_offers_on_upgrade[lane].append(dict(
                    turn=turn, tier_before=tier, decision=decision,
                    offers=[player["shop"][a - L.A_BUY]["sid"] for a in sorted(offers)],
                ))
            elif action in offers:
                key = offers[action]
                golden = self.catalog.by_id[self.catalog.cards[key]["golden_id"]]["cid"]
                player = c.orjson.loads(self.env.save(lane))["game"]["players"][0]
                offer_identity = player["shop"][action - L.A_BUY]["sid"]
                purchases.append((lane, turn, tier, decision, offer_identity, golden, golden_count(player, golden),
                                  self.catalog.cards[key]["id"]))
        result = super().step(actions)
        for lane, turn, tier, decision, offer_identity, golden, old, card in purchases:
            if not self.live[lane]:
                continue
            player = c.orjson.loads(self.env.save(lane))["game"]["players"][0]
            if golden_count(player, golden) > old:
                self.triples[lane].append(dict(
                    turn=turn, tier=tier, card=card, decision=decision, offer=offer_identity,
                ))
        return result


def cold_block(engine, model, bank, catalog, seed, offset):
    instances = []

    def instrument(env, count):
        ledger = RecruitLedger(env, count, catalog)
        instances.append(ledger)
        return ledger

    with patch.object(c.direct, "UpgradeLobbies", side_effect=instrument):
        rows = c.direct.score(engine, model, bank, seed, BLOCK, offset)
    ledger, = instances
    for lane, row in enumerate(rows):
        if [{k: u[k] for k in ("turn", "tier_before")} for u in row["upgrades"]] != [
            {k: u[k] for k in ("turn", "tier_before")} for u in ledger.local_upgrades[lane]
        ]:
            raise ValueError("Chronological level events differ from the original ledger")
        row.update(
            tier3_turn=ledger.three[lane], free_tier_one=ledger.free[lane],
            visible_triple_offers=sorted(ledger.opportunities[lane]),
            verified_triples=ledger.triples[lane], triple_reward_turns=ledger.reward_turns[lane],
            voluntary_upgrade_trace=ledger.local_upgrades[lane],
            visible_triple_offers_on_upgrade=ledger.visible_triple_offers_on_upgrade[lane],
        )
    return rows


def load_weights():
    weights = {f"{seed}-parent": prior.train.parent(seed) for seed in routes.MODELS}
    receipt_data = {}
    for seed in routes.MODELS:
        own = []
        for arm in ("A", "B"):
            folder = ROOT / arm / f"seed-{seed}"
            receipt = routes.read(folder / "final.json")
            if (receipt["seed"], receipt["arm"], receipt["parent_sha256"]) != (seed, arm, weights[f"{seed}-parent"][1]):
                raise ValueError("A policy has the wrong lineage")
            if receipt["cumulative_ppo"] != 6_000_000 + receipt["added_ppo"] or receipt["added_ppo"] <= 0:
                raise ValueError("A policy lacks a valid completed PPO budget")
            if receipt.get("exported_policy_bias", 0) != 0:
                raise ValueError("Cold evaluation requires an unassisted policy export")
            path = folder / f"policy-{receipt['cumulative_ppo']}.pt"
            if routes.store.FINGERPRINT(path) != receipt["policy_sha256"]:
                raise ValueError("A policy has the wrong checkpoint hash")
            weights[f"{seed}-{arm}"] = path, receipt["policy_sha256"]
            receipt_data[f"{seed}-{arm}"] = receipt
            own.append((receipt["added_ppo"], receipt["optimizer_steps"]))
        if own[0] != own[1]:
            raise ValueError("A and B used unequal effective PPO samples or optimizer steps")
    if len({v["added_ppo"] for v in receipt_data.values()}) != 1:
        raise ValueError("Training seeds have unequal completed budgets")
    return weights, receipt_data


def pair_rows(by_label, count):
    originals = None
    for rows in by_label.values():
        if [r["game"] for r in rows] != list(range(count)) or len(rows) != count:
            raise ValueError("Development field is missing paired matches")
        hashes = [r["initial_sha256"] for r in rows]
        if len(set(hashes)) != count or (originals is not None and hashes != originals):
            raise ValueError("Development policies did not play identical original lobbies")
        originals = hashes


def summary(rows):
    normal = metrics.cold_metrics(rows)
    normal.update(
        triple_offer_games=sum(bool(r["visible_triple_offers"]) for r in rows),
        verified_triple_games=sum(bool(r["verified_triples"]) for r in rows),
        verified_triples=sum(len(r["verified_triples"]) for r in rows),
        triple_reward_games=sum(bool(r["triple_reward_turns"]) for r in rows),
        upgraded_after_same_turn_triple_games=sum(
            any(t["tier"] == u["tier_before"] and t["turn"] == u["turn"] and t["decision"] < u["decision"]
                for t in r["verified_triples"] for u in r["voluntary_upgrade_trace"]) for r in rows
        ),
        matched_triple_after_same_turn_upgrade_games=sum(
            any(t["tier"] == u["tier_before"] + 1 and t["turn"] == u["turn"] and t["decision"] > u["decision"]
                and t["offer"] in u["offers"]
                for t in r["verified_triples"] for u in r["visible_triple_offers_on_upgrade"]) for r in rows
        ),
    )
    return normal


def analyze(fields):
    result = {}
    for field, runs in fields.items():
        pair_rows(runs, FIELDS[field][1])
        differences = {
            reference: {str(seed): metrics.pair_cold(runs[f"{seed}-B"], runs[f"{seed}-{reference}"])
                        for seed in routes.MODELS}
            for reference in ("A", "parent")
        }
        # The two frozen seeds share the initial lobby list. Group those outcomes before resampling.
        paired_lobbies = [
            np.mean([
                runs[f"{seed}-A"][i]["placement"] - runs[f"{seed}-B"][i]["placement"]
                for seed in routes.MODELS
            ]) for i in range(FIELDS[field][1])
        ]
        combined = routes.fnd.np.array(paired_lobbies, dtype=float)
        favorable = metrics.ops.interval(combined)
        result[field] = dict(
            metrics={k: summary(v) for k, v in runs.items()},
            B_minus_reference=differences, combined_B_gain=favorable,
        )
    recorded = result["recorded"]
    comparisons = recorded["B_minus_reference"]
    favorable = recorded["combined_B_gain"]
    behavior_up = all(
        recorded["metrics"][f"{s}-B"]["upgraded_after_same_turn_triple_games"]
        + recorded["metrics"][f"{s}-B"]["matched_triple_after_same_turn_upgrade_games"] > 0 for s in routes.MODELS
    )
    result["development_candidate"] = dict(
        passes_rank=bool(favorable["mean"] >= MIN_DEVELOPMENT_GAIN and favorable["ci95"][0] > 0
                        and all(comparisons["A"][str(s)]["placement"]["mean"] < 0 for s in routes.MODELS)
                        and all(comparisons["parent"][str(s)]["placement"]["mean"] <= 0 for s in routes.MODELS)),
        observed_unassisted_same_turn_triple_and_level_both_seeds=behavior_up,
        completion_scope="Cold performance and behavior only. Requires separate positive/negative decision and "
                         "execution check on unseen roots before a development solve. No stage-six decision.",
    )
    return result


def validate_sources(training):
    evaluator = c.direct.audit.episode_seeds
    training_spec = routes.read(training)
    cohort_size = training_spec["rollout_cohort"]
    cohort_stride = training_spec["rollout_cohort_stride"]
    external = [c.direct.PROTOCOL, c.direct.pilot.PROTOCOL]
    excluded = set()
    for path in external:
        historical = routes.read(path)
        for spec in historical["fields"].values():
            excluded.update(evaluator(spec["first_seed"], historical["games_per_field_per_policy"], BLOCK))
    for path in (fnd.OUT / "exam-manifest.json", fnd.OUT / "warmstart-manifest.json"):
        excluded.update(item["native_seed"] for item in routes.read(path)["items"])
    for config in prior.FIELDS.values():
        excluded.update(evaluator(config["seed"], config["games"], BLOCK))
    for path in (fnd.OUT.parent / "transition-followup").rglob("roots-*.json"):
        manifest = routes.read(path)
        excluded.update(manifest.get("all_native_seeds", []))
        excluded.update(item["native_seed"] for item in manifest.get("items", [])
                        if "native_seed" in item)
    # Update entries expose the exact seed schedule actually used by both on-policy arms.
    ppo_halls = set()
    for seed in routes.MODELS:
        updates = sorted((ROOT / f"seed-{seed}" / "updates").glob("*.json"))
        if not updates:
            raise ValueError("PPO updates are missing")
        for path in updates:
            row = routes.read(path)
            if not {"seed", "cohorts"} <= row.keys():
                raise ValueError("PPO update omitted its source schedule")
            # Include a conservative superset of lanes and fresh cohorts.
            for index in range(max(row["cohorts"].values())):
                ppo_halls.update(evaluator(row["seed"] + index * cohort_stride, cohort_size, cohort_size))
    roots = set().union(*(evaluator(base, n, BLOCK) for base, n in FIELDS.values()))
    if len(roots) != sum(n for _, n in FIELDS.values()) or roots & (excluded | ppo_halls):
        raise ValueError("Development normal starts overlap another field or used training lobbies")
    return dict(development=len(roots), prior=len(excluded), ppo=len(ppo_halls), overlap=0,
                train_protocol_sha256=routes.store.FINGERPRINT(training))


def run(mode):
    c.torch.set_num_threads(2)
    engine = c.direct.run.exam.full_environment()
    banks, metadata, catalog = fnd.banks(engine)
    catalog.by_id = {card["id"]: card for card in catalog.cards.values()}
    if mode == "smoke":
        model = c.load_policy(prior.train.parent(19001)[0], "cuda")
        sample = cold_block(engine, model, banks["exam"], catalog, 1_970_000_000, 0)
        pair_rows({"sanity": sample}, BLOCK)
        print(summary(sample), flush=True)
        return
    weights, receipts = load_weights()
    training = RESULTS / "training-protocol.json"
    provenance = validate_sources(training)
    protocol = dict(
        native=engine.build_info()["source_hash"], build=engine.game_version(), fields=FIELDS,
        validation_bank=metadata["exam"], inputs={k: v[1] for k, v in weights.items()},
        receipts=receipts, isolation=provenance,
        statistical_rule="Paired original simulator lobbies, using the same fixed 40-source development archive. "
                         "Two seed results separately; paired lobbies averaged over the two frozen seeds before resampling.",
        candidate_mean_gain_minimum=MIN_DEVELOPMENT_GAIN, evaluator_sha256=routes.store.FINGERPRINT(Path(__file__)),
        scope="Fresh normal starts for development only. No sealed holdout and no production promotion.",
    )
    routes.store.freeze(OUT / "protocol.json", protocol)
    digest = routes.store.FINGERPRINT(OUT / "protocol.json")
    fields = {k: {} for k in FIELDS}
    for name, (path, weight_hash) in weights.items():
        model = c.load_policy(path, "cuda")
        for field, (start, count) in FIELDS.items():
            selected_bank = banks["exam"] if field == "recorded" else None
            rows = []
            for offset in range(0, count, BLOCK):
                receipt = dict(protocol_sha256=digest, checkpoint_sha256=weight_hash, label=name,
                               field=field, block_seed=start + offset, rows=BLOCK)
                shard = OUT / "raw" / field / name / f"{offset:03d}.json.gz"
                rows.extend(prior.receipt(shard, receipt, lambda: cold_block(
                    engine, model, selected_bank, catalog, start + offset, offset
                )))
            fields[field][name] = rows
            print(name, field, summary(rows), flush=True)
        del model
        c.torch.cuda.empty_cache()
    result = analyze(fields)
    routes.store.freeze(OUT / "summary.json", dict(protocol_sha256=digest, **result))
    print(result["development_candidate"], flush=True)


def main():
    global ROOT, RESULTS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run"))
    parser.add_argument("--run-directory", type=Path, default=ROOT)
    parser.add_argument("--results-directory", type=Path, default=RESULTS)
    args = parser.parse_args()
    ROOT, RESULTS = args.run_directory, args.results_directory
    OUT = RESULTS / "development"
    run(args.mode)


if __name__ == "__main__":
    main()
