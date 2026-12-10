"""Audit paired upgrade-fork records from saved roots through terminal placements."""
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import orjson
from verify_curriculum37_stage1_verdict import splitmix64


RESULTS = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/upgrade-forks"
LOCAL = Path.home() / ".local/share/heartstone-37.2/runs/upgrade-forks-v1"
MODELS = (19001, 29003)


def read(path):
    return orjson.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def unpack(path):
    return orjson.loads(gzip.decompress(path.read_bytes()))


def verify_saved_roots(seed, meta):
    path = LOCAL / meta["archive_path"]
    assert meta["seed"] == seed and digest(path) == meta["native_snapshots_sha256"]
    saved = unpack(path)
    roots = {s["state_id"]: s for s in meta["states"]}
    assert roots.keys() == saved.keys()
    expected_hashes = {}
    mask64 = (1 << 64) - 1
    for key, source in saved.items():
        data = roots[key]
        native = source["native"]
        assert source["logical_hall"] == data["hall"] and source["sampler_seed"] == 1_791_000_000
        assert native["index"] == 0 and native["game"]["seed"] == data["hall_native_seed"]
        assert len(native["game"]["players"]) == len(source["sampler_done"]) == 8
        assert all(len(x) == 8 for x in source["filter"].values())
        assert all(not player["previous_warband"] for player in native["game"]["players"])
        assert int(native["game"]["turn"]) == data["turn"]
        source["sampler_rng"] = json.loads(source.pop("sampler_rng_json"))
        encoded = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(encoded).hexdigest() == data["state_sha256"]
        expected_hashes[key] = [data["state_sha256"]]
        for future in (1, 2):
            def number(tag):
                label = f"upgrade-forks-v1/{tag}/1791000000/{data['hall']}/{future}"
                return int.from_bytes(hashlib.blake2b(label.encode(), digest_size=8).digest(), "little")
            rng_seed = number("native")
            words = [splitmix64((rng_seed + j * 0x9e3779b97f4a7c15) & mask64) for j in range(4)]
            source["native"]["game"]["rng"]["s"] = words
            source["sampler_seed"] = number("opponents")
            serialized = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
            expected_hashes[key].append(hashlib.sha256(serialized).hexdigest())
        assert len(set(expected_hashes[key])) == 3
    return roots, expected_hashes


def assert_numerical_group(records, reference):
    """Apply identical hall draws to mean arm outcomes, then subtract paired samples."""
    grouped = defaultdict(list)
    for hall, observations in records:
        grouped[hall].append(observations)
    outcomes = np.array([np.mean(grouped[k], axis=0) for k in sorted(grouped)])
    assert len(grouped) == reference["halls"] and len(records) == reference["states"]
    if not records:
        return
    rng = np.random.default_rng(179)
    indices = rng.integers(len(outcomes), size=(10_000, len(outcomes)))
    def estimands(arms):
        stay, up, stay_assist, up_assist = np.moveaxis(arms, -2, 0)
        return {"stay_model": stay, "up_model": up, "stay_assist": stay_assist, "up_assist": up_assist,
                "up_minus_stay_model": up - stay, "up_minus_stay_assist": up_assist - stay_assist,
                "assist_after_up": up_assist - up, "assist_after_stay": stay_assist - stay,
                "interaction": (up_assist - stay_assist) - (up - stay)}
    estimates = estimands(outcomes.mean(axis=0))
    # Bound peak memory when hundreds of score columns are reported.
    samples = defaultdict(list)
    for chunk in np.array_split(indices, 20):
        for label, values in estimands(outcomes[chunk].mean(axis=1)).items():
            samples[label].append(values)
    for label, point in estimates.items():
        bounds = np.percentile(np.concatenate(samples[label]), [2.5, 97.5], axis=0)
        for i, measure in enumerate(("placement", "first", "top4", "eighth")):
            published = reference["estimates"][label][measure]
            np.testing.assert_allclose(point[i], published["estimate"], atol=1e-10)
            if len(outcomes) > 1:
                np.testing.assert_allclose(bounds[:, i], published["ci95"], atol=1e-9)


def audit_seed(seed):
    manifest = read(RESULTS / f"states-{seed}.json")
    roots, expected_hashes = verify_saved_roots(seed, manifest)
    halls = {h["hall"]: h for h in manifest["source_games"]}
    sets = defaultdict(dict)
    seen, matched, raw_rows, traced_retention = set(), 0, 0, 0
    deferrals = defaultdict(Counter)
    funnel = defaultdict(Counter)
    for receipt_path in sorted((RESULTS / "raw").glob(f"{seed}-*.receipt.json")):
        receipt = read(receipt_path)
        assert receipt["protocol_sha256"] == digest(RESULTS / "protocol.json")
        assert receipt["policy_sha256"] == read(RESULTS / "input-audit.json")["policies"][str(seed)]["sha256"]
        archive = receipt_path.with_name(receipt_path.name.replace(".receipt.json", ".json.gz"))
        assert digest(archive) == receipt["sha256"]
        rows = unpack(archive)
        assert len(rows) == receipt["rows"]
        for r in rows:
            key = r["state_id"]
            state = roots[key]
            hall = halls[state["hall"]]
            assert state["preferred_action"] == hall["actions"][state["action_index"]]
            assert all(r[f] == state[f] for f in ("turn", "hall", "price", "state_sha256", "preferred_action",
                                                    "best_non_upgrade_action", "filtered_mask_sha256", "score_sha256"))
            assert r["root"] == state["root"] and r["placement"] in range(1, 9)
            assert r["root_action"] == (3 if r["immediate"] == "up" else state["best_non_upgrade_action"])
            future = r["future"]
            assert r["fork_sha256"] == expected_hashes[key][future]
            assert r["illegal_actions"] == 0 and np.isclose(r["final_reward"], 1 - 2 * (r["placement"]-1)/7)
            actions = r["learner_actions"]
            assert len(actions) == r["actions"] and actions[0] == r["root_action"]
            assert hashlib.sha256(orjson.dumps(actions)).hexdigest() == r["action_trace_sha256"]
            arm = 2 * int(r["assist"]) + int(r["immediate"] == "up")
            identity = (key, future, arm)
            assert identity not in seen
            seen.add(identity)
            sets[key][future, arm] = r["placement"]
            if future == 0 and not r["assist"] and r["root_action"] == state["preferred_action"]:
                assert r["placement"] == hall["placement"]
                assert actions == hall["actions"][state["action_index"]:]
                matched += 1
            trace = r["trace"]
            assert trace["fork_was_override"] == (r["root_action"] != state["preferred_action"])
            for t, v in trace["turns"].items():
                if not r["assist"]:
                    assert v["assisted_changes"] == 0
                if not v["end"] or "board_eids" not in v["end"]:
                    continue
                ids = set(v["end"]["board_eids"])
                assert len(ids) == v["end"]["board_size"]
                for evt in v["events"]:
                    if evt.get("retained_at_end") is not None:
                        assert evt["retained_at_end"] == (evt["eid"] in ids)
                        traced_retention += 1
            if r["immediate"] == "stay" and not r["assist"]:
                continued = [int(t) - r["turn"] for t, record in trace["turns"].items()
                             for evt in record["events"] if evt["kind"] == "upgrade"]
                group = deferrals[(r["window"], r["preferred_upgrade"])]
                group["paths"] += 1
                group["upgrade_next_click"] += len(actions) > 1 and actions[1] == 3
                group["upgrade_same_turn"] += 0 in continued
                group["upgrade_by_next_turn"] += bool(continued)
            # Count each trajectory once per step in the funnel. Repeated visible shop reads
            # must not multiply an offer. Origin tier is fixed at the saved decision.
            turns = list(trace["turns"].values())
            shop = [card for t in turns for v in t["shop_views"]
                    if v["source"] == "normal" and v["tier"] > r["root"]["tier"] for card in v["cards"]]
            buys, plays = set(), set()
            for t in turns:
                higher_shop = {card["card"] for view in t["shop_views"] if view["source"] == "normal"
                               and view["tier"] > r["root"]["tier"] for card in view["cards"]
                               if card["minion"] and card["above_start_tier"] and card["buyable"]}
                higher = t["start"]["tier"] > r["root"]["tier"]
                for event in t["events"]:
                    if event["kind"] == "upgrade":
                        higher = True
                    if (higher and event["kind"] == "buy" and not event.get("is_fork") and event["minion"]
                            and event["card"] in higher_shop and event["eid"] is not None):
                        buys.add(event["eid"])
                    if event["kind"] == "play" and event["eid"] in buys:
                        plays.add(event["eid"])
            end = trace["turns"].get(str(r["turn"] + 1), {}).get("end")
            for category in ("all", r["window"]):
                stream = funnel[category, r["immediate"], r["assist"]]
                stream["paths"] += 1
                stream["above_start_tier_minion_offered_normal_shop"] += any(c["minion"] and c["above_start_tier"] for c in shop)
                stream["above_start_tier_minion_buyable_normal_shop"] += any(c["minion"] and c["above_start_tier"] and c["buyable"] for c in shop)
                stream["bought_above_start_tier_minion"] += bool(buys)
                stream["bought_and_played_same_entity"] += bool(buys & plays)
                if end and "board_eids" in end:
                    stream["observed_window_end_board"] += 1
                    stream["bought_played_retained_same_entity"] += bool(buys & plays & set(end["board_eids"]))
                    stream["bought_played_with_observed_end"] += bool(buys & plays)
            raw_rows += 1
    expected = set(itertools.product(range(3), range(4)))
    assert matched == len(roots) and all(set(sets[k]) == expected for k in roots)
    assert len(sets) == len(roots) and raw_rows == 12 * len(roots)
    strata = defaultdict(list)
    for key, outcomes in sets.items():
        state = roots[key]
        places = np.array([[outcomes[f, a] for a in range(4)] for f in range(3)])
        values = np.stack((places, places == 1, places <= 4, places == 8), axis=-1)
        means = values.mean(axis=0)
        for group in ("all", state["window"], "preferred_up" if state["preferred_upgrade"] else "preferred_stay"):
            strata[group].append((state["hall"], means))
        strata["original_only"].append((state["hall"], values[0]))
        strata["rerandomized_only"].append((state["hall"], values[1:].mean(axis=0)))
    summary = dict(halls=len(halls), roots=len(roots), completed_branches=raw_rows,
                   original_stream_policy_action_and_placement_matches=matched,
                   checked_entity_retention_events=traced_retention,
                   higher_tier_shop_path_counts=[dict(group=k[0], immediate=k[1], assist=k[2], **n)
                                                 for k, n in sorted(funnel.items())],
                   deferral_within_two_turns=[dict(window=k[0], initially_preferred_upgrade=k[1], **n)
                                              for k, n in sorted(deferrals.items())])
    return summary, strata


def main():
    published = read(RESULTS / "stats.json")
    first_halls = None
    output = {}
    for seed in MODELS:
        manifest = read(RESULTS / f"states-{seed}.json")
        halls = [(row["hall"], row["hall_native_seed"], row["initial_sha256"]) for row in manifest["source_games"]]
        assert len(halls) == len(set(halls)) == 48
        if first_halls is not None:
            assert first_halls == halls
        first_halls = halls
        summary, samples = audit_seed(seed)
        model = published["seeds"][str(seed)]
        refs = {"all": model["all"], **model["subgroups"], **model["futures_sensitivity"]}
        for group, ref in refs.items():
            assert_numerical_group(samples.get(group, []), ref)
        for stream in summary["higher_tier_shop_path_counts"]:
            if stream["group"] != "all":
                continue
            name = stream["immediate"] + ("_assist" if stream["assist"] else "_model")
            counts = model["component_flow"][name]["path_and_entity_counts"]
            for ours, theirs in (("above_start_tier_minion_offered_normal_shop","higher_shown_paths"),
                                 ("above_start_tier_minion_buyable_normal_shop","higher_buyable_paths"),
                                 ("bought_above_start_tier_minion","bought_higher_paths"),
                                 ("bought_and_played_same_entity","bought_played_higher_paths"),
                                 ("bought_played_retained_same_entity","bought_played_retained_higher_paths")):
                assert stream.get(ours, 0) == counts.get(theirs, 0), (seed, name, ours)
        output[str(seed)] = summary
    record = {"statistics_sha256": digest(RESULTS / "stats.json"),
              "groups_checked": "overall, windows, model preference, original and reseeded-only futures",
              "shop_counts_unit": "raw continuations, any event within the fork turn and next recruit; exact end-board eid where observed",
              "seeds": output}
    dest = RESULTS / "independent-verification.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(dest)
    print("Verified both frozen models, all branch quartets, native snapshots, terminal rewards and grouped intervals.")


if __name__ == "__main__":
    main()
