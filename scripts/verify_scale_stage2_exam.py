"""Verify the finished 3M exam from compressed game records, using only CPU and NumPy."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import verify_curriculum37_stage1_verdict as audit


PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "results/curriculum-37.2/scale-3m"
RUNS = Path.home() / ".local/share/heartstone-37.2/runs"
SEEDS = (19001, 29003)
FIELDS = {"script": 958_000_000, "recorded": 959_000_000}
N = 256
BLOCK = 32
TURNS = (7, 8, 9)
METRICS = ("tier", "board_size", "total_atk_hp")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def model_hashes(plan):
    hashes = {"script": "native bot"}
    for seed in SEEDS:
        folder = f"seed-{seed}"
        for budget, run_name in ((1_000_000, "curriculum-stage2-cold-v1"), (3_000_000, "stage2-cold-budget-3m-v1")):
            directory = RUNS / run_name / folder
            if budget == 3_000_000:
                final = audit.read(directory / "final.json")
                require(final["budget"] == budget, f"Wrong final budget for {seed}")
                expected = final["policy_sha256"]
            else:
                expected = plan["starting_checkpoints"][str(seed)]["policy_sha256"]
            digest = audit.sha(directory / f"policy-{budget}.pt")
            require(digest == expected, f"Model digest mismatch at {directory}")
            hashes[f"{seed}-{budget}"] = digest
    return hashes


def native_seed_check():
    """Reconstruct game_seed(lane, 0) from each completed Stage 2 update's actual cohorts."""
    groups = {field: audit.episode_seeds(start, N, BLOCK) for field, start in FIELDS.items()}
    for seed in SEEDS:
        folder = f"seed-{seed}"
        source = RUNS / "curriculum-stage2-cold-v1" / folder
        extension = RUNS / "stage2-cold-budget-3m-v1" / folder
        protocol = audit.read(source / "protocol.json")
        width = protocol["config"]["n_games"]
        files = [*sorted((source / "updates").glob("*.json")), *sorted((extension / "updates").glob("*.json"))]
        expected = int(audit.read(extension / "progress.json")["iteration"])
        require([int(p.stem) for p in files] == list(range(1, expected + 1)), f"Missing training logs for {seed}")
        ids, total_games, total_used = set(), 0, 0
        for i, path in enumerate(files):
            update = audit.read(path)
            start = protocol["seed_base"] + 10_000 * i
            require(update["seed"] == start and update["games"] == width * update["cold_cohorts"],
                    f"Unexpected sampler at {path}")
            ids.update(audit.episode_seeds(start, update["games"], width))
            total_games += update["games"]
            total_used += update["used"]
        require(len(ids) == total_games and total_used == 3_000_000, f"Repeated or incomplete training for {seed}")
        groups[f"stage2-training-{seed}"] = ids
    require(all(len(groups[field]) == N for field in FIELDS)
            and len(set().union(*groups.values())) == sum(map(len, groups.values())),
            "Native seed overlap within or between training and exam cohorts")
    return {name: {"episodes": len(ids), "sorted_uint64_le_sha256": hashlib.sha256(
        b"".join(seed.to_bytes(8, "little") for seed in sorted(ids))).hexdigest()} for name, ids in groups.items()}


def get_rows(field, label, model_hash, plan, implementation):
    rows, receipts = [], []
    for offset in range(0, N, BLOCK):
        directory = REPORT / "games" / field / label / str(offset)
        raw = directory / "games.json.gz"
        receipt = audit.read(directory / "receipt.json")
        identity = dict(field=field, label=label, policy_sha256=model_hash,
                        seed=FIELDS[field] + offset, games=BLOCK, engine=plan["native"],
                        bank=plan["exam_sha256"] if field == "recorded" else None,
                        inference="greedy CUDA BF16", evaluator=implementation["scale_stage2_exam.py"],
                        diagnostic_driver=implementation["diagnose_recorded_games.py"])
        require(identity == receipt["identity"] and audit.sha(raw) == receipt["raw_sha256"],
                f"Input or receipt digest mismatch at {directory}")
        receipts.append(receipt["raw_sha256"])
        with gzip.open(raw) as stream:
            part = json.load(stream)
        require([r["game"] for r in part] == list(range(offset, offset + BLOCK)), f"Wrong game IDs at {directory}")
        for row in part:
            require(row["actions"] > 0 and row["rejected"] == row["outside_mask"] == 0,
                    f"Invalid action ledger at {directory}")
            reached = row["recruits_reached"]
            require(1 <= row["placement"] <= 8 and reached == sorted(set(reached)) and reached,
                    f"Invalid placement or recruitment ledger at {directory}")
            for turn, board in row["end_recruit"].items():
                require(int(turn) in TURNS and int(turn) in reached and 0 <= board["board_size"] <= 7
                        and board["tier"] >= 1, f"Invalid recruit snapshot at {directory}")
        rows.extend(part)
    return rows, receipts


def middle(rows):
    result = {}
    for turn in TURNS:
        snapshots = [r["end_recruit"][str(turn)] for r in rows if str(turn) in r["end_recruit"]]
        result[str(turn)] = dict(
            reached=sum(turn in r["recruits_reached"] for r in rows),
            reached_next=sum(turn + 1 in r["recruits_reached"] for r in rows),
            snapshot_count=len(snapshots),
            median={k: float(np.median([b[k] for b in snapshots])) for k in METRICS} if snapshots else {})
    return result


def deltas(rows, refs, ranks, baseline):
    comparison = audit.paired(ranks, baseline)
    rates = {}
    for name, predicate in (("first", lambda x: x == 1), ("top4", lambda x: x <= 4), ("eighth", lambda x: x == 8)):
        values = predicate(ranks).astype(int) - predicate(baseline).astype(int)
        rates[name] = dict(estimate=float(values.mean()), ci95=audit.interval(values))
    comparison["first_rate_difference"] = rates["first"]
    comparison["middle"] = {}
    for turn in TURNS:
        key = str(turn)
        selected = [(a["end_recruit"][key], b["end_recruit"][key]) for a, b in zip(rows, refs, strict=True)
                    if key in a["end_recruit"] and key in b["end_recruit"]]
        reach = np.array([int(turn in a["recruits_reached"]) - int(turn in b["recruits_reached"])
                          for a, b in zip(rows, refs, strict=True)])
        comparison["middle"][key] = dict(
            reached_rate_difference=float(reach.mean()), reached_rate_ci95=audit.interval(reach),
            both_snapshots=len(selected),
            conditional_median_delta={k: float(np.median([a[k] - b[k] for a, b in selected]))
                                      for k in ("tier", "total_atk_hp")} if selected else {})
    return comparison, rates


def main():
    results_file = REPORT / "results.json"
    if not results_file.is_file():
        raise SystemExit("Both field reports must be complete before this audit can read any games.")
    published = audit.read(results_file)
    plan = audit.read(REPORT / "plan.json")
    implementation = audit.read(REPORT / "implementation.json")
    require(all(audit.sha(PROJECT / "scripts" / name) == sha for name, sha in implementation.items()),
            "Frozen evaluator or training source changed")
    require(published["plan_sha256"] == audit.sha(REPORT / "plan.json")
            and (plan["build"], plan["native"]) == ("37.2.0.258741", "6c2afe6701810e7c")
            and plan["evaluation"]["seeds"] == FIELDS and plan["evaluation"]["games_per_condition"] == N
            and plan["evaluation"]["batch"] == BLOCK, "Unexpected protocol")
    provenance = audit.read(PROJECT / "results/diagnosis-37.2/opponents/provenance.json")
    sources = provenance["frozen_game_ids"]
    require(audit.sha(PROJECT / "results/patch-37.2/transfer/exam-boards.json")
            == provenance["frozen_sha256"] == plan["exam_sha256"] and provenance["complete_frozen_sources"]
            and len(set(sources)) == published["independent_source_games_in_recorded_bank"] == 11
            and sum(provenance["sources"][s]["frozen_boards"] for s in sources) == published["boards"] == 116,
            "Recorded opposition provenance mismatch")
    policies = model_hashes(plan)
    all_hashes, fields = set(), {}
    for field in FIELDS:
        per_label, ranks, summaries, digests, rate_tables = {}, {}, {}, {}, {}
        reference_lobbies = None
        for label, policy in policies.items():
            rows, digests[label] = get_rows(field, label, policy, plan, implementation)
            per_label[label] = rows
            lobbies = [r["initial_sha256"] for r in rows]
            if reference_lobbies is None:
                require(len(set(lobbies)) == N and all_hashes.isdisjoint(lobbies), f"Repeated lobby in {field}")
                reference_lobbies = lobbies
                all_hashes.update(lobbies)
            require(lobbies == reference_lobbies, f"Lobby pairing mismatch in {field}, {label}")
            ranks[label], summary = audit.rows_summary(rows)
            summaries[label] = dict(summary, middle=middle(rows))
        comparisons = {"candidate_minus_1m": {}, "candidate_minus_bot": {}}
        for seed in SEEDS:
            label = f"{seed}-3000000"
            for name, ref in (("candidate_minus_1m", f"{seed}-1000000"), ("candidate_minus_bot", "script")):
                comp, rates = deltas(per_label[label], per_label[ref], ranks[label], ranks[ref])
                comparisons[name][str(seed)] = comp
                rate_tables[f"{label}_minus_{ref}"] = rates
        reconstructed = dict(summary=summaries, **comparisons)
        require(reconstructed == published["endpoints"][field] == audit.read(REPORT / f"{field}-results.json"),
                f"Published endpoint mismatch in {field}")
        for summary in summaries.values():
            summary["first"] = summary["rank_counts"]["1"]
            summary["rates"] = {k: summary[k] / N for k in ("first", "top4", "eighth")}
        fields[field] = dict(verified_raw_sha256=digests, paired_initial_states=N,
                             ordered_initial_states_sha256=hashlib.sha256("".join(reference_lobbies).encode()).hexdigest(),
                             **reconstructed, paired_rate_differences=rate_tables)
    verdict = dict(
        verified=True, published_results_sha256=audit.sha(results_file), checkpoints=policies,
        disjoint_native_first_episode_seeds=native_seed_check(),
        bootstrap="10,000 paired whole-lobby draws with replacement, PCG64(179), percentile 95% interval",
        design="Five policies share 256 initial lobbies within each field, including both training seeds. Separate lobbies across fields.",
        action_checks="The runtime checked the native mask for each ready focal action and native rejections in all live controlled seats. Logs retain counts, not individual masks.",
        midgame="Reached means entered the recruitment turn. Median tier, board size and attack plus health condition on an observed End Recruit action; paired changes condition on both snapshots.",
        recorded_scope="11 original games, 116 visible boards. Seven seats receive turn-keyed board draws. Conditional lobby intervals exclude uncertainty from sampling a new source library.",
        fields=fields)
    target = REPORT / "independent-verdict.json"
    if target.exists():
        require(audit.read(target) == verdict, "Existing audit differs")
    else:
        temp = target.with_suffix(".partial")
        temp.write_text(json.dumps(verdict, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(target)
    print(f"Verified {len(FIELDS) * len(policies) * N} completed games against both published fields: {target}")


if __name__ == "__main__":
    main()
