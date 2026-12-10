"""Score fixed-budget Stage 1 checkpoints under three frozen 37.2 conditions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

import evaluate_mixed_opponents as evaluator
from train_mixed_opponents import FROZEN, S15, digest, read
from train_stage_a import run_lock, write_json


ROOT = evaluator.ROOT
RUN = S15 / "runs/script-scale-310m"
OUTPUT = ROOT / "results/stage1-scale-37.2/evaluation"
PROMOTED = ROOT / "results/diagnosis-37.2/promoted"
LOCAL_PROVENANCE = ROOT / "results/diagnosis-37.2/opponents/provenance.json"
FIRESTONE = S15 / "firestone-258741/holdout.json"
FIRESTONE_OVERLAP = ROOT / "results/diagnosis-37.2/opponents/firestone-258741/source-overlap.json"
FIRESTONE_GROUPS_SHA256 = "41d9d0c23af2dc10e0cc4f47230246f10f853565d3aa752f0f49a5005bfcd933"
BASELINE = 3_000_000
MILESTONES = (BASELINE, 10_000_000, 30_000_000, 100_000_000, 310_000_000)
NATIVE_HASH = "6c2afe6701810e7c"
GAMES = 128
SEEDS = {"native": 810_000_000, "local": 820_000_000, "firestone": 830_000_000}


def lock_json(path, value):
    if path.exists():
        if read(path) != json.loads(json.dumps(value)):
            raise ValueError(f"Locked Stage 1 evaluation record differs: {path.name}")
    else:
        write_json(path, value)


def policy_files(decisions):
    promoted = read(PROMOTED / "model.json")
    if promoted["native_hash"] != NATIVE_HASH or promoted["source_checkpoint"]["decisions"] != BASELINE:
        raise ValueError("Unexpected promoted policy provenance")
    baseline = PROMOTED / "policy.pt"
    baseline_hash = digest(baseline)
    if baseline_hash != promoted["source_checkpoint"]["sha256"]:
        raise ValueError("Promoted 3M policy fingerprint changed")
    paths = {"script": None, "baseline-3m": baseline}
    hashes = {"script": "native-bot_action", "baseline-3m": baseline_hash}
    if decisions != BASELINE:
        label = f"policy-{decisions}"
        paths[label] = RUN / f"{label}.pt"
        hashes[label] = digest(paths[label])
    return paths, hashes


def holdout(condition, catalog):
    if condition == "native":
        return None, dict(bank_sha256=None, groups_sha256=None, source_games=0, boards=0)
    if condition == "local":
        path = FROZEN
        proof = read(LOCAL_PROVENANCE)
        if proof["complete_frozen_sources"] is not True or proof["build"] != 258741:
            raise ValueError("Existing recorded evaluator lacks whole-source provenance")
        groups = set(proof["frozen_game_ids"])
        evidence = digest(LOCAL_PROVENANCE)
        expected = proof["frozen_sha256"]
        if len(groups) != 11:
            raise ValueError("Expected all eleven original held-out lobbies")
    else:
        path = FIRESTONE
        raw = read(path)
        if (raw.get("build"), raw.get("role")) != (258741, "holdout"):
            raise ValueError("Expected a declared 258741 Firestone holdout")
        declared = raw["source_games"]
        groups = {row["source_game"] for row in raw["rows"]}
        if (not isinstance(declared, list) or len(declared) != 10 or set(declared) != groups
                or len(groups) != 10 or not all(isinstance(group, str) for group in groups)):
            raise ValueError("Firestone holdout lacks consistent whole-lobby grouping")
        allowed = {row["source_game"] for row in read(FIRESTONE_OVERLAP)["groups"]
                   if row["game_type"] == 23 and row["cross_source_native"] is None}
        if not groups <= allowed:
            raise ValueError("Firestone holdout includes a foreign, friendly, or overlapping group")
        evidence = digest(FIRESTONE_OVERLAP)
        expected = digest(path)
    signature = hashlib.sha256("".join(f"{group}\n" for group in sorted(groups)).encode()).hexdigest()
    if condition == "firestone" and signature != FIRESTONE_GROUPS_SHA256:
        raise ValueError("Firestone source games differ from the prespecified holdout partition")
    if digest(path) != expected:
        raise ValueError("Locked held-out board data changed")
    # Convert only simulator inputs; never carry source hero or source IDs into
    # per-game Firestone records. The released group fingerprint is one-way.
    bank, info = evaluator.tr.recorded_exam(path, catalog)
    if info["rejected"] or digest(path) != expected:
        raise ValueError("Unsupported boards or changed held-out data")
    return bank, dict(bank_sha256=expected, groups_sha256=signature, source_proof_sha256=evidence,
                      source_games=len(groups), boards=info["unique_boards"])


def read_pairs(directory, name, label, score):
    raw = directory / f"{name}-{label}.games.jsonl.gz"
    if digest(raw) != score["raw_sha256"]:
        raise ValueError("Evaluation payload fingerprint changed")
    with gzip.open(raw, "rt", encoding="utf8") as handle:
        records = [json.loads(line) for line in handle]
    if [row["game"] for row in records] != list(range(GAMES)):
        raise ValueError("Paired evaluation has missing, duplicate or reordered game indices")
    if [row["placement"] for row in records] != score["placements"]:
        raise ValueError("Published placements differ from the paired payload")
    return records


def contrast(candidate, reference):
    result = {}
    a = np.asarray([r["placement"] for r in candidate])
    b = np.asarray([r["placement"] for r in reference])

    def delta(x, y):
        diff = x.astype(float) - y.astype(float)
        return dict(difference=float(diff.mean()), ci95=evaluator.interval(diff))

    def reached(records, turn):
        return np.asarray([turn in row["recruits_reached"] for row in records])

    result["mean_placement"] = delta(a, b)
    result["top4_rate"] = delta(a <= 4, b <= 4)
    result["seventh_rate"] = delta(a == 7, b == 7)
    result["eighth_rate"] = delta(a == 8, b == 8)
    result["better_equal_worse"] = [int(np.sum(a < b)), int(np.sum(a == b)), int(np.sum(a > b))]
    result["turns"] = {}
    for turn in (7, 8, 9):
        shots = [(new["end_recruit"][str(turn)], old["end_recruit"][str(turn)])
                 for new, old in zip(candidate, reference, strict=True)
                 if str(turn) in new["end_recruit"] and str(turn) in old["end_recruit"]]
        result["turns"][turn] = {
            "reached_recruit_rate": delta(reached(candidate, turn), reached(reference, turn)),
            "reached_next_recruit_rate": delta(reached(candidate, turn + 1), reached(reference, turn + 1)),
            "paired_end_recruit_n": len(shots),
            "paired_end_recruit_median_differences": {
                k: median(new[k] - old[k] for new, old in shots) for k in ("tier", "total_atk_hp")
            } if shots else {},
        }
    return result


def evaluate_condition(condition, decisions, paths, hashes, catalog, mapping, native):
    bank, evidence = holdout(condition, catalog)
    folder = OUTPUT / condition
    folder.mkdir(exist_ok=True, parents=True)
    condition_protocol = dict(condition=condition, seed=SEEDS[condition], games=GAMES, native=native,
                              rules=evaluator.tr.season15_rules(), recorded_seats=[] if bank is None else list(range(1, 8)),
                              evaluator_sha256=evaluator.DIAGNOSTIC_SHA, score_sha256=evaluator.PROTOCOL_SHA,
                              milestone_evaluator_sha256=digest(Path(__file__)),
                              **evidence)
    lock_json(folder / "protocol.json", condition_protocol)
    milestone = dict(decisions=decisions, protocol_sha256=digest(folder / "protocol.json"), policies=hashes)
    lock_json(folder / f"milestone-{decisions}-lock.json", milestone)

    name = "native" if bank is None else "recorded"
    scores, records = {}, {}
    for label, path in paths.items():
        score = evaluator.score(label, path, name, bank, evidence["bank_sha256"], SEEDS[condition], GAMES,
                                folder, mapping, native, None)
        if score["identity"]["source"] != hashes[label] or (path and digest(path) != hashes[label]):
            raise ValueError("Scored policy differs from the locked checkpoint")
        scores[label] = score
        records[label] = read_pairs(folder, name, label, score)
    label = "baseline-3m" if decisions == BASELINE else f"policy-{decisions}"
    contrasts = {ref: contrast(records[label], records[ref])
                 for ref in ("script", "baseline-3m") if ref != label}
    lock_json(folder / f"milestone-{decisions}.json", dict(
        **milestone, raw_sha256={k: score["raw_sha256"] for k, score in scores.items()},
        placement={k: score["placement_summary"] for k, score in scores.items()},
        place_counts={k: score["place_counts"] for k, score in scores.items()},
        turns={k: {str(t): score["turns"].get(str(t), score["turns"].get(t, {})) for t in (7, 8, 9)}
               for k, score in scores.items()},
        contrast_candidate_minus_reference=contrasts,
        interval_scope="paired simulation game indices conditional on fixed checkpoints and source bank",
    ))
    return {k: evaluator.mean(v) for k, v in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, required=True, choices=MILESTONES)
    parser.add_argument("--condition", choices=(*SEEDS, "all"), default="all")
    args = parser.parse_args()
    conditions = tuple(SEEDS) if args.condition == "all" else (args.condition,)
    ready = [c for c in conditions if c != "firestone" or (FIRESTONE.is_file() and FIRESTONE_OVERLAP.is_file())]
    results = {c: {"status": "pending_holdout"} for c in conditions if c not in ready}
    if ready:
        paths, hashes = policy_files(args.decisions)
        _, catalog, mapping, native = evaluator.environment()
        if native != NATIVE_HASH:
            raise ValueError("Stage 1 evaluation requires the verified 37.2 extension")
        evaluator.torch.set_num_threads(2)
        lock = RUN / "evaluation"
        lock.mkdir(exist_ok=True, parents=True)
        with run_lock(lock):
            for condition in ready:
                results[condition] = {"status": "complete", "mean_placement": evaluate_condition(
                    condition, args.decisions, paths, hashes, catalog, mapping, native)}
    print(json.dumps(dict(decisions=args.decisions, conditions=results)), flush=True)


if __name__ == "__main__":
    main()
