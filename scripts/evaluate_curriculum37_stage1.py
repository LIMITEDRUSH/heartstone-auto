"""Evaluate the first simplified 37.2 curriculum checkpoint on whole games."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from train_stage_a import run_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
S15 = Path.home() / ".local/share/heartstone-37.2"
RUN = S15 / "runs/curriculum-stage1-2seed-v1"
OUTPUT = ROOT / "results/curriculum-37.2/stage1"
TRAIN_SEEDS = (19001, 29003)
BUDGETS = (0, 300_000, 1_000_000, 3_000_000)
REFERENCES = ("script", "uniform")
VALIDATION_SEEDS = {"initial": 872_000_000, "extension": 873_000_000}
CONFIRMATION_SEEDS = {
    1_000_000: {19001: 874_000_000, 29003: 875_000_000},
    3_000_000: {19001: 876_000_000, 29003: 877_000_000},
}
GAMES = {"validation": 128, "confirmation": 256}
BATCH = 32


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked(path, value):
    if path.exists():
        if read(path) != json.loads(json.dumps(value)):
            raise ValueError(f"Locked input or output changed: {path}")
    else:
        write_json(path, value)


def environment():
    sys.path.insert(0, str(S15 / ".venv/Lib/site-packages"))
    import taverngym
    import curriculum37_rules

    if taverngym.game_version() != "37.2.0.258741" or not taverngym.build_is_current(S15 / "alternative"):
        raise ValueError("Expected the verified 37.2.0.258741 native build")
    return taverngym, curriculum37_rules.simple_rules(), digest(Path(curriculum37_rules.__file__))


def trial_environment(engine, games, seed, rules):
    env = engine.BatchEnv(games, seed=seed, controlled=(0,), config=rules, threads=6)
    state = json.loads(env.save(0))
    actual = state["game"]["cfg"]
    # The native serializer elides this field at its false default.
    actual.setdefault("experimental_mode", False)
    if any(actual.get(k) != v for k, v in rules.items()) or len(state["game"]["players"]) != 8:
        raise ValueError("Effective lobby rules disagree with the simplified curriculum")
    if tuple(env.controlled) != (0,) or state["index"] != 0:
        raise ValueError("Unexpected seat assignment or starting episode")
    return env, actual


@torch.inference_mode()
def simulate(engine, rules, kind, seed, games, model=None):
    from bgagent.evaluation import _choose

    if model is not None:
        from curriculum37_model import action_filter
        device = next(model.parameters()).device

    records = []
    for first in range(0, games, BATCH):
        count = min(BATCH, games - first)
        block_seed = seed + first
        env, _ = trial_environment(engine, count, block_seed, rules)
        filters = action_filter(model, count) if model is not None else None
        rng = [np.random.default_rng(block_seed + lane) for lane in range(count)] if kind == "uniform" else None
        placement = np.zeros(count, dtype=np.int64)
        rejected = np.zeros(count, dtype=np.int64)
        outside_mask = np.zeros(count, dtype=np.int64)
        attempted = np.zeros(count, dtype=np.int64)
        for _ in range(4000):
            active = placement == 0
            obs = env.observe()
            slots = np.flatnonzero(active & obs["ready"])
            actions = np.zeros(count, dtype=np.int64)
            if len(slots):
                legal = obs["action_mask"][slots]
                if kind == "script":
                    chosen = [env.game(int(slot)).bot_action(0) for slot in slots]
                elif kind == "uniform":
                    chosen = [rng[slot].choice(np.flatnonzero(row)) for slot, row in zip(slots, legal, strict=True)]
                else:
                    features, cards = obs["features"][slots], obs["cards"][slots]
                    mask = filters.apply(features, legal, slots)
                    chosen = _choose(model, features, cards, mask, False, device, device.type == "cuda", None)
                    filters.record(slots, chosen)
                actions[slots] = chosen
                outside_mask[slots] += ~legal[np.arange(len(slots)), actions[slots]]
                attempted[slots] += 1
            _, done, info = env.step(actions)
            rejected[slots] += info["rejected"][slots]
            ended = active & done
            placement[ended] = info["placement"][ended]
            if np.any(ended & ((placement < 1) | (placement > 8))):
                raise RuntimeError("Invalid terminal placement")
            if placement.all():
                break
        if not placement.all():
            raise RuntimeError("Evaluation driver exhausted before all first games finished")
        records.extend(dict(game=first + lane, placement=int(placement[lane]), actions=int(attempted[lane]),
                            rejected=int(rejected[lane]), outside_mask=int(outside_mask[lane]))
                       for lane in range(count))
    return records


def interval(values):
    rng = np.random.default_rng(179)
    indices = rng.integers(len(values), size=(10_000, len(values)))
    return np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()


def placements(records):
    return np.array([row["placement"] for row in records])


def summary(records):
    values = placements(records)
    return dict(games=len(values), mean=float(values.mean()), mean_ci95=interval(values),
                top4=int((values <= 4).sum()), eighth=int((values == 8).sum()),
                rank_counts={str(n): int((values == n).sum()) for n in range(1, 9)},
                actions=sum(r["actions"] for r in records), rejected=sum(r["rejected"] for r in records),
                outside_mask=sum(r["outside_mask"] for r in records))


def paired(candidate, reference):
    x, y = placements(candidate), placements(reference)
    delta = x - y
    return dict(mean_placement_difference=float(delta.mean()), ci95=interval(delta),
                top4_rate_difference=float((x <= 4).mean() - (y <= 4).mean()),
                eighth_rate_difference=float((x == 8).mean() - (y == 8).mean()),
                better_equal_worse=[int((delta < 0).sum()), int((delta == 0).sum()), int((delta > 0).sum())])


def evaluate_cached(folder, label, identity, engine, rules, checkpoint=None):
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / f"{label}.json"
    raw = folder / f"{label}.games.jsonl.gz"
    if target.exists():
        previous = read(target)
        if previous["identity"] != identity or previous["raw_sha256"] != digest(raw):
            raise ValueError(f"Cached evaluation input or raw record changed: {target}")
        records = list(map(json.loads, gzip.decompress(raw.read_bytes()).splitlines()))
    else:
        kind = "policy" if checkpoint else label
        model = None
        if checkpoint:
            from curriculum37_model import load_policy
            metadata = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
            if metadata.get("ppo_decisions") != identity["budget"]:
                raise ValueError("Checkpoint payload declares a different decision budget")
            del metadata
            model = load_policy(checkpoint, "cuda").eval()
        records = simulate(engine, rules, kind, identity["seed"], identity["games"], model)
        if checkpoint and digest(checkpoint) != identity["policy_sha256"]:
            raise ValueError("Candidate weights changed during evaluation")
        temp = raw.with_suffix(".tmp")
        payload = "".join(json.dumps(r) + "\n" for r in records).encode()
        temp.write_bytes(gzip.compress(payload, mtime=0))
        temp.replace(raw)
        write_json(target, dict(identity=identity, raw_sha256=digest(raw), summary=summary(records)))
    if [r["game"] for r in records] != list(range(identity["games"])):
        raise ValueError("Missing, duplicated, or reordered paired game index")
    return records, digest(raw)


def validation_report(seed, budget):
    return OUTPUT / "validation" / f"seed-{seed}-budget-{budget}.json"


def selection(budget):
    return OUTPUT / f"selection-{budget}.json"


def confirmation_report(seed, budget):
    return OUTPUT / "confirmation" / f"seed-{seed}-budget-{budget}.json"


def evaluation_folder(phase, budget, seed):
    if phase == "confirmation":
        return OUTPUT / phase / f"seed-{seed}" / str(budget)
    return OUTPUT / phase / ("extension" if budget == 3_000_000 else "initial")


def freeze_protocol():
    locked(OUTPUT / "evaluation-protocol.json", dict(
        training_seeds=TRAIN_SEEDS, budgets=BUDGETS, games=GAMES, validation=VALIDATION_SEEDS,
        confirmation=CONFIRMATION_SEEDS, references=REFERENCES,
        opponent_assignment="native scripts on seats 1–7 for every evaluated policy",
        primary="paired mean placement, candidate minus reference, percentile bootstrap of whole games",
        selection="1M is nominated if both training seeds beat both references in validation; "
                  "otherwise 3M allowed only if both means improve from 300k; no re-selection after confirmation",
        pass_rule="each seed's 95% interval upper bound for candidate minus each reference must be below zero",
        action_gate="zero rejected or outside-mask actions, including both references",
    ))


def read_validation(budget):
    results, hashes = {}, {}
    for seed in TRAIN_SEEDS:
        path = validation_report(seed, budget)
        report = read(path)
        if (report["phase"], report["train_seed"], report["budget"]) != ("validation", seed, budget):
            raise ValueError("Unexpected staged validation identity")
        results[seed] = report
        hashes[str(seed)] = digest(path)
    return results, hashes


def select(budget):
    if budget not in CONFIRMATION_SEEDS:
        raise ValueError("Only 1M and the prespecified 3M extension can be nominated")
    if budget == 3_000_000 and read(selection(1_000_000))["outcome"] != "extend_to_3m":
        raise ValueError("The 1M validation-only extension gate was not met")
    results, validation_hashes = read_validation(budget)
    outcome = "nominate" if all(r["qualifies"] for r in results.values()) else "stop"
    extension = {}
    if budget == 1_000_000 and outcome == "stop":
        early, early_hashes = read_validation(300_000)
        for seed in TRAIN_SEEDS:
            old = early[seed]
            new = results[seed]
            if old["identity"] != new["identity"]:
                raise ValueError("300k and 1M validation used different rules or simulation seeds")
            extension[seed] = new["summary"]["policy"]["mean"] - old["summary"]["policy"]["mean"]
        if (all(delta < 0 for delta in extension.values())
                and not any(r["rejected"] or r["outside_mask"]
                            for report in results.values() for r in report["summary"].values())):
            outcome = "extend_to_3m"
        extension = dict(rank_change=extension, earlier_validation_sha256=early_hashes)
    record = dict(budget=budget, outcome=outcome, validation_sha256=validation_hashes,
                  policy_sha256={seed: r["policy_sha256"] for seed, r in results.items()}, extension=extension)
    locked(selection(budget), record)
    return record


def evaluate(phase, budget, seed, engine, rules, rules_hash):
    if phase == "confirmation":
        record = read(selection(budget))
        if record["outcome"] != "nominate":
            raise ValueError("No policy nominated from discovery for this budget")
        val = validation_report(seed, budget)
        if digest(val) != record["validation_sha256"][str(seed)]:
            raise ValueError("Locked validation result changed")
        sim_seed = CONFIRMATION_SEEDS[budget][seed]
        target = confirmation_report(seed, budget)
    else:
        if budget == 3_000_000 and read(selection(1_000_000))["outcome"] != "extend_to_3m":
            raise ValueError("The 1M validation-only extension gate was not met")
        cohort = "extension" if budget == 3_000_000 else "initial"
        sim_seed = VALIDATION_SEEDS[cohort]
        target = validation_report(seed, budget)
    folder = evaluation_folder(phase, budget, seed)
    checkpoint = RUN / f"seed-{seed}" / f"policy-{budget}.pt"
    policy_hash = digest(checkpoint)
    if phase == "confirmation" and policy_hash != record["policy_sha256"][str(seed)]:
        raise ValueError("Checkpoint weights differ from validation selection")
    _, effective_rules = trial_environment(engine, 1, sim_seed, rules)
    identity = dict(seed=sim_seed, games=GAMES[phase], version=engine.game_version(),
                    native_sha=engine.build_info()["source_hash"], rules_file_sha256=rules_hash,
                    effective_rules=effective_rules, evaluator_sha256=digest(Path(__file__)),
                    model_code_sha256=digest(ROOT / "scripts/curriculum37_model.py"), seats=[0])
    rows, hashes = {}, {}
    for label in REFERENCES:
        rows[label], hashes[label] = evaluate_cached(folder, label, dict(identity, kind=label), engine, rules)
    rows["policy"], hashes["policy"] = evaluate_cached(
        folder, f"policy-seed-{seed}-{budget}",
        dict(identity, kind="greedy-policy", policy_sha256=policy_hash, budget=budget, train_seed=seed),
        engine, rules, checkpoint,
    )
    summaries = {label: summary(games) for label, games in rows.items()}
    paired_stats = {label: paired(rows["policy"], rows[label]) for label in REFERENCES}
    passes = (all(r["ci95"][1] < 0 for r in paired_stats.values())
              and not any(r["rejected"] or r["outside_mask"] for r in summaries.values()))
    result = dict(phase=phase, train_seed=seed, budget=budget, policy_sha256=policy_hash, identity=identity,
                  summary=summaries, vs=paired_stats, qualifies=passes, raw_sha256=hashes)
    locked(target, result)
    if phase == "confirmation" and all(confirmation_report(k, budget).exists() for k in TRAIN_SEEDS):
        results = {k: read(confirmation_report(k, budget)) for k in TRAIN_SEEDS}
        if any(r["policy_sha256"] != record["policy_sha256"][str(k)] for k, r in results.items()):
            raise ValueError("Confirmation no longer agrees with locked discovery checkpoints")
        locked(OUTPUT / f"acceptance-{budget}.json", dict(
            budget=budget, passed=all(r["qualifies"] for r in results.values()),
            per_seed={k: dict(report_sha256=digest(confirmation_report(k, budget)), passed=r["qualifies"])
                      for k, r in results.items()},
            selection_sha256=digest(selection(budget)),
        ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, required=True, choices=BUDGETS)
    parser.add_argument("--phase", choices=("validation", "select", "confirmation"), required=True)
    parser.add_argument("--seed", type=int, choices=TRAIN_SEEDS, help="Training seed, not evaluation seed")
    args = parser.parse_args()
    if args.phase == "select" and (args.seed is not None or args.budget not in CONFIRMATION_SEEDS):
        parser.error("Selection takes an eligible budget and uses both saved validation results")
    if args.phase == "confirmation" and args.budget not in CONFIRMATION_SEEDS:
        parser.error("Confirmation requires a nominated 1M or 3M budget")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = RUN / "evaluation"
    lock.mkdir(parents=True, exist_ok=True)
    with run_lock(lock):
        freeze_protocol()
        if args.phase == "select":
            print(json.dumps(select(args.budget)), flush=True)
        else:
            engine, rules, rules_hash = environment()
            torch.set_num_threads(2)
            seeds = (args.seed,) if args.seed is not None else TRAIN_SEEDS
            for seed in seeds:
                result = evaluate(args.phase, args.budget, seed, engine, rules, rules_hash)
                print(json.dumps({k: result[k] for k in ("phase", "train_seed", "budget", "qualifies", "vs")}), flush=True)


if __name__ == "__main__":
    main()
