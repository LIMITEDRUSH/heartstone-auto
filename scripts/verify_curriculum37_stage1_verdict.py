"""Independently recompute only the stage-1 exams enabled by the finished supervisor."""
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results/curriculum-37.2/stage1"
RUN = Path.home() / ".local/share/heartstone-37.2/runs/curriculum-stage1-2seed-v1"
SEEDS = (19001, 29003)
AMOUNTS = (0, 300_000, 1_000_000, 3_000_000)
REFERENCES = ("script", "uniform")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=2)
def bootstrap(n):
    return np.random.Generator(np.random.PCG64(179)).integers(0, n, (10_000, n))


def interval(values):
    return np.percentile(values[bootstrap(len(values))].mean(axis=1), (2.5, 97.5)).tolist()


def rows_summary(records):
    ranks = np.array([r["placement"] for r in records])
    assert np.logical_and(ranks >= 1, ranks <= 8).all()
    return ranks, dict(games=len(records), mean=float(np.mean(ranks)), mean_ci95=interval(ranks),
                       top4=int(sum(ranks <= 4)), eighth=int(sum(ranks == 8)),
                       rank_counts={str(i): int(sum(ranks == i)) for i in range(1, 9)},
                       **{k: sum(r[k] for r in records) for k in ("actions", "outside_mask", "rejected")})


def paired(policy, ref):
    d = policy - ref
    return dict(mean_placement_difference=float(d.mean()), ci95=interval(d),
                top4_rate_difference=float((policy <= 4).mean() - (ref <= 4).mean()),
                eighth_rate_difference=float((policy == 8).mean() - (ref == 8).mean()),
                better_equal_worse=[int(sum(d < 0)), int(sum(d == 0)), int(sum(d > 0))])


def measure(phase, seed, amount, pool_seed, games):
    folder = OUT / phase
    report_file = folder / f"seed-{seed}-budget-{amount}.json"
    folder = (folder / f"seed-{seed}" / str(amount) if phase == "confirmation"
              else folder / ("extension" if amount == 3_000_000 else "initial"))
    published = read(report_file)
    common = published["identity"]
    assert (published["phase"], published["train_seed"], published["budget"]) == (phase, seed, amount)
    assert (common["seed"], common["games"], common["seats"]) == (pool_seed, games, [0])
    assert (common["version"], common["native_sha"]) == ("37.2.0.258741", "6c2afe6701810e7c")
    for k, name in (("rules_file_sha256", "curriculum37_rules.py"),
                    ("model_code_sha256", "curriculum37_model.py"),
                    ("evaluator_sha256", "evaluate_curriculum37_stage1.py")):
        assert common[k] == sha(PROJECT / "scripts" / name)
    ck_sha = sha(RUN / f"seed-{seed}" / f"policy-{amount}.pt")
    milestone = read(OUT / "milestones" / f"seed-{seed}-budget-{amount}.json")
    assert (seed, amount, ck_sha) == (milestone["train_seed"], milestone["ppo_decisions"], milestone["policy_sha256"])
    assert ck_sha == published["policy_sha256"]
    ranks, summaries, hashes = {}, {}, {}
    for arm in (*REFERENCES, "policy"):
        name = f"policy-seed-{seed}-{amount}" if arm == "policy" else arm
        ledger = folder / f"{name}.games.jsonl.gz"
        meta = read(folder / f"{name}.json")
        ident = dict(common, kind=arm) if arm in REFERENCES else dict(
            common, kind="greedy-policy", policy_sha256=ck_sha, budget=amount, train_seed=seed)
        assert ident == meta["identity"]
        hashes[arm] = sha(ledger)
        assert hashes[arm] == meta["raw_sha256"] == published["raw_sha256"][arm]
        with gzip.open(ledger) as f:
            records = list(map(json.loads, f))
        assert [r["game"] for r in records] == list(range(games))
        ranks[arm], summaries[arm] = rows_summary(records)
        assert summaries[arm] == meta["summary"] == published["summary"][arm]
    diffs = {arm: paired(ranks["policy"], ranks[arm]) for arm in REFERENCES}
    okay = (all(v["ci95"][1] < 0 for v in diffs.values()) and
            all(s["rejected"] == s["outside_mask"] == 0 for s in summaries.values()))
    assert published["vs"] == diffs and published["qualifies"] == okay
    return dict(seed=seed, budget=amount, phase=phase, exam_seed=pool_seed, model_sha256=ck_sha,
                raw_sha256=hashes, report_sha256=sha(report_file), qualifies=okay, summary=summaries, vs=diffs)


def splitmix64(x):
    mask = (1 << 64) - 1
    z = (x + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def episode_seeds(root, games, batch):
    # batch.rs::game_seed(game, index=0), with the actual block base/lane.
    return {splitmix64(splitmix64((root + (i // batch) * batch) ^ splitmix64(i % batch)))
            for i in range(games)}


def seed_check(cohorts):
    groups = {}
    for seed in SEEDS:
        prior = set()
        protocol = read(OUT / f"seed-{seed}-protocol.json")
        count, total = 0, 0
        for i, path in enumerate(sorted((RUN / f"seed-{seed}" / "updates").glob("*.json"))):
            u = read(path)
            assert int(path.stem) == i + 1 and u["seed"] == protocol["seed_base"] + 10_000 * i
            assert u["games"] % protocol["config"]["n_games"] == 0
            new = episode_seeds(u["seed"], u["games"], protocol["config"]["n_games"])
            assert not prior.intersection(new)
            prior.update(new)
            count += u["games"]
            total += u["used"]
        assert total == 3_000_000 and count == len(prior)
        groups[f"training-{seed}"] = prior
    groups["independent-recruit-diagnostic"] = episode_seeds(944_371_000, 16, 16)
    for name, (root, games) in cohorts.items():
        groups[name] = episode_seeds(root, games, 32)
        assert len(groups[name]) == games
    assert sum(map(len, groups.values())) == len(set().union(*groups.values()))
    return {name: dict(episodes=len(values), sorted_uint64_le_sha256=hashlib.sha256(
        b"".join(i.to_bytes(8, "little") for i in sorted(values))).hexdigest()) for name, values in groups.items()}


def main():
    current = read(OUT / "supervision.json")
    terminal = current["state"]
    if terminal not in ("accepted", "confirmation_failed", "validation_stopped"):
        raise SystemExit("Final verdict is not available")
    protocol = read(OUT / "evaluation-protocol.json")
    ledger, cohorts = {}, {}
    for amount in AMOUNTS:
        cohort = "extension" if amount == 3_000_000 else "initial"
        exam = protocol["validation"][cohort]
        n = protocol["games"]["validation"]
        cohorts[f"validation-{cohort}"] = (exam, n)
        ledger[amount] = [measure("validation", seed, amount, exam, n) for seed in SEEDS]
    def nominate(amount):
        return all(row["qualifies"] for row in ledger[amount])
    def regular(amount):
        return all(arm["rejected"] == arm["outside_mask"] == 0
                   for row in ledger[amount] for arm in row["summary"].values())
    changes = [later["summary"]["policy"]["mean"] - early["summary"]["policy"]["mean"]
               for early, later in zip(ledger[300_000], ledger[1_000_000], strict=True)]
    assert not nominate(1_000_000) and max(changes) < 0 and regular(1_000_000)
    for amount in (1_000_000, 3_000_000):
        selected = read(OUT / f"selection-{amount}.json")
        expected = "extend_to_3m" if amount == 1_000_000 else ("nominate" if nominate(amount) else "stop")
        assert selected["outcome"] == expected
        for row in ledger[amount]:
            key = str(row["seed"])
            assert selected["validation_sha256"][key] == row["report_sha256"]
            assert selected["policy_sha256"][key] == row["model_sha256"]
    confirmation = []
    if nominate(3_000_000):
        assert terminal in ("accepted", "confirmation_failed")
        for seed in SEEDS:
            exam = protocol["confirmation"]["3000000"][str(seed)]
            n = protocol["games"]["confirmation"]
            cohorts[f"confirmation-{seed}"] = (exam, n)
            confirmation.append(measure("confirmation", seed, 3_000_000, exam, n))
        accepted = all(row["qualifies"] for row in confirmation)
        acceptance = read(OUT / "acceptance-3000000.json")
        assert accepted == acceptance["passed"]
        assert acceptance["selection_sha256"] == sha(OUT / "selection-3000000.json")
        for row in confirmation:
            assert acceptance["per_seed"][str(row["seed"])] == dict(
                passed=row["qualifies"], report_sha256=row["report_sha256"])
        computed = "accepted" if accepted else "confirmation_failed"
    else:
        computed = "validation_stopped"
    assert computed == terminal
    verdict = dict(state=computed, supervisor_sha256=sha(OUT / "supervision.json"), both_final_weights_verified=True,
                   independently_recomputed=True, bootstrap="10,000 whole-game draws, percentile 95%, PCG64(179)",
                   gate="Both seeds beat both references with upper 95% paired bound < 0 and zero illegal actions.",
                   policy_minus_reference=True, extension_change_from_300k=changes,
                   confirmation_results_opened=bool(confirmation), distinct_native_first_episode_seeds=seed_check(cohorts),
                   seed_scope="Within a cohort every arm intentionally shares lobbies. All listed cohorts are mutually disjoint.",
                   validation=ledger, confirmation=confirmation)
    target = OUT / "independent-verdict.json"
    payload = json.dumps(verdict, ensure_ascii=False, indent=2) + "\n"
    if target.exists() and target.read_text(encoding="utf8") != payload:
        raise ValueError("Existing independent verdict differs")
    if not target.exists():
        target.write_text(payload, encoding="utf8")
    print(computed, sha(target))


if __name__ == "__main__":
    main()
