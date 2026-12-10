"""Rebuild the original two-segment control ledger and verify initial tensors on CPU."""
import argparse
import json
import subprocess
from pathlib import Path

import torch

import train_curriculum37 as first


PROJECT = Path(__file__).resolve().parents[1]
PUBLIC = PROJECT / "results/curriculum-37.2"
RUNS = first.RUN.parent
STAGE2 = RUNS / "curriculum-stage2-cold-v1"
EXTENSION = RUNS / "stage2-cold-budget-3m-v1"
REPORT = PUBLIC / "direct-full-from-zero/control-audit.json"


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def same_model(actual, expected):
    assert actual.keys() == expected.keys()
    for name, tensor in actual.items():
        other = expected[name]
        assert tensor.dtype == other.dtype and torch.equal(tensor, other), name


def ledger(folders, base):
    amounts = {}
    partial = []
    effective = raw = games = steps = rounds = 0
    for folder in folders:
        for path in sorted((folder / "updates").glob("*.json")):
            row = read(path)
            assert int(path.stem) == rounds + 1
            assert row["seed"] == base + 10_000 * rounds
            assert row["ppo"]["skipped"] == row["rejected"] == row["forced"] == 0
            assert row["used"] == 2500 * row["ppo"]["updates"] <= 10_000
            assert row["collected"] >= row["used"]
            assert row["games"] == sum(row["rank_counts"]) and row["games"] % 64 == 0
            effective += row["used"]
            raw += row["collected"]
            games += row["games"]
            steps += row["ppo"]["updates"]
            rounds += 1
            if row["used"] != 10_000:
                partial.append(dict(round=rounds, rollout_seed=row["seed"], effective=row["used"],
                                    kl_early_stop=bool(row["ppo"]["early_stop"])))
            if effective in (300_000, 1_000_000, 3_000_000):
                amounts[effective] = dict(rounds=rounds, effective=effective, collected=raw,
                                          games=games, adamw_steps=steps,
                                          next_rollout_seed=base + 10_000 * rounds)
    assert set(amounts) == {300_000, 1_000_000, 3_000_000} and effective == 3_000_000
    return amounts, partial


def check_receipt(counters, receipt):
    for k, recorded in (("rounds", "iteration"), ("effective", "ppo_decisions"),
                        ("collected", "collected_decisions"), ("games", "games"),
                        ("adamw_steps", "optimizer_steps"), ("next_rollout_seed", "next_rollout_seed")):
        assert counters[k] == receipt[recorded], (k, counters[k], receipt[recorded])


def audit(seed):
    name = f"seed-{seed}"
    old, cold, extended = [run / name for run in (first.RUN, STAGE2, EXTENSION)]
    p1, p2 = [read(folder / "protocol.json") for folder in (old, cold)]
    assert (p1["build"], p1["engine"], p1["trainer"]) == (p2["build"], p2["engine"], p2["trainer"])
    assert p1["config"] | {"rules": "full"} == p2["config"] and p1["network"] == p2["network"]
    assert p1["config"]["seed"] == seed and p1["initial_weights"] == "random"
    assert p2["parent_budget"] == 3_000_000
    for p, stage in ((p1, "stage1"), (p2, "stage2")):
        assert p == read(PUBLIC / stage / f"{name}-protocol.json")
        for filename, digest in p["source"].items():
            assert digest == first.digest(PROJECT / "scripts" / filename)
    initial = old / "policy-0.pt"
    zero = read(PUBLIC / "stage1" / f"{name}-0.json")
    assert first.digest(initial) == zero["policy_sha256"]
    initial_state = load(initial)
    assert initial_state["ppo_decisions"] == 0
    first.set_seed(seed)
    same_model(first.new_policy().state_dict(), initial_state["model"])
    for folder, stage in ((old, "stage1"), (cold, "stage2")):
        state_path = folder / "state-0.pt"
        zerostate = read(PUBLIC / stage / f"{name}-0.json")
        assert first.digest(state_path) == zerostate["state_sha256"]
        state = load(state_path)
        assert not state["optimizer"]["state"] and state["status"]["optimizer_steps"] == 0
        assert state["status"]["ppo_decisions"] == state["status"]["iteration"] == 0
        if stage == "stage1":
            same_model(state["model"], initial_state["model"])
        else:
            assert p2["parent_policy_sha256"] == first.digest(old / "policy-3000000.pt")
            same_model(state["model"], load(old / "policy-3000000.pt")["model"])
    amounts1, partial1 = ledger([old], p1["seed_base"])
    amounts2, partial2 = ledger([cold, extended], p2["seed_base"])
    policies = {"0": dict(path=initial.relative_to(RUNS).as_posix(), sha256=zero["policy_sha256"])}
    previous = read(PUBLIC / "scale-3m/lineage-audit.json")["seeds"][str(seed)]
    for amount in amounts1:
        r1 = read(PUBLIC / "stage1" / f"{name}-{amount}.json")
        check_receipt(amounts1[amount], r1)
        path = old / f"policy-{amount}.pt"
        assert first.digest(path) == r1["policy_sha256"]
        policies[str(amount)] = dict(path=path.relative_to(RUNS).as_posix(), sha256=r1["policy_sha256"])
        if amount < 3_000_000:
            check_receipt(amounts2[amount], read(PUBLIC / "stage2" / f"{name}-{amount}.json"))
    check_receipt(amounts2[3_000_000], read(extended / "progress.json"))
    final = extended / "policy-3000000.pt"
    assert first.digest(final) == previous["final"]["policy_sha256"] == read(extended / "final.json")["policy_sha256"]
    policies["6000000"] = dict(path=final.relative_to(RUNS).as_posix(), sha256=previous["final"]["policy_sha256"])
    return dict(random_initial_tensors_reproduced_on_cpu=True, checked_policy_files=policies,
                original_stage1=dict(training_seed_base=p1["seed_base"], milestones=amounts1, partial_rounds=partial1),
                original_stage2=dict(training_seed_base=p2["seed_base"], milestones=amounts2, partial_rounds=partial2,
                                     inherited_exact_stage1_3m_weights=True, initial_adamw_states=0))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(first.DEFAULT_TRAINER), "rev-parse", "HEAD"], text=True).strip()
    assert revision == first.UPSTREAM
    subprocess.run(["git", "-C", str(first.DEFAULT_TRAINER), "diff", "--quiet", "HEAD", "--", "bgagent"], check=True)
    torch.set_num_threads(3)
    seeds = {str(seed): audit(seed) for seed in first.TRAIN_BASE}
    report = dict(build=first.taverngym.game_version(), engine=first.taverngym.build_info()["source_hash"],
                  upstream=revision, policy_paths_relative_to="~/.local/share/heartstone-37.2/runs",
                  comparison="match cumulative effective PPO decisions within each initialization",
                  ledger="1,201 original committed updates checked against published milestones",
                  reward="one terminal 1 - 2 * (place - 1) / 7; no intermediate reward",
                  sampling="seat 0 samples categorically from filtered legal actions; seven native bots; 64 fresh lanes; "
                           "completed trajectories for GAE, independent uniform subsample without replacement",
                  random_schedule="base + 10000 * zero-based update ordinal; Python, NumPy and Torch reseeded each update",
                  optimizer="fresh AdamW for each 3M block, constant lr 0.00015, eps 1e-5, no weight decay; "
                            "four 2500-decision minibatches per full 10000-decision update; target KL 0.05",
                  inference_limits=["Rules affect card pool, tribes, heroes and Timewarp together.",
                                    "Identical seed schedules and effective budgets do not fix the realized trajectory count.",
                                    "KL early stopping can change how many seed windows precede a milestone.",
                                    "Only cold first lobbies with eight empty previous warbands enter training."],
                  seeds=seeds)
    if args.write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        assert read(REPORT) == json.loads(json.dumps(report))
    print(f"Verified {len(seeds)} initializations and 1,201 source rounds against cumulative checkpoints.")


if __name__ == "__main__":
    main()
