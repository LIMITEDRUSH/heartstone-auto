"""Run the frozen 16-lobby recruitment and sampling diagnostics for both 3M policies."""
import gzip
import json

import compare_curriculum37_policy_sampling as sampling
import diagnose_curriculum37_recruit as recruit


def rows(path):
    with gzip.open(path) as stream:
        return list(map(json.loads, stream))


def main():
    amount = 3_000_000
    original = recruit.OUT
    if not all((recruit.RUN / f"seed-{seed}/policy-{amount}.pt").exists() for seed in recruit.SEEDS):
        raise SystemExit("Both 3M checkpoints must be ready")
    # The frozen driver's fingerprint is part of every prior record. Reuse it unchanged.
    recruit.OUT = original / "final-3000000"
    recruit.BUDGETS = (amount,)
    recruit.main()
    for arm in ("script", "uniform"):
        filename = arm + ".games.jsonl.gz"
        assert rows(original / filename) == rows(recruit.OUT / filename)
    sampling.main(amount)
    paired_dir = original / "policy-sampling" / str(amount)
    for seed in recruit.SEEDS:
        early = rows(recruit.OUT / f"seed-{seed}-{amount}.games.jsonl.gz")
        full = rows(paired_dir / f"seed-{seed}-greedy.games.jsonl.gz")
        for rec, completed in zip(early, full, strict=True):
            assert rec["game"] == completed["game"]
            assert rec["initial_state_sha256"] == completed["initial_state_sha256"]
            turns = [v for t, v in rec["turns"].items() if int(t) <= 4]
            for key, names in (("buy_minion", ("buy_minion",)),
                               ("play_or_magnetize_minion", ("play_minion", "magnetize"))):
                assert sum(v["actions"].get(k, 0) for v in turns for k in names) == completed[key]["actions_taken"]
            assert {k: v["end"]["board_size"] for k, v in rec["turns"].items() if int(k) <= 4} == completed["end_board_by_early_turn"]


if __name__ == "__main__":
    main()
