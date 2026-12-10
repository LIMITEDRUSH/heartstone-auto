"""Run the approved 37.2 development checkpoints with one CUDA process at a time."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


SCRIPTS = Path(__file__).resolve().parent
RUN = Path.home() / ".local/share/heartstone-37.2/runs/focused-operations-ab-v1"
RESULTS = SCRIPTS.parent / "results/curriculum-37.2/focused-operations-ab-v1"
MILESTONES = (500_000, 1_000_000, 2_000_000)
PARENT_BUDGET = 6_000_000
SEEDS = (19001, 29003)
ARMS = ("A", "B")


def checked_run(script, *args):
    command = [sys.executable, "-u", str(SCRIPTS / script), *map(str, args)]
    print("Running", script, *args, flush=True)
    subprocess.run(command, cwd=SCRIPTS.parent, check=True)


def milestone_files(added):
    cumulative = PARENT_BUDGET + added
    folders = (RUN / arm / f"seed-{seed}" for arm in ARMS for seed in SEEDS)
    return [(folder / f"milestone-{cumulative}.json", folder / f"policy-{cumulative}.pt") for folder in folders]


def verify_milestone(files):
    for receipt_path, weight in files:
        receipt = json.loads(receipt_path.read_bytes())
        with weight.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if receipt["policy_sha256"] != digest:
            raise ValueError(f"Milestone check failed for {weight.parent.name}/{weight.name}")


def main():
    train = "train_focused_operations37.py"
    evaluate = "evaluate_focused_operations37.py"
    checked_run(evaluate, "prepare", "--device", "cuda")
    if not (RESULTS / "resume-check.json").exists():
        checked_run(train, "train", "--through", MILESTONES[0], "--max-updates", len(ARMS) * len(SEEDS))
        checked_run(train, "resume-check")
    checked_run(evaluate, "parent", "--device", "cuda")
    for added in MILESTONES:
        files = milestone_files(added)
        if not all(receipt.is_file() and weight.is_file() for receipt, weight in files):
            checked_run(train, "train", "--through", added)
        verify_milestone(files)
        checked_run(evaluate, "checkpoint", "--added", added, "--device", "cuda")
        receipt = json.loads((RESULTS / "development" / f"checkpoint-{added}.json").read_bytes())
        if receipt["added_ppo"] != added:
            raise ValueError(f"Evaluation receipt mislabeled at {added}")
    print("Completed all approved training and development checkpoints.", flush=True)


if __name__ == "__main__":
    main()
