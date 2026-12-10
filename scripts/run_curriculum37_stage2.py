"""Run the two full-rule, first-episode Stage 2 seeds and their fixed exams serially."""

import argparse
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

import evaluate_curriculum37_stage2 as exam
import run_curriculum37_stage1 as previous
import train_curriculum37_stage2 as trainer
from train_stage_a import run_lock, write_json


RUN, OUTPUT = trainer.RUN, trainer.PUBLIC
TRAIN = "train_curriculum37_stage2.py"
EVALUATE = "evaluate_curriculum37_stage2.py"
LOG = "supervisor-worker.log"
PAUSE = "pause-after-update"
HOURS = previous.TOTAL_HOURS


def carry_in():
    """Read the settled Stage 1 ledger, without charging any interval between runs."""
    path = previous.RUN / "supervisor/occupancy.json"
    row = previous.read(path)
    if row["budget_hours"] != HOURS:
        raise ValueError("Stage 1 and Stage 2 occupancy ceilings disagree")
    charges = (row["preexisting_training_seconds"], row["worker_seconds"])
    if not all(math.isfinite(value) and value >= 0 for value in charges):
        raise ValueError("Invalid Stage 1 occupancy ledger")
    settled = math.fsum(charges)
    active = row["active"]
    unfinished = 0.0
    if active:
        started = datetime.fromisoformat(active["started"]).timestamp()
        if active["pid"] and previous.process_running(active["pid"], started):
            raise ValueError("A Stage 1 worker is still running")
        unfinished = measured_until_exit(previous.RUN, active, previous.training_counts)
    if not math.isfinite(settled + unfinished):
        raise ValueError("Invalid Stage 1 occupancy ledger")
    return dict(seconds=settled + unfinished, settled_seconds=settled,
                recovered_worker_seconds=unfinished, ledger_sha256=previous.digest(path))


def measured_until_exit(run, active, counts):
    if not math.isfinite(active["elapsed"]) or active["elapsed"] < 0:
        raise ValueError("Invalid active worker charge")
    started = datetime.fromisoformat(active["started"]).timestamp()
    log = run / LOG
    logged = log.stat().st_mtime - started if log.is_file() else 0
    seed = active["seed"]
    committed = counts(seed)["active_seconds"] - active["training_seconds_at_start"] if seed is not None else 0
    return max(0, active["elapsed"], logged, committed)


def training_counts(seed):
    path = RUN / f"seed-{seed}" / "progress.json"
    return previous.read(path) if path.is_file() else dict(ppo_decisions=0, active_seconds=0.0)


class Occupancy(previous.Occupancy):
    """Use the Stage 1 ledger arithmetic with a new worker scope and carried balance."""

    def __init__(self, stage1_usage):
        self.path = RUN / "supervisor/occupancy.json"
        self.record = (previous.read(self.path) if self.path.is_file() else
                       dict(budget_hours=HOURS, preexisting_training_seconds=0.,
                            worker_seconds=0., active=None, reconciled=[]))
        if (self.record["budget_hours"] != HOURS or not math.isfinite(self.record["worker_seconds"])
                or self.record["worker_seconds"] < 0
                or stage1_usage["seconds"] < self.record["preexisting_training_seconds"]):
            raise ValueError("Stage 2 occupancy cannot reset an existing charge")
        self.record["preexisting_training_seconds"] = stage1_usage["seconds"]
        self.record["stage1_charge"] = stage1_usage
        self.save()

    def begin(self, script, args):
        seed = int(args[args.index("--seed") + 1]) if script == TRAIN else None
        self.record["active"] = dict(script=script, started=previous.now().isoformat(), elapsed=0.,
                                     pid=None, seed=seed,
                                     training_seconds_at_start=training_counts(seed)["active_seconds"] if seed else None)
        self.save()

    def observe(self, elapsed, pid):
        active = self.record["active"]
        active["elapsed"] = max(elapsed, active["elapsed"])
        active["pid"] = pid
        self.save()
        if self.exhausted:
            (RUN / PAUSE).touch(exist_ok=True)

    def reconcile(self):
        saved = self.record["active"]
        if not saved:
            return
        self.wait_for_previous_worker(saved)
        elapsed = measured_until_exit(RUN, saved, training_counts)
        self.record["reconciled"].append(dict(script=saved["script"], started=saved["started"],
            charged_seconds=elapsed, evidence="last heartbeat, log write or committed training activity"))
        self.finish(elapsed)

    def wait_for_previous_worker(self, active):
        started = datetime.fromisoformat(active["started"]).timestamp()
        pid = active["pid"]
        while pid and previous.process_running(pid, started):
            self.observe(max(0, time.time() - started), pid)
            if active["script"] == EVALUATE and (RUN / PAUSE).exists():
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(2)


def check_budget(occupancy):
    if occupancy.exhausted:
        raise previous.BudgetExhausted
    if (RUN / PAUSE).exists():
        raise previous.Paused


def publish(state, occupancy, parent_budget, **details):
    seconds = occupancy.seconds
    write_json(OUTPUT / "supervision.json", dict(
        state=state, pid=os.getpid(), utc=previous.now().isoformat(), parent_budget=parent_budget,
        scope=trainer.COLD_SCOPE, charged_seconds=seconds, charged_hours=seconds / 3600,
        remaining_hours=max(0, HOURS - seconds / 3600), accounting=occupancy.record, **details))


def invoke(script, args, occupancy):
    check_budget(occupancy)
    command = [sys.executable, "-X", "utf8", "-u", str(Path(__file__).with_name(script)), *args]
    log = RUN / LOG
    occupancy.begin(script, args)
    start = time.monotonic()
    worker = None
    try:
        with log.open("ab") as stream:
            stream.write((f"\n{previous.now().isoformat()} {script} {' '.join(args)}\n").encode())
            stream.flush()
            worker = subprocess.Popen(command, cwd=trainer.ROOT, stdout=stream, stderr=subprocess.STDOUT)
            occupancy.observe(time.monotonic() - start, worker.pid)
            while True:
                try:
                    code = worker.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    occupancy.observe(time.monotonic() - start, worker.pid)
                    if script == EVALUATE and (RUN / PAUSE).exists():
                        worker.terminate()
    except KeyboardInterrupt:
        (RUN / PAUSE).touch(exist_ok=True)
        if worker and script == EVALUATE:
            worker.terminate()
        if worker:
            worker.wait()
        raise previous.Paused from None
    finally:
        if worker is None or worker.poll() is not None:
            occupancy.finish(time.monotonic() - start)
    check_budget(occupancy)
    if code:
        raise RuntimeError(f"{script} exited with {code}; see {log}")


def ensure_checkpoint(seed, budget, parents, parent_budget, occupancy):
    folder = RUN / f"seed-{seed}"
    receipt = OUTPUT / f"seed-{seed}-{budget}.json"
    paths = (receipt, folder / f"policy-{budget}.pt", folder / f"state-{budget}.pt")
    if not all(p.is_file() for p in paths):
        publish("training", occupancy, parent_budget, train_seed=seed, milestone=budget)
        invoke(TRAIN, ["--seed", str(seed), "--parent-budget", str(parent_budget),
                       "--through-decisions", str(budget)], occupancy)
    parent_hash = parents[seed]["sha"]
    _, policy_sha, state_sha = exam.checkpoint(seed, budget, parent_hash)
    saved = previous.read(receipt)
    expected = (budget, parent_budget, parent_hash, policy_sha, state_sha)
    actual = tuple(saved[key] for key in ("ppo_decisions", "parent_budget", "parent_policy_sha256",
                                          "policy_sha256", "state_sha256"))
    if expected != actual or saved["optimizer_steps"] <= 0 or saved["optimizer_states"] <= 0:
        raise ValueError("Stage 2 milestone receipt does not match its complete checkpoint")
    return policy_sha, state_sha


def ensure_report(phase, budget, seed, proof, hashes, parent_hash, occupancy, parent_budget):
    target = exam.report_path(phase, budget, seed)
    if not target.is_file():
        publish("evaluating", occupancy, parent_budget, phase=phase, train_seed=seed, milestone=budget)
        invoke(EVALUATE, ["--phase", phase, "--seed", str(seed), "--budget", str(budget)], occupancy)
    report = previous.read(target)
    seed_key = exam.CONFIRMATION[budget][seed] if phase == "confirmation" else exam.DISCOVERY[
        "extension" if budget == 3_000_000 else "initial"][seed]
    if ((report["phase"], report["budget"], report["train_seed"], report["parent_budget"],
         report["parent_acceptance_sha256"], report["identity"]["seed"],
         report["policy_sha256"], report["state_sha256"])
            != (phase, budget, seed, parent_budget, proof, seed_key, *hashes)
            or report["identity"]["parent_sha256"] != parent_hash
            or report["identity"]["games"] != exam.GAMES[phase]
            or report["identity"]["native"] != trainer.NATIVE
            or any(report["identity"]["rules"].get(k) != v for k, v in trainer.full_rules().items())):
        raise ValueError("Stage 2 evaluation does not match the paired seed and checkpoint")
    raw = OUTPUT / phase / f"seed-{seed}" / str(seed_key)
    paths = dict(script="script", parent="parent", candidate=f"candidate-{budget}")
    if set(report["raw_sha256"]) != set(paths):
        raise ValueError("Stage 2 evaluation lacks a required paired control")
    for label, stem in paths.items():
        trainer.expect_sha(raw / f"{stem}.games.jsonl.gz", report["raw_sha256"][label])


def supervise(through, parents, parent_budget, proof, occupancy):
    def milestone(budget):
        for seed in exam.SEEDS:
            hashes = ensure_checkpoint(seed, budget, parents, parent_budget, occupancy)
            ensure_report("validation", budget, seed, proof, hashes, parents[seed]["sha"], occupancy, parent_budget)

    check_budget(occupancy)
    milestone(300_000)
    if through == 300_000:
        return "stopped_at_requested_milestone", through
    budget = 1_000_000
    milestone(budget)
    check_budget(occupancy)
    result = exam.choose(budget, proof)
    if result["outcome"] == "extend_to_3m":
        if through < 3_000_000:
            return "extension_eligible", budget
        budget = 3_000_000
        milestone(budget)
        check_budget(occupancy)
        result = exam.choose(budget, proof)
    if result["outcome"] != "nominate":
        return "validation_stopped", budget

    for seed in exam.SEEDS:
        hashes = ensure_checkpoint(seed, budget, parents, parent_budget, occupancy)
        ensure_report("confirmation", budget, seed, proof, hashes, parents[seed]["sha"], occupancy, parent_budget)
    acceptance = OUTPUT / f"acceptance-{budget}.json"
    if not acceptance.exists():
        # Resume if both results were saved immediately before the verdict was published.
        invoke(EVALUATE, ["--phase", "confirmation", "--seed", str(exam.SEEDS[-1]), "--budget", str(budget)], occupancy)
    approved = previous.read(acceptance)
    if (approved["budget"] != budget or approved["selection_sha256"] != previous.digest(exam.selection_path(budget))
            or set(approved["results"]) != {str(s) for s in exam.SEEDS}):
        raise ValueError("Stage 2 independent acceptance disagrees with the locked selection")
    verified = []
    for seed in exam.SEEDS:
        report = exam.report_path("confirmation", budget, seed)
        trainer.expect_sha(report, approved["results"][str(seed)])
        verified.append(previous.read(report)["qualifies"] is True)
    if approved["both_pass"] is not all(verified):
        raise ValueError("Stage 2 independent acceptance verdict disagrees with the reports")
    return ("accepted" if approved["both_pass"] is True else "confirmation_failed"), budget


def preflight():
    budget, accepted, _ = exam.validated_parents()
    parents, proof = trainer.accepted_parents(budget)
    if accepted != proof["acceptance_sha256"]:
        raise ValueError("Trainer and evaluator disagree about the accepted Stage 1 parents")
    for seed in exam.SEEDS:
        trainer.config_from_parent(parents[seed], seed)
    return budget, parents, accepted, trainer.cold_evidence()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through-decisions", type=int, choices=exam.BUDGETS, default=3_000_000)
    parser.add_argument("--check-only", action="store_true", help="Verify acceptance, cold rules and Stage 1 charge without launching workers")
    args = parser.parse_args()
    try:
        budget, parents, proof, cold = preflight()
        usage = carry_in()
        if args.check_only:
            print(json.dumps(dict(parent_budget=budget, parent_weights={s: r["sha"] for s, r in parents.items()},
                                  cold_gate=cold, stage1_charge=usage), indent=2))
            return
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    folder = RUN / "supervisor"
    folder.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with run_lock(previous.RUN / "supervisor"), run_lock(folder):
        occupancy = Occupancy(carry_in())
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            torch.set_num_threads(2)
            occupancy.reconcile()
            exam.freeze()
            state, milestone = supervise(args.through_decisions, parents, budget, proof, occupancy)
            publish(state, occupancy, budget, milestone=milestone)
        except previous.BudgetExhausted:
            publish("budget_exhausted_at_checkpoint", occupancy, budget)
        except previous.Paused:
            publish("paused_at_checkpoint", occupancy, budget)
        except Exception as error:
            publish("needs_attention", occupancy, budget, error=str(error))
            raise
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
