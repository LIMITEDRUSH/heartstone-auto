"""Serialize both 37.2 Stage 1 training seeds and their independent evaluations."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import subprocess
import sys
import time

import torch

from evaluate_curriculum37_stage1 import (
    OUTPUT, RUN, TRAIN_SEEDS, confirmation_report, digest, evaluation_folder, locked, read, selection, validation_report,
)
from train_stage_a import run_lock, write_json


SCRIPTS = Path(__file__).resolve().parent
MARKS = (10_000, 20_000, 300_000, 1_000_000, 3_000_000)
STAGE6_DECISIONS = 310_000_000
TOTAL_HOURS = 336
WORKER_LOG = "supervisor-worker.log"


class Paused(Exception):
    pass


class BudgetExhausted(Exception):
    pass


def now():
    return datetime.now(timezone.utc)


def run_dir(seed):
    return RUN / f"seed-{seed}"


def training_counts(seed):
    path = run_dir(seed) / "progress.json"
    if not path.exists():
        return dict(ppo_decisions=0, collected_decisions=0, games=0, iteration=0, active_seconds=0, next_rollout_seed=None)
    row = read(path)
    return {k: row[k] for k in ("ppo_decisions", "collected_decisions", "games", "iteration", "active_seconds",
                                "next_rollout_seed")}


class Occupancy:
    def __init__(self):
        self.path = RUN / "supervisor/occupancy.json"
        if self.path.exists():
            self.record = read(self.path)
        else:
            inherited = sum(training_counts(seed)["active_seconds"] for seed in TRAIN_SEEDS)
            self.record = dict(budget_hours=TOTAL_HOURS, preexisting_training_seconds=inherited,
                               worker_seconds=0.0, active=None, reconciled=[])
            self.save()
        if self.record["budget_hours"] != TOTAL_HOURS:
            raise ValueError("Existing occupancy budget differs")

    def save(self):
        write_json(self.path, self.record)

    @property
    def seconds(self):
        active = self.record["active"]
        return self.record["preexisting_training_seconds"] + self.record["worker_seconds"] + (active["elapsed"] if active else 0)

    @property
    def exhausted(self):
        return self.seconds >= TOTAL_HOURS * 3600

    def begin(self, script, args):
        seed = int(args[args.index("--seed") + 1]) if script == "train_curriculum37.py" else None
        self.record["active"] = dict(script=script, started=now().isoformat(), elapsed=0.0, pid=None, seed=seed,
                                     training_seconds_at_start=training_counts(seed)["active_seconds"] if seed else None)
        self.save()

    def observe(self, elapsed, pid):
        active = self.record["active"]
        active["elapsed"] = max(elapsed, active["elapsed"])
        active["pid"] = pid
        self.save()
        if self.exhausted and active["seed"] is not None:
            (RUN / "pause-after-update").touch(exist_ok=True)

    def finish(self, elapsed):
        self.record["worker_seconds"] += max(elapsed, self.record["active"]["elapsed"])
        self.record["active"] = None
        self.save()

    def reconcile(self):
        active = self.record["active"]
        if active is None:
            return
        started = datetime.fromisoformat(active["started"]).timestamp()
        while active["pid"] and process_running(active["pid"], started):
            self.observe(max(0, time.time() - started), active["pid"])
            time.sleep(2)
        elapsed = active["elapsed"]
        worker_log = RUN / WORKER_LOG
        if worker_log.is_file():
            elapsed = max(elapsed, worker_log.stat().st_mtime - started)
        if active["seed"] is not None:
            elapsed = max(elapsed, training_counts(active["seed"])["active_seconds"] - active["training_seconds_at_start"])
        self.record["reconciled"].append(dict(script=active["script"], started=active["started"],
            charged_seconds=elapsed, evidence="last worker heartbeat, log write, or committed training activity"))
        self.finish(elapsed)


def process_running(pid, started):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    filetime_ptr = ctypes.POINTER(wintypes.FILETIME)
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, filetime_ptr, filetime_ptr, filetime_ptr, filetime_ptr)
    handle = kernel.OpenProcess(0x00101000, False, pid)  # Wait and query limited information.
    if not handle:
        if ctypes.get_last_error() in (87, 1168):  # No process with that PID.
            return False
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        outcome = kernel.WaitForSingleObject(handle, 0)
        if outcome not in (0, 258):
            raise ctypes.WinError(ctypes.get_last_error())
        if outcome == 0:
            return False
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        creation = (ticks - 116444736000000000) / 10_000_000
        return started - 1 <= creation <= started + 30
    finally:
        kernel.CloseHandle(handle)


def projection(occupancy, goal, stage6_rate=None):
    accounts = {seed: training_counts(seed) for seed in TRAIN_SEEDS}
    active = sum(row["active_seconds"] for row in accounts.values())
    decisions = sum(row["ppo_decisions"] for row in accounts.values())
    rate = decisions / active if decisions and active > 0 else None
    remaining_ppo = sum(max(0, goal - row["ppo_decisions"]) for row in accounts.values())
    charged_hours = occupancy.seconds / 3600
    available = max(0, TOTAL_HOURS - charged_hours)
    phasesix_rate = stage6_rate if stage6_rate is not None else rate
    stage1_hours = remaining_ppo / rate / 3600 if rate else None
    if not remaining_ppo:
        stage1_hours = 0
    stage6_hours = STAGE6_DECISIONS / phasesix_rate / 3600 if phasesix_rate else None
    sum_hours = stage1_hours + stage6_hours if stage1_hours is not None and stage6_hours is not None else None
    return dict(
        measured_by_seed=accounts, stage1_target_per_seed=goal, stage1_active_seconds=active,
        stage1_ppo_per_active_second=rate, stage1_remaining_ppo=remaining_ppo,
        stage1_remaining_training_hours=stage1_hours,
        total_occupancy_budget_hours=TOTAL_HOURS, charged_occupancy_hours=charged_hours,
        remaining_occupancy_hours=available, accounting=occupancy.record,
        stage6_decisions=STAGE6_DECISIONS, stage6_projected_training_hours=stage6_hours,
        stage6_rate_source="separately supplied" if stage6_rate is not None else "stage 1 rate scenario only",
        stage1_plus_stage6_exceeds_remaining_occupancy=sum_hours > available if sum_hours is not None else None,
        scope="Training-time projection. Middle stages, evaluations, and future pauses are unpriced.",
    )


def publish(state, occupancy, goal, stage6_rate, **details):
    write_json(OUTPUT / "supervision.json", dict(state=state, pid=os.getpid(), utc=now().isoformat(),
               **details, budget=projection(occupancy, goal, stage6_rate)))


def invoke(script, args, occupancy):
    log = RUN / WORKER_LOG
    command = [sys.executable, "-X", "utf8", "-u", str(SCRIPTS / script), *args]
    for attempt in range(1, 5):
        if occupancy.exhausted:
            raise BudgetExhausted
        if (RUN / "pause-after-update").exists():
            raise Paused
        occupancy.begin(script, args)
        started = time.monotonic()
        with log.open("ab") as stream:
            offset = stream.tell()
            stream.write((f"\n{now().isoformat()} attempt={attempt} {script} {' '.join(args)}\n").encode())
            stream.flush()
            with subprocess.Popen(command, cwd=SCRIPTS.parent, stdout=stream, stderr=subprocess.STDOUT) as worker:
                occupancy.observe(time.monotonic() - started, worker.pid)
                while True:
                    try:
                        code = worker.wait(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        occupancy.observe(time.monotonic() - started, worker.pid)
        occupancy.finish(time.monotonic() - started)
        if occupancy.exhausted:
            raise BudgetExhausted
        if (RUN / "pause-after-update").exists():
            raise Paused
        if code == 0:
            return
        with log.open("rb") as stream:
            stream.seek(max(offset, log.stat().st_size - 8192))
            tail = stream.read().decode("utf8", "replace")
        if attempt == 4 or any(x in tail for x in ("ValueError:", "AssertionError", "FileNotFoundError:")):
            raise RuntimeError(f"{script} exited with {code}; see supervisor-worker.log")
        time.sleep(15 * attempt)


def artifacts(seed, amount):
    folder = run_dir(seed)
    return folder / f"policy-{amount}.pt", folder / f"state-{amount}.pt"


def inspect_archive(seed, amount):
    weights, full = artifacts(seed, amount)
    if not weights.is_file() or not full.is_file():
        return None
    weights_hash, full_hash = digest(weights), digest(full)
    compact = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    state = torch.load(full, map_location="cpu", weights_only=True, mmap=True)
    counters = state["status"]
    if (compact["ppo_decisions"], state["ppo_decisions"], counters["ppo_decisions"]) != (amount, amount, amount):
        raise ValueError("Milestone artifacts declare different PPO budgets")
    if "optimizer" not in state or "model" not in state:
        raise ValueError("Milestone archive lacks policy or optimizer state")
    if compact["model"].keys() != state["model"].keys() or not all(
            torch.equal(tensor, state["model"][key]) for key, tensor in compact["model"].items()):
        raise ValueError("Milestone policy differs from the full state")
    if amount and (not state["optimizer"]["state"] or counters["optimizer_steps"] <= 0):
        raise ValueError("Noninitial milestone lacks initialized AdamW state")
    witness = {key: counters[key] for key in ("iteration", "next_rollout_seed", "active_seconds", "optimizer_steps")}
    if digest(weights) != weights_hash or digest(full) != full_hash:
        raise ValueError("Milestone artifacts changed during verification")
    return dict(ppo_decisions=amount, train_seed=seed, policy_sha256=weights_hash,
                state_sha256=full_hash, configuration_sha256=state["identity"], **witness)


def ensure_checkpoint(seed, amount, occupancy, goal, stage6_rate):
    receipt = inspect_archive(seed, amount)
    if receipt is None:
        publish("training", occupancy, goal, stage6_rate, train_seed=seed, milestone=amount)
        invoke("train_curriculum37.py", ["--seed", str(seed), "--through-decisions", str(amount)], occupancy)
        receipt = inspect_archive(seed, amount)
    if receipt is None:
        raise RuntimeError("Training worker returned without both committed milestone archives")
    if amount == 20_000:
        before = inspect_archive(seed, 10_000)
        if (before is None or before["iteration"] >= receipt["iteration"]
                or before["next_rollout_seed"] >= receipt["next_rollout_seed"]
                or before["active_seconds"] >= receipt["active_seconds"]
                or before["optimizer_steps"] >= receipt["optimizer_steps"]
                or before["configuration_sha256"] != receipt["configuration_sha256"]):
            raise ValueError("20k milestone does not show continued progress from its 10k checkpoint")
    folder = OUTPUT / "milestones"
    folder.mkdir(exist_ok=True)
    locked(folder / f"seed-{seed}-budget-{amount}.json", receipt)


def ensure_evaluations(phase, amount, occupancy, goal, stage6_rate):
    report = validation_report if phase == "validation" else confirmation_report
    for seed in TRAIN_SEEDS:
        if not report(seed, amount).is_file():
            publish("evaluating", occupancy, goal, stage6_rate, train_seed=seed, milestone=amount, phase=phase)
            invoke("evaluate_curriculum37_stage1.py", ["--seed", str(seed), "--budget", str(amount), "--phase", phase],
                   occupancy)
        artifact = read(report(seed, amount))
        weights, _ = artifacts(seed, amount)
        if (artifact["phase"], artifact["train_seed"], artifact["budget"]) != (phase, seed, amount):
            raise ValueError("Unexpected phase, seed or budget in the evaluation report")
        folder = evaluation_folder(phase, amount, seed)
        raw = {key: file for key, file in (("script", "script"), ("uniform", "uniform"),
                                           ("policy", f"policy-seed-{seed}-{amount}"))}
        if artifact["policy_sha256"] != digest(weights) or any(
                digest(folder / f"{name}.games.jsonl.gz") != artifact["raw_sha256"][label]
                for label, name in raw.items()):
            raise ValueError("Evaluation policy differs from the fixed training checkpoint")
    if phase == "confirmation" and not (OUTPUT / f"acceptance-{amount}.json").is_file():
        # Both per-seed reports may have committed immediately before interruption.
        invoke("evaluate_curriculum37_stage1.py", ["--seed", str(TRAIN_SEEDS[-1]), "--budget", str(amount),
                                                   "--phase", phase], occupancy)


def select_budget(amount, occupancy, goal, stage6_rate):
    if not selection(amount).is_file():
        publish("selecting", occupancy, goal, stage6_rate, milestone=amount)
        invoke("evaluate_curriculum37_stage1.py", ["--budget", str(amount), "--phase", "select"], occupancy)
    return read(selection(amount))["outcome"]


def supervise(through, occupancy, stage6_rate):
    goal = min(through, 1_000_000)
    for amount in MARKS[:-1]:
        if through < amount:
            publish("stopped_at_requested_milestone", occupancy, goal, stage6_rate, milestone=through)
            return
        for seed in TRAIN_SEEDS:
            ensure_checkpoint(seed, amount, occupancy, goal, stage6_rate)
        if amount == 20_000:
            for seed in TRAIN_SEEDS:
                ensure_checkpoint(seed, 0, occupancy, goal, stage6_rate)
            ensure_evaluations("validation", 0, occupancy, goal, stage6_rate)
        elif amount >= 300_000:
            ensure_evaluations("validation", amount, occupancy, goal, stage6_rate)
    amount = 1_000_000
    outcome = select_budget(amount, occupancy, goal, stage6_rate)
    if outcome == "extend_to_3m":
        amount = 3_000_000
        goal = amount
        if through < amount:
            publish("extension_eligible", occupancy, goal, stage6_rate, milestone=1_000_000)
            return
        for seed in TRAIN_SEEDS:
            ensure_checkpoint(seed, amount, occupancy, goal, stage6_rate)
        ensure_evaluations("validation", amount, occupancy, goal, stage6_rate)
        outcome = select_budget(amount, occupancy, goal, stage6_rate)
    if outcome == "nominate":
        ensure_evaluations("confirmation", amount, occupancy, goal, stage6_rate)
        passed = read(OUTPUT / f"acceptance-{amount}.json")["passed"]
        publish("accepted" if passed else "confirmation_failed", occupancy, goal, stage6_rate, milestone=amount)
    else:
        publish("validation_stopped", occupancy, goal, stage6_rate, milestone=amount)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through-decisions", type=int, choices=MARKS, default=MARKS[-1],
                        help="Highest Stage 1 budget per seed, subject to the locked extension gate")
    parser.add_argument("--stage6-decisions-per-second", type=float, help="Externally measured rate for budget projection")
    args = parser.parse_args()
    if args.stage6_decisions_per_second is not None and not 0 < args.stage6_decisions_per_second < float("inf"):
        parser.error("Stage 6 rate must be positive and finite")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    folder = RUN / "supervisor"
    folder.mkdir(exist_ok=True, parents=True)
    with run_lock(folder):
        occupancy = Occupancy()
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            torch.set_num_threads(2)
            occupancy.reconcile()
            supervise(args.through_decisions, occupancy, args.stage6_decisions_per_second)
        except BudgetExhausted:
            publish("budget_exhausted_at_checkpoint", occupancy, min(args.through_decisions, 1_000_000),
                    args.stage6_decisions_per_second)
        except Paused:
            publish("paused_at_checkpoint", occupancy, min(args.through_decisions, 1_000_000),
                    args.stage6_decisions_per_second)
        except Exception as exc:
            publish("needs_attention", occupancy, min(args.through_decisions, 1_000_000),
                    args.stage6_decisions_per_second, error=str(exc))
            raise
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
