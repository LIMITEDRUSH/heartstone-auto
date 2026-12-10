"""Supervise the local script-only run and its serialized milestone evaluations."""
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from train_stage1_scale import MARKS, PUBLIC, RUN, START, TARGET
from train_stage1_scale import LR, PER_UPDATE, optimizer_check
from train_stage_a import run_lock, write_json
from train_mixed_opponents import digest, read


SCRIPTS = Path(__file__).resolve().parent


def status(state, **details):
    write_json(PUBLIC / "supervision.json", dict(utc=datetime.now(timezone.utc).isoformat(),
               pid=os.getpid(), state=state, **details))


def reconcile_progress():
    """Recover the small progress receipt if the atomic optimizer commit reached disk first."""
    latest = RUN / "latest.pt"
    public = PUBLIC / "progress.json"
    recorded = read(public) if public.exists() else {}
    sha = digest(latest)
    if recorded.get("latest_sha256") == sha:
        return recorded
    saved = torch.load(latest, map_location="cpu", weights_only=True)
    optimizer_check(saved)
    it = saved["iteration"]
    if recorded.get("patch_ppo", START) > it * PER_UPDATE:
        raise ValueError("Public counter exceeds the available optimizer checkpoint")
    parent = read(RUN / "protocol.json")["parent_counts"]
    observed, games, seconds = parent["collected"], parent["games"], 0.0
    new = it * PER_UPDATE - START
    if new <= 0:
        raise ValueError("No continuation updates available for progress recovery")
    for index in range(START // PER_UPDATE + 1, it + 1):
        row = read(RUN / "updates" / f"{index:05}.json")
        if (row["iteration"] != index or row["admitted"] != PER_UPDATE or row["lr"] != LR
                or row["observed_actions"] != row["finished_decisions"] or row["injected_boards"]
                or row["dropped"] or row["rejected"] or row["skipped"]):
            raise ValueError("Cannot reconstruct progress from the committed sampler ledger")
        observed += row["observed_actions"]
        games += row["completed_episodes"]
        seconds += row["elapsed_s"]
    speed = new / seconds
    recovered = dict(utc=datetime.now(timezone.utc).isoformat(), iteration=it, patch_ppo=it * PER_UPDATE,
                     patch_collected=observed, patch_games=games, inherited_ppo=START, continuation_ppo=new,
                     last_lr=LR, last_kl=row["kl"], last_clipfrac=row["clipfrac"], target=TARGET,
                     ppo_per_training_second=speed, remaining_training_hours=(TARGET-it*PER_UPDATE)/speed/3600,
                     latest_sha256=sha, replay_injections=0)
    write_json(public, recovered)
    return recovered


def invoke(script, args, state, budget):
    log = RUN / "worker.log"
    command = [sys.executable, "-X", "utf8", "-u", str(SCRIPTS / script), *args]
    for attempt in range(1, 5):
        status(state, milestone=budget, attempt=attempt)
        with log.open("ab") as stream:
            offset = stream.tell()
            stream.write(("\n" + datetime.now(timezone.utc).isoformat() + " " + script + " " + " ".join(args) + "\n").encode())
            stream.flush()
            code = subprocess.run(command, cwd=SCRIPTS.parent, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code == 0:
            return
        with log.open("rb") as stream:
            stream.seek(max(offset, log.stat().st_size - 8192))
            tail = stream.read().decode("utf8", errors="replace")
        if ("ValueError:" in tail or "AssertionError" in tail or "FileNotFoundError:" in tail
                or "already locked" in tail or attempt == 4):
            raise RuntimeError(f"{script} exited {code}. See {log}")
        status("retrying", milestone=budget, exit_code=code, attempt=attempt)
        time.sleep(15 * attempt)


def run_to(amount):
    if (RUN / "pause-after-update").exists():
        status("paused_at_checkpoint", milestone=amount)
        return False
    current = reconcile_progress()["patch_ppo"]
    needs_mark = amount in MARKS and not (PUBLIC / f"milestone-{amount}.json").exists()
    if current < amount or (current == amount and needs_mark):
        invoke("train_stage1_scale.py", ["--arm", "script", "--through-decisions", str(amount)], "training", amount)
    if current > amount and needs_mark:
        raise RuntimeError("Missing recovery artifact for an earlier milestone")
    current = reconcile_progress()["patch_ppo"]
    if (RUN / "pause-after-update").exists():
        status("paused_at_checkpoint", milestone=amount)
        return False
    if current < amount:
        raise RuntimeError("Worker exited before the requested checkpoint")
    return True


def evaluate(amount):
    folder = PUBLIC / "evaluation"
    wanted = ["native", "local"]
    if (RUN.parents[1] / "firestone-258741/holdout.json").exists():
        wanted.append("firestone")
    if any(not (folder / c / f"milestone-{amount}.json").exists() for c in wanted):
        invoke("evaluate_stage1_scale.py", ["--decisions", str(amount), "--condition", "all"], "evaluating", amount)
    return all((folder / c / f"milestone-{amount}.json").exists() for c in ("native", "local", "firestone"))


def main():
    root = RUN / "supervisor"
    root.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        if os.name == "nt":
            # Keep the system awake only for the lifetime of this training supervisor.
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            if not run_to(3_100_000):
                return
            ready = evaluate(START)
            if not ready:
                if not run_to(3_500_000):
                    return
                evaluate(START)
            for amount in MARKS:
                if not run_to(amount):
                    return
                for previous in (START, *[x for x in MARKS if x <= amount]):
                    evaluate(previous)
            expected = [PUBLIC / "evaluation" / c / f"milestone-{n}.json"
                        for n in (START, *MARKS) for c in ("native", "local", "firestone")]
            if not all(p.is_file() for p in expected):
                raise RuntimeError("Training complete; one or more independent evaluations are pending")
            status("complete", milestone=TARGET)
        except Exception as exc:
            status("needs_attention", error=str(exc))
            raise
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
