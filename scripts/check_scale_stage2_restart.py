"""Exercise power-interruption recovery without damaging either live training seed."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import scale_stage2_cold as job


def write_interrupted(directory):
    def partial(stream):
        stream.write(b"partial replacement")
        stream.flush()
        os.fsync(stream.fileno())
        os._exit(37)
    job.durable(directory / "gen-0000002.pt", partial)


def verify_paused():
    state = job.old.get_json(job.ROOT / "state.json")
    if state["state"] != "paused" or job.active():
        raise RuntimeError("Check only a gracefully stopped worker")
    config = job.old.get_json(job.ROOT / "plan.json")
    seeds = {}
    for seed in job.SEEDS:
        record = config["starting_checkpoints"][str(seed)]
        folder = job.ROOT / f"seed-{seed}"
        checkpoint, count = job.select_checkpoint(folder, seed, record)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        status = payload["status"]
        steps = {int(v["step"]) for v in payload["optimizer"]["state"].values()}
        if (steps != {status["optimizer_steps"]} or count != status["ppo_decisions"] or
                status != {k:job.old.get_json(folder / "progress.json")[k] for k in status}):
            raise ValueError("Checkpoint and its published counters differ")
        seeds[str(seed)] = dict(sha256=job.FINGERPRINT(checkpoint), ppo_decisions=count,
                                adamw_steps=status["optimizer_steps"], next_rollout_seed=status["next_rollout_seed"])
    with tempfile.TemporaryDirectory(dir=job.ROOT) as temp:
        directory = Path(temp)
        identity = {"configuration_sha256":"test-only"}
        for i in (1, 2):
            path = directory / f"gen-{i:07d}.pt"
            job.durable(path, lambda f: f.write(bytes([i])*128))
            job.save_json(path.with_suffix(".json"), dict(identity="test-only", sha256=job.FINGERPRINT(path), ppo_decisions=i))
        worker = subprocess.run([sys.executable, __file__, "--interrupt", str(directory)])
        if worker.returncode != 37 or job.select_checkpoint(directory, 0, identity)[1] != 2:
            raise RuntimeError("Replacing a checkpoint lost the previous complete generation")
        (directory / "gen-0000002.pt").write_bytes(b"simulated corrupted newest generation")
        if job.select_checkpoint(directory, 0, identity)[1] != 1:
            raise RuntimeError("Fallback to the intact previous generation failed")
    job.save_json(job.REPORT / "restart-check.json", dict(utc=job.now(), pause_state=state, paused_seeds=seeds,
                  partial_write_worker_terminated=True, previous_generation_recovered_on_corruption=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interrupt", type=Path)
    args = parser.parse_args()
    write_interrupted(args.interrupt) if args.interrupt else verify_paused()
