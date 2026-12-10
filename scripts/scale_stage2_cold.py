"""Power-loss-resumable paired budget extension of the accepted 37.2 cold-lobby runs."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import torch

import train_curriculum37_stage2 as old
import evaluate_curriculum37_stage2 as exam
from reproduce_curriculum37_recorded_regression import accepted_stage2
from train_stage_a import run_lock

START, TARGET = 1_000_000, 3_000_000
ROOT = old.stage1.S15 / "runs/stage2-cold-budget-3m-v1"
REPORT = old.ROOT / "results/curriculum-37.2/scale-3m"
SEEDS = tuple(old.SEED_BASES)
PARENT = old.RUN
FINGERPRINT = old.stage1.digest
TESTS = {"script": 958_000_000, "recorded": 959_000_000}
GAMES = 256


def now():
    return datetime.now(timezone.utc).isoformat()


def durable(path, writer):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    if os.name == "nt":
        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
        if not move(str(temp), str(path), 0x1 | 0x8):  # replace existing, write through
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def save_json(path, value):
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    durable(path, lambda f: f.write(data))


def freeze(path, value):
    if path.exists():
        if old.get_json(path) != json.loads(json.dumps(value)):
            raise ValueError(f"Changed frozen run input: {path}")
    else:
        save_json(path, value)


def active():
    return not (ROOT / "pause.requested").exists()


def plan():
    _, accepted, parents = exam.validated_parents()
    proof, sources = accepted_stage2(parents, accepted)
    old.cold_evidence()
    records = {}
    for seed, (policy, sha) in sources.items():
        data = old.get_json(old.PUBLIC / f"seed-{seed}-{START}.json")
        folder = policy.parent
        protocol = old.get_json(folder / "protocol.json")
        if data["policy_sha256"] != sha or old.hash_json(protocol) != data["configuration_sha256"]:
            raise ValueError("Frozen weights or training configuration differ")
        for file, required in protocol["source"].items():
            old.expect_sha(old.SCRIPTS / file, required)
        old.expect_sha(folder / f"state-{START}.pt", data["state_sha256"])
        records[str(seed)] = {k: data[k] for k in ("policy_sha256", "state_sha256", "configuration_sha256")}
        records[str(seed)]["starting_seconds"] = data["active_seconds"]
    config = dict(build=old.BUILD, native=old.NATIVE, scope=old.COLD_SCOPE, acceptance_sha256=proof,
                  stage2_start=START, stage2_target=TARGET, starting_checkpoints=records,
                  freeze="continue original model, AdamW moments, constant LR, sampler sequence, reward and seven script seats",
                  evaluation=dict(seeds=TESTS, games_per_condition=GAMES, batch=32, reference=START,
                                  endpoints=["mean placement (paired 95% interval)", "first", "top4", "eighth", "T7–9 recruitment"],
                                  interpretation="paired within each training seed and exam; replay uncertainty conditional on 11 source games"),
                  prior_seconds=old.get_json(old.PUBLIC / "supervision.json")["charged_seconds"],
                  exam_sha256=FINGERPRINT(old.ROOT / "results/patch-37.2/transfer/exam-boards.json"),
                  retained_generations=2, commit="end of each complete PPO update, at most 10000 effective decisions")
    freeze(ROOT / "plan.json", config)
    freeze(REPORT / "plan.json", config)
    return config


def select_checkpoint(folder, seed, record):
    # A receipt is published only after the complete tensor archive is on disk.
    candidates = sorted(folder.glob("gen-*.json"), reverse=True)
    for receipt in candidates:
        try:
            meta = old.get_json(receipt)
            path = receipt.with_suffix(".pt")
            if meta["identity"] == record["configuration_sha256"] and FINGERPRINT(path) == meta["sha256"]:
                return path, meta["ppo_decisions"]
        except (OSError, ValueError, KeyError):
            continue
    if len(candidates) >= 2:
        raise RuntimeError(f"No intact rolling checkpoint for seed {seed}; original 1M state is preserved")
    return PARENT / f"seed-{seed}/state-{START}.pt", START


class TrainingSeed:
    def __init__(self, seed, record):
        self.seed = seed
        self.folder = ROOT / f"seed-{seed}"
        self.folder.mkdir(exist_ok=True, parents=True)
        source = PARENT / f"seed-{seed}"
        protocol = old.get_json(source / "protocol.json")
        self.identity = record["configuration_sha256"]
        self.cfg = old.stage1.TrainConfig(**protocol["config"])
        self.parent = protocol["parent_policy_sha256"]
        path, amount = select_checkpoint(self.folder, seed, record)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.status = state["status"]
        if (state["identity"] != self.identity or state["parent_policy_sha256"] != self.parent
                or self.status["ppo_decisions"] != amount or state["ppo_decisions"] != amount
                or self.status["next_rollout_seed"] != protocol["seed_base"] + 10_000 * self.status["iteration"]):
            raise RuntimeError("Invalid sampler, counters or source identity")
        self.model = old.load_policy(source / f"policy-{START}.pt", "cuda")
        self.model.load_state_dict(state["model"])
        self.optimizer = old.adamw(self.model, self.cfg)
        self.optimizer.load_state_dict(state["optimizer"])
        if (int(self.optimizer.state[self.model.card.projection]["step"]) != self.status["optimizer_steps"]
                or self.optimizer.param_groups[0]["lr"] != self.cfg.lr):
            raise RuntimeError("Mismatched optimizer state")
        print(f"restored {seed} at PPO={amount}, AdamW={self.status['optimizer_steps']}, next={self.status['next_rollout_seed']}", flush=True)
        self.publish()

    def publish(self):
        s = self.status
        if s["ppo_decisions"] > START:
            row_path = self.folder / "updates" / f"{s['iteration']:07d}.json"
            # A fallback generation can replay this iteration. Its committed
            # optimizer/sampler state is authoritative over any orphaned log.
            save_json(row_path, s["last_update"])
        result = dict(**s, seed=self.seed, added=s["ppo_decisions"] - START, target=TARGET,
                      configuration_sha256=self.identity)
        save_json(self.folder / "progress.json", result)
        save_json(REPORT / f"seed-{self.seed}.json", result)
        if s["ppo_decisions"] == TARGET:
            policy = self.folder / f"policy-{TARGET}.pt"
            if not policy.exists():
                durable(policy, lambda f: torch.save(old.stage1.policy_blob(self.model, TARGET), f))
            freeze(self.folder / "final.json", dict(config=self.identity, budget=TARGET, policy_sha256=FINGERPRINT(policy)))

    def update(self):
        s = self.status
        quota = min(self.cfg.decisions_per_iter, TARGET-s["ppo_decisions"])
        row = old.update(self.model, self.optimizer, self.cfg, torch.device("cuda"), quota, s["next_rollout_seed"])
        new = dict(iteration=s["iteration"]+1, ppo_decisions=s["ppo_decisions"]+row["used"],
                   collected_decisions=s["collected_decisions"]+row["collected"], games=s["games"]+row["games"],
                   active_seconds=s["active_seconds"]+row["total_seconds"], next_rollout_seed=row["seed"]+10_000,
                   optimizer_steps=s["optimizer_steps"]+row["ppo"]["updates"], last_update=row)
        path = self.folder / f"gen-{new['iteration']:07d}.pt"
        data = dict(**old.stage1.policy_blob(self.model, new["ppo_decisions"]), status=new,
                    optimizer=self.optimizer.state_dict(), identity=self.identity, parent_policy_sha256=self.parent)
        durable(path, lambda f: torch.save(data, f))
        save_json(path.with_suffix(".json"), dict(identity=self.identity, sha256=FINGERPRINT(path),
                                                  ppo_decisions=new["ppo_decisions"]))
        self.status = new
        self.publish()
        for receipt in sorted(self.folder.glob("gen-*.json"), reverse=True)[2:]:
            receipt.unlink()
            receipt.with_suffix(".pt").unlink(missing_ok=True)


def run(probe=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    with run_lock(ROOT), run_lock(PARENT / "supervisor"):
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.78)
        config = plan()
        freeze(REPORT / "implementation.json", {f:FINGERPRINT(old.SCRIPTS / f) for f in
               ("scale_stage2_cold.py", "scale_stage2_exam.py", "optimize_recorded_boards.py",
                "diagnose_recorded_games.py", "evaluate_curriculum37_stage2.py")})
        start_wall = time.monotonic()
        seeds = [TrainingSeed(s, config["starting_checkpoints"][str(s)]) for s in SEEDS]
        target = START + 10_000 if probe else TARGET
        try:
            while active():
                unfinished = [arm for arm in seeds if arm.status["ppo_decisions"] < target]
                if not unfinished:
                    break
                # Alternate every update so a shutdown preserves similar budgets for both arms.
                arm = min(unfinished, key=lambda a: (a.status["ppo_decisions"], a.seed))
                amount = arm.status["ppo_decisions"]
                save_json(ROOT / "state.json", dict(state="training", pid=os.getpid(), utc=now(), seed=arm.seed, from_ppo=amount))
                arm.update()
                extra = sum(a.status["active_seconds"] - config["starting_checkpoints"][str(a.seed)]["starting_seconds"] for a in seeds)
                if (extra + config["prior_seconds"]) / 3600 >= 336:
                    (ROOT / "pause.requested").touch()
            if not active():
                end = "paused"
            elif probe:
                end = "restart_probe"
            else:
                from scale_stage2_exam import evaluate
                del seeds
                torch.cuda.empty_cache()
                save_json(ROOT / "state.json", dict(state="evaluating", pid=os.getpid(), utc=now()))
                end = "complete" if evaluate(config, ROOT, REPORT, active) else "paused"
        except BaseException as err:
            save_json(ROOT / "state.json", dict(state="interrupted", utc=now(), reason=str(err)))
            raise
        save_json(ROOT / "state.json", dict(state=end, utc=now(), invocation_seconds=time.monotonic()-start_wall))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true", help="Commit one update per seed and exit")
    run(cli.parse_args().probe)
