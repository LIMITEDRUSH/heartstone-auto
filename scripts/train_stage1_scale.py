"""Continue only the accepted 37.2 native-script PPO policy, including AdamW state."""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import train_mixed_opponents as base
from train_stage_a import run_lock, write_json


RUN = base.S15 / "runs/script-scale-310m"
HISTORY = base.S15 / "runs/cold-matched-v1"
PUBLIC = base.ROOT / "results/stage1-scale-37.2"
PARENT = HISTORY / "script/latest.pt"
PARENT_SHA = "b314a31eb7edeab438419e444983a570179a62aa5f9da993bcf01db0832ee9ea"
PROMOTED = base.ROOT / "results/diagnosis-37.2/promoted/policy.pt"
PROMOTED_SHA = "e0357195415eb95c5c8dc6c645d876e762b81b13011f2ddc7e3ee1ddc1f4d958"
TARGET = 310_000_000
START = 3_000_000
MARKS = (10_000_000, 30_000_000, 100_000_000, TARGET)
PER_UPDATE = base.QUOTA
LR = 0.00042073578595317726


def same_or_create(path, data):
    if path.exists():
        if base.read(path) != json.loads(json.dumps(data)):
            raise ValueError(f"Existing experiment input differs: {path}")
    else:
        write_json(path, data)


def policy_matches(full, policy):
    return (full["model_config"] == policy["model_config"] and
            full["model"].keys() == policy["model"].keys() and
            all(torch.equal(v, policy["model"][k]) for k, v in full["model"].items()))


def optimizer_check(checkpoint):
    iteration = checkpoint["iteration"]
    opt = checkpoint["opt"]
    if len(opt["param_groups"]) != 1 or opt["param_groups"][0]["lr"] != LR:
        raise ValueError("Learning rate or optimizer group count differs from the source")
    states = list(opt["state"].values())
    if (not states or len(states) != len(opt["param_groups"][0]["params"]) or
            any(int(s["step"]) != iteration * 3 or not all(torch.isfinite(s[k]).all()
                for k in ("exp_avg", "exp_avg_sq")) for s in states)):
        raise ValueError("Incomplete, divergent or non-finite AdamW state")
    return len(states)


def bootstrap():
    code = base.read(base.DATA.parent / "cold-start/training-code.json")
    for name, expected in code["files"].items():
        if base.digest(base.ROOT / name) != expected:
            raise ValueError("Pinned training dependency changed: " + name)
    if base.digest(PARENT) != PARENT_SHA or base.digest(PROMOTED) != PROMOTED_SHA:
        raise ValueError("Source optimizer or accepted policy fingerprint mismatch")
    repo = ["git", "-C", str(base.DEFAULT_TRAINER)]
    if subprocess.check_output(repo + ["rev-parse", "HEAD"], text=True).strip() != base.UPSTREAM:
        raise ValueError("Unexpected PPO checkout")
    subprocess.run(repo + ["diff", "--quiet", "HEAD", "--", "bgagent"], check=True)
    gate = base.require_release(True, base.DATA)
    sys.path.insert(0, str(base.S15 / ".venv/Lib/site-packages"))
    import taverngym
    if (taverngym.game_version() != "37.2.0.258741" or not taverngym.build_is_current(base.S15 / "alternative")
            or taverngym.build_info()["source_hash"] != gate["native_hash"]):
        raise ValueError("Training engine does not match conformance check")
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)
    policy = torch.load(PROMOTED, map_location="cpu", weights_only=True)
    if parent["iteration"] * PER_UPDATE != START or not policy_matches(parent, policy):
        raise ValueError("Published checkpoint and optimizer parent weights differ")
    parameters = optimizer_check(parent)
    rows = [base.read(HISTORY / "script" / f"update-{i:03}.json") for i in range(1, parent["iteration"] + 1)]
    if any(r["admitted"] != PER_UPDATE or r["injected_boards"] for r in rows):
        raise ValueError("Parent is not the expected simulator-only history")
    parent_counts = dict(collected=sum(r["observed_actions"] for r in rows), ppo=sum(r["admitted"] for r in rows),
                         games=sum(r["completed_episodes"] for r in rows), updates=parent["iteration"])
    cfg = replace(base.configure(HISTORY / "A1-transferred.pt", "script"), iterations=TARGET // PER_UPDATE)
    previous = parent["config"].copy()
    previous["iterations"] = cfg.iterations
    if (asdict(cfg) != previous or cfg.snapshot_seats or cfg.learner_seats != (0,) or
            cfg.lr != LR or cfg.lr_final != LR or cfg.library_path or cfg.exam_path):
        raise ValueError("Unexpected change to source training recipe")
    spec = dict(version=taverngym.game_version(), engine=gate["native_hash"], parent_checkpoint_sha256=PARENT_SHA,
                published_parent_sha256=PROMOTED_SHA, parent_counts=parent_counts, optimizer_tensors=parameters,
                trainer_commit=base.UPSTREAM, driver_sha256=base.digest(Path(__file__)),
                parent_recipe=base.digest(HISTORY / "protocol.json"), start=START, target=TARGET,
                milestone_decisions=list(MARKS), ppo_decisions_per_update=PER_UPDATE, cfg=asdict(cfg),
                seed_base=base.SEED, learner_seat=0, native_script_seats=list(range(1, 8)), replay_seats=[],
                reset="episode zero, all eight previous warbands empty; ordinary timewarp enabled",
                learning_rate="constant inherited from the accepted 3M checkpoint",
                accounting="collected learner actions from complete first episodes; PPO uses 10000 per update",
                scope="only 37.2 PPO decisions on the pure native-script branch count toward 310M")
    # Publish only portable recipe fields, keeping absolute runtime paths local.
    spec["cfg"]["init_from"] = "frozen-A1; full optimizer restored from script-3M"
    same_or_create(RUN / "protocol.json", spec)
    same_or_create(PUBLIC / "protocol.json", spec)
    if not (RUN / "latest.pt").exists():
        if any((RUN / "updates").glob("*.json")):
            raise ValueError("Missing continuation checkpoint in an existing run")
        tmp = RUN / "initializing.tmp"
        shutil.copyfile(PARENT, tmp)
        if base.digest(tmp) != PARENT_SHA:
            raise ValueError("Parent copy failed")
        tmp.replace(RUN / "latest.pt")
    return cfg, parent_counts


def checkpoint_mark(trainer):
    amount = trainer.it * PER_UPDATE
    if amount not in MARKS:
        return
    full = RUN / f"optimizer-{amount}.pt"
    policy = RUN / f"policy-{amount}.pt"
    if not full.exists():
        tmp = full.with_suffix(".tmp")
        shutil.copyfile(RUN / "latest.pt", tmp)
        tmp.replace(full)
    if not policy.exists():
        base.atomic_policy(policy, trainer.model, trainer.it)
    loaded = torch.load(full, weights_only=True, map_location="cpu")
    compact = torch.load(policy, weights_only=True, map_location="cpu")
    if loaded["iteration"] != trainer.it or not policy_matches(loaded, compact):
        raise ValueError("Stored milestone files do not match")
    same_or_create(PUBLIC / f"milestone-{amount}.json",
                   dict(ppo=amount, full_sha256=base.digest(full), policy_sha256=base.digest(policy)))


def train(stop):
    from datetime import datetime, timezone
    stamp = lambda: datetime.now(timezone.utc).isoformat()
    cfg, totals = bootstrap()
    from bgagent.ppo import Trainer
    trainer = Trainer(cfg, RUN)
    try:
        cp = torch.load(RUN / "latest.pt", map_location="cpu", weights_only=True)
        groups = optimizer_check(cp)
        if trainer.it != cp["iteration"] or trainer.it < START // PER_UPDATE:
            raise ValueError("Failed to restore the committed iteration")
        restored = trainer.opt.state_dict()
        if (restored["param_groups"] != cp["opt"]["param_groups"] or
                any(not torch.equal(s[k].cpu(), cp["opt"]["state"][p][k]) for p, s in restored["state"].items() for k in s) or
                any(not torch.equal(v.cpu(), cp["model"][k]) for k, v in trainer.model.state_dict().items())):
            raise ValueError("Restored model or optimizer differs from the serialized state")
        with (RUN / "resumes.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(dict(utc=stamp(), iteration=trainer.it, adam_updates=trainer.it*3,
                                         optimizer_states=groups, sha256=base.digest(RUN / "latest.pt"))) + "\n")
        checkpoint_mark(trainer)
        if trainer.it > stop // PER_UPDATE:
            raise ValueError("Requested stop precedes the committed checkpoint")
        log = RUN / "updates"
        log.mkdir(exist_ok=True)
        measured_seconds = 0
        for it in range(START // PER_UPDATE + 1, trainer.it + 1):
            row = base.read(log / f"{it:05}.json")
            if row["iteration"] != it or row["admitted"] != PER_UPDATE:
                raise ValueError("Missing committed decision ledger")
            totals["collected"] += row["observed_actions"]
            totals["ppo"] += row["admitted"]
            totals["games"] += row["completed_episodes"]
            measured_seconds += row["elapsed_s"]
        while trainer.it < stop // PER_UPDATE:
            if (RUN / "pause-after-update").exists():
                trainer.save()
                print("Stopped at operator-requested checkpoint", trainer.it, flush=True)
                return
            lr = trainer.lr_at(trainer.it)
            if lr != LR or any(g["lr"] != lr for g in trainer.opt.param_groups):
                raise ValueError("Learning-rate schedule or optimizer changed")
            row = base.update(trainer, cfg, None, True)
            if (row["injected_boards"] != 0 or row["dropped"] or row["rejected"] or row["skipped"]
                    or row["admitted"] != PER_UPDATE or row["finished_decisions"] != row["observed_actions"]):
                raise ValueError("Failed simulator-only update audit")
            trainer.it = row["iteration"]
            totals["collected"] += row["observed_actions"]
            totals["ppo"] += row["admitted"]
            totals["games"] += row["completed_episodes"]
            measured_seconds += row["elapsed_s"]
            write_json(log / f"{trainer.it:05}.json", row)
            if trainer.it % 10 == 0 or trainer.it * PER_UPDATE == stop:
                trainer.save()
                checkpoint_mark(trainer)
                speed = (totals["ppo"] - START) / measured_seconds
                progress = dict(utc=stamp(), iteration=trainer.it, patch_ppo=totals["ppo"],
                                patch_collected=totals["collected"], patch_games=totals["games"],
                                inherited_ppo=START, continuation_ppo=totals["ppo"]-START,
                                last_lr=lr, last_kl=row["kl"], last_clipfrac=row["clipfrac"],
                                target=TARGET, ppo_per_training_second=speed,
                                remaining_training_hours=(TARGET-totals["ppo"])/speed/3600,
                                latest_sha256=base.digest(RUN / "latest.pt"), replay_injections=0)
                write_json(PUBLIC / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    finally:
        trainer.metrics.close()
        if trainer.tb:
            trainer.tb.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=["script"])
    parser.add_argument("--through-decisions", required=True, type=int)
    args = parser.parse_args()
    if not START < args.through_decisions <= TARGET or args.through_decisions % PER_UPDATE:
        parser.error("Use an absolute 37.2 decision budget on a 10,000-decision boundary")
    RUN.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with run_lock(RUN):
        train(args.through_decisions)
