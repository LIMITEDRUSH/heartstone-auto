"""Train one random-initialized 37.2 stage-1 seed, resuming at complete PPO boundaries."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from train_stage_a import DEFAULT_TRAINER, UPSTREAM, run_lock, write_json

S15 = Path.home() / ".local/share/heartstone-37.2"
RUN = S15 / "runs/curriculum-stage1-2seed-v1"
SCRIPTS = Path(__file__).resolve().parent
PUBLIC = SCRIPTS.parent / "results/curriculum-37.2/stage1"
MILESTONES = (0, 10_000, 20_000, 300_000, 1_000_000, 3_000_000)
TRAIN_BASE = {19001: 400_000_000, 29003: 500_000_000}
sys.path.insert(0, str(S15 / ".venv/Lib/site-packages"))
sys.path.insert(0, str(DEFAULT_TRAINER))
import taverngym
from bgagent.ppo import Collector, TrainConfig, build_batch, linear_reward, ppo_update
from cold_start_rollouts import FirstEpisode
from curriculum37_rules import simple_rules
from curriculum37_model import action_filter, new_policy, policy_blob, require_engine


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect(model, config, device, start, quota):
    model.eval()
    games, n, cohorts = [], 0, 0
    while n < quota:
        # Each BatchEnv lane has its own native stream. Disjoint cohort start seeds
        # are separated by the full lane count, including across resume boundaries.
        seed = start + cohorts * config.n_games
        if seed + config.n_games >= start + 10_000:
            raise RuntimeError("Training cohort exceeded its reserved seed block")
        local = replace(config, seed=seed, decisions_per_iter=sys.maxsize)
        c = Collector(local, device)
        native = taverngym.BatchEnv(local.n_games, seed=seed, controlled=(0,),
                                    config=simple_rules(), threads=local.threads)
        rules = json.loads(native.save(0))["game"]["cfg"]
        rules.setdefault("experimental_mode", False)
        if any(rules.get(k) != v for k, v in simple_rules().items()) or tuple(native.controlled) != (0,):
            raise RuntimeError("Unexpected rules or controlled seats")
        c.env = FirstEpisode(native, local)
        c.obs = c.env.observe()
        c.filter = action_filter(model, native.n_slots)
        episodes, _ = c.collect(model)
        if (len(episodes) != local.n_games or c.env.active.any() or any(c.open)
                or c.dropped or c.rejected or c.n_forced or any(c.env.timewarp_games.values())):
            raise RuntimeError("Unexpected terminal, seasonal shop, forced or illegal action")
        for steps, place in episodes:
            if (not 1 <= place <= 8 or not np.isclose(steps[-1][6], linear_reward(place))
                    or any(step[6] != 0 for step in steps[:-1])):
                raise RuntimeError("Reward differs from one linear terminal placement target")
        if sum(len(steps) for steps, _ in episodes) != c.n_actions:
            raise RuntimeError("Decision count differs from complete trajectories")
        games.extend(episodes)
        n += c.n_actions
        cohorts += 1
    return games


def save_atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def publish(run, model, optimizer, state, identity):
    # latest is the commit point. Replaying publication after an interruption is safe.
    budget = state["ppo_decisions"]
    latest = run / "latest.pt"
    if budget in MILESTONES:
        saved = run / f"state-{budget}.pt"
        if not saved.exists():
            os.link(latest, saved)
        if not (run / f"policy-{budget}.pt").exists():
            save_atomic(run / f"policy-{budget}.pt", policy_blob(model, budget))
    if state["iteration"]:
        row = state["last_update"]
        (run / "updates").mkdir(exist_ok=True)
        write_json(run / "updates" / f'{state["iteration"]:05d}.json', row)
    payload = dict(**state, configuration_sha256=identity, seed=int(run.name.split("-")[1]),
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   device=torch.cuda.get_device_name(), optimizer_states=len(optimizer.state))
    if budget in MILESTONES:
        payload.update(policy_sha256=digest(run / f"policy-{budget}.pt"),
                       state_sha256=digest(run / f"state-{budget}.pt"))
        write_json(PUBLIC / f"{run.name}-{budget}.json", payload)
    write_json(run / "progress.json", payload)
    write_json(PUBLIC / f"{run.name}-progress.json", payload)


def train(args, run):
    require_engine()
    if not taverngym.build_is_current(S15 / "alternative"):
        raise RuntimeError("Native engine and source differ")
    revision = subprocess.check_output(["git", "-C", str(DEFAULT_TRAINER), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise RuntimeError("Unexpected community trainer revision")
    subprocess.run(["git", "-C", str(DEFAULT_TRAINER), "diff", "--quiet", "HEAD", "--", "bgagent"], check=True)
    device = torch.device("cuda")
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(0.78)
    set_seed(args.seed)
    cfg = TrainConfig(seed=args.seed, rules="simple", opponents="bots", learner_seats=(0,), snapshot_seats=(),
                      n_games=64, threads=6, decisions_per_iter=10_000, lr=0.00015, lr_final=0.00015,
                      minibatch=2500, micro_batch=80, epochs=1, torch_threads=3, gpu_mem_fraction=0.78)
    model = new_policy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=0.0)
    protocol = dict(stage=1, rules=simple_rules(), engine=taverngym.build_info()["source_hash"],
                    build=taverngym.game_version(), trainer=revision, config=asdict(cfg), network=asdict(model.cfg),
                    source={p: digest(SCRIPTS / p) for p in ("train_curriculum37.py", "curriculum37_model.py",
                            "curriculum37_rules.py", "paper_card_features.py", "cold_start_rollouts.py")},
                    native_catalog_sha256=hashlib.sha256(taverngym.catalog_json().encode()).hexdigest(),
                    sampling="all eight cold starts, seat 0 stochastic policy, seats 1–7 script; complete GAE then uniform without replacement",
                    supervised_rows=0, replay_opponents=0, seed_base=TRAIN_BASE[args.seed], initial_weights="random")
    identity = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    latest = run / "latest.pt"
    status = dict(iteration=0, ppo_decisions=0, collected_decisions=0, games=0, active_seconds=0.,
                  next_rollout_seed=TRAIN_BASE[args.seed], optimizer_steps=0, last_update=None)
    if latest.exists():
        loaded = torch.load(latest, map_location="cpu", weights_only=True)
        if loaded["identity"] != identity:
            raise ValueError("Resume configuration or sources differ from the checkpoint")
        model.load_state_dict(loaded["model"])
        optimizer.load_state_dict(loaded["optimizer"])
        status = loaded["status"]
        if (loaded["ppo_decisions"] != status["ppo_decisions"] or
                status["next_rollout_seed"] != TRAIN_BASE[args.seed] + 10_000 * status["iteration"] or
                (status["optimizer_steps"] and int(optimizer.state[model.card.projection]["step"]) != status["optimizer_steps"])):
            raise ValueError("Resume optimizer, sampler or decision counter mismatch")
        del loaded
    else:
        if list(run.glob("state-*.pt")):
            raise RuntimeError("Missing latest checkpoint in a populated run")
        write_json(run / "protocol.json", protocol)
        write_json(PUBLIC / f"{run.name}-protocol.json", protocol)
        save_atomic(latest, dict(**policy_blob(model, 0), status=status, optimizer=optimizer.state_dict(), identity=identity))
    publish(run, model, optimizer, status, identity)
    while status["ppo_decisions"] < args.through_decisions:
        t0 = time.monotonic()
        base = status["next_rollout_seed"]
        set_seed(base)
        boundary = min(b for b in MILESTONES if b > status["ppo_decisions"])
        quota = min(cfg.decisions_per_iter, boundary - status["ppo_decisions"],
                    args.through_decisions - status["ppo_decisions"])
        episodes = collect(model, cfg, device, base, quota)
        batch = build_batch(episodes, cfg.gamma, cfg.lam)
        raw = len(batch["act"])
        if not np.all(batch["mask"][np.arange(raw), batch["act"]]) or not np.all(batch["train_pi"] == 1):
            raise RuntimeError("Illegal or forced action found in the rollout")
        games = len(episodes)
        ranks = np.bincount([place for _, place in episodes], minlength=9)[1:].tolist()
        del episodes
        ix = np.random.default_rng(base).choice(raw, quota, replace=False)
        batch = {k: v[ix] for k, v in batch.items()}
        model.train()
        old_projection = model.card.projection.detach().clone()
        sample_s = time.monotonic() - t0
        metrics = ppo_update(model, optimizer, batch, cfg, device)
        delta = float((model.card.projection.detach() - old_projection).abs().max())
        if not all(np.isfinite(v) for v in metrics.values()) or not np.isfinite(delta) or delta == 0 or metrics["skipped"] or not metrics["updates"]:
            raise RuntimeError(f"Invalid PPO update or card projection delta {metrics} {delta}")
        used = min(quota, metrics["updates"] * cfg.minibatch)
        sec = time.monotonic() - t0
        status = dict(iteration=status["iteration"] + 1, ppo_decisions=status["ppo_decisions"] + used,
                      collected_decisions=status["collected_decisions"] + raw, games=status["games"] + games,
                      active_seconds=status["active_seconds"] + sec, next_rollout_seed=base + 10_000,
                      optimizer_steps=status["optimizer_steps"] + metrics["updates"],
                      last_update=dict(seed=base, games=games, collected=raw, used=used, rank_counts=ranks,
                                       ppo=metrics, sample_seconds=sample_s, total_seconds=sec,
                                       projection_max_change=delta, rejected=0, forced=0))
        save_atomic(latest, dict(**policy_blob(model, status["ppo_decisions"]), status=status,
                                 optimizer=optimizer.state_dict(), identity=identity))
        publish(run, model, optimizer, status, identity)
        print(json.dumps(status), flush=True)
        if (RUN / "pause-after-update").exists():
            raise SystemExit("Paused at a recoverable update")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, choices=TRAIN_BASE, type=int)
    parser.add_argument("--through-decisions", required=True, choices=MILESTONES, type=int)
    args = parser.parse_args()
    run = RUN / f"seed-{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with run_lock(run):
        train(args, run)


if __name__ == "__main__":
    main()
