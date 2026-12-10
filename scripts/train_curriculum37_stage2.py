"""Continue independently accepted Stage 1 weights on fresh, full-rule 37.2 lobbies."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import orjson
import torch

import evaluate_curriculum37_stage1 as exam
import train_curriculum37 as stage1
from cold_start_rollouts import FirstEpisode, season_collector
from curriculum37_model import load_policy
from curriculum37_rules import full_rules, simple_rules
from train_stage_a import DEFAULT_TRAINER, UPSTREAM, run_lock, write_json


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
RUN = stage1.S15 / "runs/curriculum-stage2-cold-v1"
PUBLIC = ROOT / "results/curriculum-37.2/stage2"
MILESTONES = (0, 300_000, 1_000_000, 3_000_000)
PARENT_BUDGETS = (1_000_000, 3_000_000)
SEED_BASES = {19001: 600_000_000, 29003: 700_000_000}
NATIVE = "6c2afe6701810e7c"
BUILD = "37.2.0.258741"
COLD_SCOPE = "fresh_batch_episode_zero_all_eight_empty"
PARENT_SOURCES = ("train_curriculum37.py", "curriculum37_model.py", "curriculum37_rules.py",
                  "paper_card_features.py", "cold_start_rollouts.py")


def hash_json(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def get_json(path):
    return json.loads(path.read_bytes())


def expect_sha(path, expected):
    if not path.is_file() or not isinstance(expected, str) or stage1.digest(path) != expected:
        raise ValueError(f"Missing or altered frozen file: {path}")


def report_path(folder, phase, seed, budget):
    return folder / phase / f"seed-{seed}-budget-{budget}.json"


def verify_stage1_report(folder, phase, seed, budget, expected_sha, policy_sha):
    path = report_path(folder, phase, seed, budget)
    expect_sha(path, expected_sha)
    report = get_json(path)
    identity = report["identity"]
    cohort = "extension" if budget == 3_000_000 else "initial"
    expected_seed = (exam.CONFIRMATION_SEEDS[budget][seed] if phase == "confirmation"
                     else exam.VALIDATION_SEEDS[cohort])
    if ((report["phase"], report["train_seed"], report["budget"], report["policy_sha256"])
            != (phase, seed, budget, policy_sha) or report["qualifies"] is not True
            or identity["seed"] != expected_seed or identity["games"] != exam.GAMES[phase]
            or identity["native_sha"] != NATIVE or identity["version"] != BUILD
            or identity["seats"] != [0]
            or any(identity["effective_rules"].get(k) != v for k, v in simple_rules().items())
            or set(report["vs"]) != set(exam.REFERENCES)
            or set(report["summary"]) != {*exam.REFERENCES, "policy"}):
        raise ValueError(f"Stage 1 {phase} did not qualify: seed {seed}")
    for result in report["vs"].values():
        lo, hi = result["ci95"]
        if not np.isfinite([lo, hi]).all() or not lo <= hi < 0:
            raise ValueError(f"The {phase} paired interval failed: seed {seed}")
    if any(row["rejected"] != 0 or row["outside_mask"] != 0 for row in report["summary"].values()):
        raise ValueError(f"The {phase} action gate failed: seed {seed}")
    for key, filename in (("rules_file_sha256", "curriculum37_rules.py"),
                          ("evaluator_sha256", "evaluate_curriculum37_stage1.py"),
                          ("model_code_sha256", "curriculum37_model.py")):
        expect_sha(SCRIPTS / filename, identity[key])
    raw = folder / phase / (f"seed-{seed}/{budget}" if phase == "confirmation" else cohort)
    for label, sha in report["raw_sha256"].items():
        basename = f"policy-seed-{seed}-{budget}" if label == "policy" else label
        if label not in report["summary"]:
            raise ValueError("Unexpected receipt raw data label")
        expect_sha(raw / f"{basename}.games.jsonl.gz", sha)
    if set(report["raw_sha256"]) != set(report["summary"]):
        raise ValueError("The Stage 1 report is missing raw replay hashes")
    return identity["effective_rules"]


def accepted_parents(budget, folder=stage1.PUBLIC, run=stage1.RUN):
    accepted_path = folder / f"acceptance-{budget}.json"
    if not accepted_path.is_file():
        raise ValueError(f"Stage 1 independent acceptance is absent: {accepted_path}")
    acceptance = get_json(accepted_path)
    seeds = {str(seed) for seed in SEED_BASES}
    if (acceptance["budget"] != budget or acceptance["passed"] is not True
            or set(acceptance["per_seed"]) != seeds
            or any(row["passed"] is not True for row in acceptance["per_seed"].values())):
        raise ValueError("Stage 1 promotion requires acceptance for both training seeds")
    selected_path = folder / f"selection-{budget}.json"
    expect_sha(selected_path, acceptance["selection_sha256"])
    selected = get_json(selected_path)
    if (selected["outcome"] != "nominate" or selected["budget"] != budget
            or set(selected["policy_sha256"]) != seeds or set(selected["validation_sha256"]) != seeds):
        raise ValueError("Stage 1 checkpoint was not uniquely nominated from both validation seeds")
    extension = None
    if budget == 3_000_000:
        early = folder / "selection-1000000.json"
        if get_json(early)["outcome"] != "extend_to_3m":
            raise ValueError("The required Stage 1 extension decision did not occur")
        extension = stage1.digest(early)

    parents = {}
    for seed in SEED_BASES:
        key = str(seed)
        model_sha = selected["policy_sha256"][key]
        validation_rules = verify_stage1_report(folder, "validation", seed, budget,
                                                selected["validation_sha256"][key], model_sha)
        confirmation_rules = verify_stage1_report(folder, "confirmation", seed, budget,
                                                  acceptance["per_seed"][key]["report_sha256"], model_sha)
        if validation_rules != confirmation_rules:
            raise ValueError(f"Stage 1 rules changed between validation and confirmation: seed {seed}")
        model_folder = run / f"seed-{seed}"
        policy_path = model_folder / f"policy-{budget}.pt"
        expect_sha(policy_path, model_sha)
        protocol_path = model_folder / "protocol.json"
        protocol = get_json(protocol_path)
        meta = get_json(folder / f"seed-{seed}-{budget}.json")
        if ((meta["seed"], meta["ppo_decisions"], meta["policy_sha256"], meta["configuration_sha256"])
                != (seed, budget, model_sha, hash_json(protocol))
                or protocol["stage"] != 1 or protocol["rules"] != simple_rules()
                or protocol["engine"] != NATIVE or protocol["build"] != BUILD or protocol["trainer"] != UPSTREAM
                or set(protocol["source"]) != set(PARENT_SOURCES)):
            raise ValueError(f"Stage 1 checkpoint provenance disagrees: seed {seed}")
        expect_sha(model_folder / f"state-{budget}.pt", meta["state_sha256"])
        for name, sha in protocol["source"].items():
            expect_sha(SCRIPTS / name, sha)
        parents[seed] = dict(path=policy_path, sha=model_sha, protocol=protocol,
                             protocol_sha256=stage1.digest(protocol_path))
    evidence = dict(acceptance_sha256=stage1.digest(accepted_path),
                    selection_sha256=acceptance["selection_sha256"],
                    extension_decision_sha256=extension,
                    validation_sha256=selected["validation_sha256"],
                    confirmation_sha256={k: row["report_sha256"] for k, row in acceptance["per_seed"].items()},
                    policy_sha256=selected["policy_sha256"])
    return parents, evidence


def cold_evidence():
    stage1.require_engine()
    native = stage1.taverngym
    if not native.build_is_current(stage1.S15 / "alternative"):
        raise RuntimeError("Native engine and source differ")
    trainer = subprocess.check_output(["git", "-C", str(DEFAULT_TRAINER), "rev-parse", "HEAD"], text=True).strip()
    if trainer != UPSTREAM:
        raise RuntimeError("Unexpected community trainer revision")
    subprocess.run(["git", "-C", str(DEFAULT_TRAINER), "diff", "--quiet", "HEAD", "--", "bgagent"], check=True)

    output = ROOT / "results/diagnosis-37.2/cold-start"
    parity_path = output / "parity.json"
    pinned = get_json(output / "training-code.json")["files"]
    expect_sha(parity_path, pinned[parity_path.relative_to(ROOT).as_posix()])
    proof = get_json(parity_path)
    for name, sha in proof["code_sha256"].items():
        expect_sha(SCRIPTS / name, sha)
    rules = full_rules()
    audit_path = stage1.PUBLIC / "rules-audit.json"
    audit = get_json(audit_path)
    release_path = ROOT / "results/patch-37.2/dec02-training-gate.json"
    release = get_json(release_path)
    gate = release["acceptance"]
    visits = audit["full"]["timewarp_seat_turns"]
    single = audit["single_control"]["full"]
    if (release["native_hash"] != NATIVE or gate["errors"]
            or gate["training_gate"] != proof["full_training_gate"] or gate["unresolved_offer_ids"] != ["BG34_Treasure_902"]
            or proof["status"] != "PASS" or proof["native_hash"] != NATIVE or proof["client_version"] != BUILD
            or proof["restriction"] != COLD_SCOPE or proof["rules"] != rules
            or not proof["positive_control"]["on"]["offered_in"] or proof["positive_control"]["off"]["offered_in"]
            or audit["native_source_hash"] != NATIVE or audit["full_rules"] != rules
            or audit["identical_cold_native_traces"] is not True
            or audit["full"]["cold_episode_zero_previous_empty_all_snapshots"] is not True
            or any(visits.get(str(n), 0) <= 0 for n in (6, 9))
            or single["controlled"] != [0] or single["rejected"] or single["games"] <= 0):
        raise ValueError("Full-rule fresh-episode gate or Timewarp evidence is missing")
    expect_sha(SCRIPTS / "curriculum37_rules.py", audit["rules_sha256"])
    env = native.BatchEnv(1, seed=0, controlled=(0,), config=rules, threads=1)
    snapshot = orjson.loads(env.save(0))
    resolved = snapshot["game"]["cfg"]
    cfg_sha = hashlib.sha256(orjson.dumps(resolved, option=orjson.OPT_SORT_KEYS)).hexdigest()
    if (cfg_sha != proof["realized_rules_sha256"] or not resolved["timewarp_enabled"]
            or resolved["timewarp_turns"] != [6, 9] or snapshot["index"] != 0
            or len(snapshot["game"]["players"]) != 8
            or any(p["previous_warband"] or p["sees_all_boards"] for p in snapshot["game"]["players"])):
        raise ValueError("The installed full-rule initial state differs from the cold proof")
    return dict(parity_sha256=stage1.digest(parity_path), timewarp_audit_sha256=stage1.digest(audit_path),
                release_gate_sha256=stage1.digest(release_path), audited_single_control_rejections=single["rejected"],
                audited_all_seat_rejections=audit["full"]["engine_rejections"],
                effective_rules_sha256=cfg_sha, audited_timewarp_counts={str(n): visits[str(n)] for n in (6, 9)},
                scope=COLD_SCOPE, unrestricted_gate=proof["full_training_gate"])


def config_from_parent(parent, seed):
    source = parent["protocol"]
    cfg = stage1.TrainConfig(**source["config"])
    if (tuple(cfg.learner_seats) != (0,) or cfg.snapshot_seats or cfg.placement_utility
            or cfg.opponents != "bots" or cfg.rules != "simple" or cfg.seed != seed
            or cfg.move_cost != 0 or cfg.level_curve or cfg.anchor_coef != 0
            or cfg.lr_final != cfg.lr or cfg.epochs != 1 or cfg.decisions_per_iter % cfg.minibatch):
        raise ValueError("Stage 1 recipe is incompatible with the fixed Stage 2 contrast")
    return replace(cfg, rules="full", learner_seats=(0,), snapshot_seats=())


def collect(model, cfg, device, start, quota):
    model.eval()
    episodes = []
    actions = cohorts = 0
    visits = {6: 0, 9: 0}
    while actions < quota:
        seed = start + cohorts * cfg.n_games
        if seed + cfg.n_games > start + 10_000:
            raise RuntimeError("The rollout exhausted its disjoint seed block")
        local = replace(cfg, seed=seed, decisions_per_iter=sys.maxsize)
        c = season_collector(local, device)
        if tuple(c.env.controlled) != (0,):
            raise RuntimeError("Only the learner may be controlled under the Stage 2 evidence")
        c.env = FirstEpisode(c.env, local)
        c.obs = c.env.observe()
        c.filter = stage1.action_filter(model, c.env.n_slots)
        games, _ = c.collect(model)
        if (len(games) != local.n_games or c.env.active.any() or any(c.open)
                or c.dropped or c.rejected or c.n_forced or sum(len(steps) for steps, _ in games) != c.n_actions):
            raise RuntimeError("Expected every fresh episode once with no rejected, dropped or forced actions")
        for steps, place in games:
            if (not 1 <= place <= 8 or not np.isclose(steps[-1][6], stage1.linear_reward(place))
                    or any(step[6] != 0 for step in steps[:-1])):
                raise RuntimeError("Reward differs from one linear terminal placement target")
        episodes.extend(games)
        actions += c.n_actions
        cohorts += 1
        for turn in visits:
            visits[turn] += len(c.env.timewarp_games[turn])
    return episodes, dict(cold_cohorts=cohorts, verified_empty_players=8 * len(episodes),
                          learner_timewarp_games={str(turn): n for turn, n in visits.items()})


def adamw(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=0.0)


def update(model, optimizer, cfg, device, budget, rollout_seed):
    started = time.monotonic()
    stage1.set_seed(rollout_seed)
    episodes, coverage = collect(model, cfg, device, rollout_seed, budget)
    batch = stage1.build_batch(episodes, cfg.gamma, cfg.lam)
    raw = len(batch["act"])
    if not np.all(batch["mask"][np.arange(raw), batch["act"]]) or not np.all(batch["train_pi"] == 1):
        raise RuntimeError("Illegal or forced action found in the rollout")
    rank_counts = np.bincount([place for _, place in episodes], minlength=9)[1:].tolist()
    count = len(episodes)
    del episodes
    ix = np.random.default_rng(rollout_seed).choice(raw, budget, replace=False)
    batch = {label: field[ix] for label, field in batch.items()}
    model.train()
    prior = model.card.projection.detach().clone()
    sample_seconds = time.monotonic() - started
    metrics = stage1.ppo_update(model, optimizer, batch, cfg, device)
    delta = float((model.card.projection.detach() - prior).abs().max())
    if not all(np.isfinite(v) for v in metrics.values()) or not np.isfinite(delta) or delta == 0:
        raise RuntimeError(f"Invalid PPO metrics or unchanged projection: {metrics}")
    if metrics["skipped"] or not metrics["updates"]:
        raise RuntimeError(f"No complete PPO update: {metrics}")
    return dict(seed=rollout_seed, games=count, collected=raw,
                used=min(budget, metrics["updates"] * cfg.minibatch), rank_counts=rank_counts,
                ppo=metrics, sample_seconds=sample_seconds, total_seconds=time.monotonic() - started,
                projection_max_change=delta, rejected=0, forced=0, **coverage)


def checkpoint(run, model, optimizer, status, protocol, identity):
    stage1.save_atomic(run / "latest.pt", dict(**stage1.policy_blob(model, status["ppo_decisions"]),
                       status=status, optimizer=optimizer.state_dict(), identity=identity,
                       parent_policy_sha256=protocol["parent_policy_sha256"]))


def publish(run, output, model, optimizer, status, protocol, identity):
    budget = status["ppo_decisions"]
    summary = dict(**status, configuration_sha256=identity, seed=protocol["config"]["seed"],
                   parent_budget=protocol["parent_budget"], parent_policy_sha256=protocol["parent_policy_sha256"],
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   device=str(model.card.projection.device), optimizer_states=len(optimizer.state))
    if budget in MILESTONES:
        state = run / f"state-{budget}.pt"
        policy = run / f"policy-{budget}.pt"
        if not state.exists():
            os.link(run / "latest.pt", state)
        if not policy.exists():
            stage1.save_atomic(policy, stage1.policy_blob(model, budget))
        summary.update(policy_sha256=stage1.digest(policy), state_sha256=stage1.digest(state))
        write_json(output / f"{run.name}-{budget}.json", summary)
    if status["iteration"]:
        (run / "updates").mkdir(exist_ok=True)
        write_json(run / "updates" / f'{status["iteration"]:05d}.json', status["last_update"])
    write_json(run / "progress.json", summary)
    write_json(output / f"{run.name}-progress.json", summary)


def restore(run, model, optimizer, protocol, identity):
    path = run / "latest.pt"
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    status = loaded["status"]
    if (loaded["identity"] != identity or loaded["parent_policy_sha256"] != protocol["parent_policy_sha256"]
            or loaded["ppo_decisions"] != status["ppo_decisions"]
            or status["next_rollout_seed"] != protocol["seed_base"] + 10_000 * status["iteration"]
            or get_json(run / "protocol.json") != json.loads(json.dumps(protocol))):
        raise ValueError("Resume parent, recipe, sampler, or decision counter mismatch")
    model.load_state_dict(loaded["model"])
    optimizer.load_state_dict(loaded["optimizer"])
    if (status["optimizer_steps"] and int(optimizer.state[model.card.projection]["step"]) != status["optimizer_steps"]
            or not status["optimizer_steps"] and optimizer.state):
        raise ValueError("Optimizer state did not match the Stage 2 update counter")
    return status


def train(args, run, parent, evidence, cold):
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(0.78)
    device = torch.device("cuda")
    stage1.set_seed(args.seed)
    cfg = config_from_parent(parent, args.seed)
    expect_sha(parent["path"], parent["sha"])
    model = load_policy(parent["path"], device)
    if (asdict(model.cfg) != parent["protocol"]["network"]
            or hashlib.sha256(stage1.taverngym.catalog_json().encode()).hexdigest()
            != parent["protocol"]["native_catalog_sha256"]):
        raise ValueError("Parent network or catalog disagrees with the active engine")
    optimizer = adamw(model, cfg)
    protocol = dict(stage=2, build=BUILD, engine=NATIVE, trainer=UPSTREAM, rules=full_rules(), cold_gate=cold,
                    parent_budget=args.parent_budget, parent_policy_sha256=parent["sha"], parent_acceptance=evidence,
                    parent_protocol_sha256=parent["protocol_sha256"], config=asdict(cfg), network=asdict(model.cfg),
                    seed_base=SEED_BASES[args.seed], optimizer="fresh AdamW, then restore only Stage 2 states",
                    sampling="all eight cold starts, seat 0 stochastic policy, seats 1–7 script; complete GAE then uniform without replacement",
                    source={name: stage1.digest(SCRIPTS / name) for name in (*PARENT_SOURCES, Path(__file__).name)})
    identity = hash_json(protocol)
    latest = run / "latest.pt"
    if latest.exists():
        status = restore(run, model, optimizer, protocol, identity)
    else:
        if any(run.glob("state-*.pt")) or any(run.glob("policy-*.pt")):
            raise ValueError("Missing latest checkpoint in a populated Stage 2 run")
        status = dict(iteration=0, ppo_decisions=0, collected_decisions=0, games=0, active_seconds=0.,
                      next_rollout_seed=protocol["seed_base"], optimizer_steps=0, last_update=None)
        write_json(run / "protocol.json", protocol)
        write_json(PUBLIC / f"{run.name}-protocol.json", protocol)
        checkpoint(run, model, optimizer, status, protocol, identity)
    publish(run, PUBLIC, model, optimizer, status, protocol, identity)
    while status["ppo_decisions"] < args.through_decisions:
        if (RUN / "pause-after-update").exists():
            raise SystemExit("Paused at a recoverable update")
        current = status["ppo_decisions"]
        next_stop = min(b for b in MILESTONES if b > current)
        quota = min(cfg.decisions_per_iter, next_stop - current, args.through_decisions - current)
        row = update(model, optimizer, cfg, device, quota, status["next_rollout_seed"])
        status = dict(iteration=status["iteration"] + 1, ppo_decisions=current + row["used"],
                      collected_decisions=status["collected_decisions"] + row["collected"], games=status["games"] + row["games"],
                      active_seconds=status["active_seconds"] + row["total_seconds"], next_rollout_seed=row["seed"] + 10_000,
                      optimizer_steps=status["optimizer_steps"] + row["ppo"]["updates"], last_update=row)
        checkpoint(run, model, optimizer, status, protocol, identity)
        publish(run, PUBLIC, model, optimizer, status, protocol, identity)
        print(json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, choices=SEED_BASES, type=int)
    parser.add_argument("--parent-budget", required=True, choices=PARENT_BUDGETS, type=int)
    parser.add_argument("--through-decisions", type=int, choices=MILESTONES[1:])
    parser.add_argument("--check-only", action="store_true", help="Verify frozen parent and engine evidence on CPU")
    args = parser.parse_args()
    if not args.check_only and args.through_decisions is None:
        parser.error("Specify a positive Stage 2 target or --check-only")
    try:
        parents, evidence = accepted_parents(args.parent_budget)
        cold = cold_evidence()
        for seed, parent in parents.items():
            config_from_parent(parent, seed)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.check_only:
        print(json.dumps(dict(parent_policies=evidence["policy_sha256"], cold_gate=cold), indent=2))
        return
    run = RUN / f"seed-{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with run_lock(run):
        train(args, run, parents[args.seed], evidence, cold)


if __name__ == "__main__":
    main()
