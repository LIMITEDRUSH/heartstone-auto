"""Matched-budget A1 PPO against native bots or a mix of bots and replay boards.

Use the Stage A Python with Torch. The cold commands require independent twin-engine parity.
The 37.2 training command runs the live-alignment gate before importing its trainer.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from train_stage_a import DEFAULT_TRAINER, UPSTREAM, run_lock, weights_hash, write_json


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path.home() / ".local/share/heartstone-stage-a"
S15 = Path.home() / ".local/share/heartstone-37.2"
DATA = ROOT / "results/diagnosis-37.2/opponents"
PATCH = ROOT / "results/patch-37.2"
FROZEN = PATCH / "transfer/exam-boards.json"
A1 = ROOT / "results/stage-a/policy.pt"
A1_SHA = "7f5bb7fd1c1a5e8a34a6886ec08bd2b8fa4b22ed5c20f0001f5ff1895e5ad2f9"
SEED, VALID_SEED, FINAL_SEED = 121_000_000, 131_000_000, 132_000_000
QUOTA = 10_000
MILESTONES = (1_000_000, 3_000_000)
ARMS = {"script": (), "mixed": (2, 4, 6)}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_banks(directory):
    """Match frozen releases to the provenance audit and enforce whole-game isolation."""
    proof = read(directory / "provenance.json")
    if (proof.get("complete_frozen_sources") is not True or proof.get("build") != 258741 or
            not proof.get("frozen_game_ids") or proof.get("frozen_sha256") != digest(FROZEN) or
            proof.get("recovered_frozen_boards") != len(read(FROZEN)["rows"])):
        raise ValueError("Missing or stale whole-game provenance for the frozen exam")
    reserved = set(proof["frozen_game_ids"])
    sizes = {}
    for role in ("train", "validation"):
        path = directory / f"{role}.json"
        if digest(path) != proof.get(f"{role}_sha256"):
            raise ValueError(f"Unverified {role} split")
        data = read(path)
        ids = set(data["source_games"])
        if (data["role"] != role or data["build"] != 258741 or not ids or
                ids != {r["game"] for r in data["rows"]} or len(ids) != len(data["source_games"]) or
                any(not isinstance(k, str) or not k for k in ids) or reserved & ids):
            raise ValueError(f"Wrong build, role, group membership or overlapping games in {role}")
        reserved.update(ids)
        sizes[role] = {"games": len(ids), "boards": len(data["rows"])}
    return sizes


def require_release(cold, directory):
    """A previous PASS cannot authorize a changed engine or changed evidence."""
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "gate.json"
        code = subprocess.run([str(S15 / ".venv/Scripts/python.exe"), "-X", "utf8",
                               str(ROOT / "scripts/check_season15.py"), str(S15 / "alternative"),
                               str(S15 / "inputs"), "--episodes", "128", "--require-training-ready",
                               "--output", str(out)]).returncode
        if code and not (cold and code == 2):
            raise SystemExit(code)
        gate = read(out)
    tests = read(PATCH / "test-summary.json")
    if (gate["errors"] or
            tests["game_version"] != gate["build"] or not tests["clean_checkout_matches_installed_extension"]
            or tests["native_source_hash"] != gate["native_hash"] or
            any(tests[k]["failed"] or tests[k]["passed"] <= 0 for k in ("rust", "python"))):
        raise ValueError("Native conformance or same-build regression suite has not passed")
    if cold:
        proof = read(ROOT / "results/diagnosis-37.2/cold-start/parity.json")
        if (gate["training_gate"] not in ("HOLD", "PASS") or
                set(gate["unresolved_offer_ids"]) - {"BG34_Treasure_902"} or
                proof.get("status") != "PASS" or
                proof.get("full_training_gate") != gate["training_gate"] or
                proof.get("restriction") != "fresh_batch_episode_zero_all_eight_empty" or
                proof.get("native_hash") != gate["native_hash"] or
                not proof.get("alternative_native_hash") or
                proof["alternative_native_hash"] == gate["native_hash"] or
                proof.get("train_bank_sha256") != digest(directory / "train.json") or
                proof.get("rules") != {"turn_action_caps": [50], "timewarp_enabled": True} or
                set(proof.get("arms", {})) != set(ARMS)):
            raise ValueError("Missing current independent parity for the cold-only training task")
        control = proof["positive_control"]
        if not control["on"]["offered_in"] or control["off"]["offered_in"]:
            raise ValueError("Cold contrast lacks a working positive control")
        for arm, seats in ARMS.items():
            audit = proof["arms"][arm]
            if (audit["replay_seats"] != list(seats) or audit["games"] != len(audit["placements"])
                    or not audit["observed_timewarp_seat_turns"]):
                raise ValueError(f"Parity report did not exercise the declared {arm} experiment")
        for name, expected in proof["code_sha256"].items():
            if digest(ROOT / "scripts" / name) != expected:
                raise ValueError(f"Cold parity source changed: {name}")
    elif gate["training_gate"] != "PASS" or gate["unresolved_offer_ids"]:
        raise SystemExit(2)
    return gate


def middle_boards(bank):
    # Empirical central half by the existing replay strength measure, within each turn.
    # Round outward so small strata always have a representative.
    middle = {}
    for turn, entries in bank.items():
        values = sorted(entries, key=lambda e: e["strength"])
        middle[turn] = values[len(values) // 4:math.ceil(0.75 * len(values))]
    return middle


def init_data(pilot, directory, run, gate):
    if pilot:
        import taverngym
        from optimize_recorded_boards import INDEX, prepare_data
        if taverngym.game_version() != "36.6.3.253932":
            raise ValueError("The pilot is restricted to the paper simulator")
        prep = run / "pilot-data"
        prep.mkdir(exist_ok=True)
        banks = prepare_data(prep)
        parent = run / "A1-original.pt"
        if not parent.exists():
            temp = parent.with_suffix(".pt.tmp")
            shutil.copyfile(A1, temp)
            temp.replace(parent)
        if digest(parent) != A1_SHA:
            raise ValueError("Cached paper A1 differs from the published model")
        return parent, banks["train"], {"old_pilot_index": digest(INDEX)}

    from evaluate_season15_transfer import card_mapping, recorded_exam, transfer
    old = json.loads(subprocess.check_output([
        sys.executable, "-X", "utf8", "-c",
        "import taverngym as t; assert t.game_version()=='36.6.3.253932'; print(t.catalog_json())"]))
    sys.path.insert(0, str(S15 / ".venv/Lib/site-packages"))
    import taverngym
    if (taverngym.game_version() != "37.2.0.258741" or
            taverngym.build_info()["source_hash"] != gate["native_hash"] or
            not taverngym.build_is_current(S15 / "alternative")):
        raise ValueError("Loaded engine differs from the verified gate")
    catalog = json.loads(taverngym.catalog_json())
    mapping, _ = card_mapping(old, catalog)
    model = transfer(A1, mapping)
    parent = run / "A1-transferred.pt"
    if parent.exists():
        from optimize_recorded_boards import load_model
        if weights_hash(load_model(parent)) != weights_hash(model):
            raise ValueError("Cached transfer differs from the reproducible A1 transfer")
    else:
        atomic_policy(parent, model, 0)
    bank, train_info = recorded_exam(directory / "train.json", catalog)
    if train_info["rejected"]:
        raise ValueError(f"Unusable training rows: {train_info}")
    return parent, bank, {name: digest(directory / (name + ".json"))
                          for name in ("train", "validation", "provenance")}


def atomic_policy(path, model, iteration):
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg),
                "iteration": iteration}, tmp)
    tmp.replace(path)


def configure(parent, arm):
    from bgagent.ppo import TrainConfig
    training = ROOT / "results/stage-a/training"
    cfg = TrainConfig(**read(training / "stage_a.json")["config"])
    last = json.loads((training / "metrics.jsonl").read_bytes().splitlines()[-1])
    # Hold the actual final A1 rate fixed across both arms.
    return replace(cfg, seed=SEED, init_from=str(parent), opponents="hybrid", learner_seats=(0,),
                   snapshot_seats=ARMS[arm], n_games=32, threads=6, decisions_per_iter=QUOTA,
                   lr=last["lr"], lr_final=last["lr"], iterations=MILESTONES[-1] // QUOTA)


def collect_native(model, cfg, device, bank, rollout_seed):
    import taverngym
    from bgagent.ppo import Collector
    from cold_start_rollouts import season_collector
    from optimize_recorded_boards import RecordedSeats
    # Start fresh lanes every update. The resumed run therefore sees the same next
    # RNG streams and cannot inherit an unfinished episode from a different policy.
    factory = season_collector if taverngym.game_version().startswith("37.2.") else Collector
    c = factory(replace(cfg, seed=rollout_seed), device)
    ctrl = {0, *cfg.snapshot_seats}
    if (c.env.n_slots != cfg.n_games * len(ctrl) or
            any(c.env.slot(i)[1] not in ctrl or bool(c.learner[i]) != (c.env.slot(i)[1] == 0)
                for i in range(c.env.n_slots))):
        raise RuntimeError("Unexpected native control/learner seat assignment")
    if cfg.snapshot_seats:
        c.library_seats = RecordedSeats(c.env, cfg.snapshot_seats, bank, rollout_seed)
    trajs, _ = c.collect(model)
    injections = sum(len(rows) for rows in c.library_seats.given.values()) if c.library_seats else 0
    return trajs, dict(injected_boards=injections, observed_actions=c.n_actions,
                       rejected=c.rejected, dropped=c.dropped)


def update(trainer, cfg, bank, cold):
    from bgagent.ppo import build_batch, ppo_update
    from cold_start_rollouts import collect_cold
    iteration = trainer.it + 1
    rollout_seed = SEED + 10_000 * (iteration - 1)
    torch.manual_seed(rollout_seed)
    random.seed(rollout_seed)
    np.random.seed(rollout_seed)
    begin = time.perf_counter()
    trainer.model.eval()
    if cold:
        trajs, counts = collect_cold(trainer.model, cfg, trainer.device, bank, rollout_seed, QUOTA)
    else:
        trajs, counts = collect_native(trainer.model, cfg, trainer.device, bank, rollout_seed)
    batch = build_batch(trajs, cfg.gamma, cfg.lam)
    available = len(batch["act"])
    # Preserve full-episode GAE targets. Uniformly sample the same exact PPO
    # decision budget after the final simultaneous completions have been collected.
    rng = np.random.default_rng(rollout_seed + 1)
    ix = np.sort(rng.choice(available, QUOTA, replace=False))
    batch = {k: v[ix] for k, v in batch.items()}
    if not np.all(batch["train_pi"] == 1):
        raise ValueError("Experiment unexpectedly forced actions")
    sampled = time.perf_counter()
    trainer.model.train()
    up = ppo_update(trainer.model, trainer.opt, batch, cfg, trainer.device)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    if (up["skipped"] or up["updates"] != math.ceil(QUOTA / cfg.minibatch) * cfg.epochs
            or not all(math.isfinite(x) for x in up.values())):
        raise RuntimeError(f"Incomplete PPO update; previous checkpoint remains usable: {up}")
    if bool(counts["injected_boards"]) != bool(cfg.snapshot_seats):
        raise RuntimeError("Replay seat corrections differ from the declared arm")
    return dict(iteration=iteration, seed=rollout_seed, admitted=QUOTA, finished_decisions=available,
                completed_episodes=len(trajs), **counts, rollout_and_gae_s=sampled-begin,
                update_s=elapsed-(sampled-begin), elapsed_s=elapsed, lr=cfg.lr, **up)


def train_arm(run, parent, arm, bank, steps, pilot, cold):
    from bgagent.ppo import Trainer
    path = run / arm
    cfg = configure(parent, arm)
    trainer = Trainer(cfg, path)
    try:
        if trainer.it == 0:
            from optimize_recorded_boards import load_model
            if weights_hash(trainer.model) != weights_hash(load_model(parent)):
                raise ValueError("Initial policy differs from the A1 starting weights")
        # Metrics first, then the atomic model+optimizer commit. A crash between
        # them replays the update and atomically replaces its provisional metrics.
        for i in range(trainer.it, steps + 1):
            if i and (pilot or i * QUOTA in (20_000, 100_000, *MILESTONES)):
                cp = path / f"policy-{i * QUOTA}.pt"
                if not cp.exists():
                    atomic_policy(cp, trainer.model, i)
            if i == steps:
                break
            row = update(trainer, cfg, bank, cold)
            write_json(path / f"update-{i + 1:03}.json", row)
            trainer.it = i + 1
            trainer.save()
            print(arm, trainer.it, f"{QUOTA / row['elapsed_s']:.0f} decisions/s",
                  f"KL={row['kl']:.6f} clip={row['clipfrac']:.5f}", flush=True)
        return [read(path / f"update-{i:03}.json") for i in range(1, trainer.it + 1)]
    finally:
        trainer.metrics.close()
        if trainer.tb:
            trainer.tb.close()


def manifest(run, protocol, parent):
    path = run / "checkpoints.json"
    previous = read(path)["arms"] if path.is_file() else {}
    arms = {arm: {} for arm in ARMS}
    for arm in arms:
        for amount in (QUOTA, 2 * QUOTA, 100_000, *MILESTONES):
            cp = run / arm / f"policy-{amount}.pt"
            if str(amount) in previous.get(arm, {}) and not cp.is_file():
                raise ValueError(f"Published checkpoint missing: {arm} {amount}")
            if cp.exists():
                info = dict(path=cp.relative_to(run).as_posix(), sha256=digest(cp), decisions=amount)
                stored = previous.get(arm, {}).get(str(amount))
                if stored and info != stored:
                    raise ValueError(f"Published checkpoint changed: {arm} {amount}")
                arms[arm][str(amount)] = info
    write_json(path, dict(patch=protocol["patch"], native_hash=protocol["native"],
                          scope=protocol["scope"], protocol_sha256=digest(run / "protocol.json"),
                          source_a1_sha256=A1_SHA, initial=dict(path=parent.relative_to(run).as_posix(),
                          sha256=digest(parent)), arms=arms))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("paper-pilot", "check-banks", "train", "check-cold", "cold-pilot", "cold-train"))
    ap.add_argument("--banks", type=Path, default=DATA)
    ap.add_argument("--run", type=Path, help="isolated output and resume directory")
    ap.add_argument("--pilot-updates", type=int, choices=(1, 2), default=2)
    ap.add_argument("--pilot-report", type=Path, help="write the small timing report here")
    ap.add_argument("--through-decisions", type=int, choices=(20_000, 100_000, *MILESTONES),
                    help="stop each arm at this exact absolute budget (default 3000000 in train)")
    args = ap.parse_args()
    pilot = args.command.endswith("pilot")
    paper = args.command == "paper-pilot"
    cold = args.command.startswith("cold-") or args.command == "check-cold"
    if args.command == "check-banks":
        print(json.dumps(check_banks(args.banks), indent=2))
        return
    if not pilot and args.pilot_report:
        ap.error("--pilot-report requires a pilot command")
    if pilot and args.through_decisions:
        ap.error("pilot accepts --pilot-updates; use train for larger budgets")
    gate = None if paper else require_release(cold, args.banks)
    if not paper:
        check_banks(args.banks)
    if args.command == "check-cold":
        print("Cold episode-zero experiment PASS; full training gate:", gate["training_gate"])
        return
    if digest(A1) != A1_SHA:
        raise ValueError("Original A1 fingerprint mismatch")
    revision = subprocess.check_output(["git", "-C", str(DEFAULT_TRAINER), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != UPSTREAM:
        raise ValueError("Unexpected PPO trainer revision")
    subprocess.run(["git", "-C", str(DEFAULT_TRAINER), "diff", "--quiet", "HEAD", "--", "bgagent"], check=True)
    run = args.run or ((STAGE if paper else S15) / "runs" /
                       ("cold-matched-v1" if cold else "matched-opponents-v1"))
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with run_lock(run):
        parent, raw_bank, inputs = init_data(paper, args.banks, run, gate)
        import taverngym
        from optimize_recorded_boards import load_model
        bank = middle_boards(raw_bank)
        configs = {arm: asdict(configure(parent, arm)) for arm in ARMS}
        for cfg in configs.values():
            cfg["init_from"] = "frozen-A1"
        scope = "paper-throughput-only" if paper else ("37.2-cold-start-only" if cold else "37.2-full")
        if cold:
            inputs["cold_parity"] = digest(ROOT / "results/diagnosis-37.2/cold-start/parity.json")
        protocol = dict(scope=scope, patch=taverngym.game_version(), native=taverngym.build_info()["source_hash"],
                        a1_sha256=A1_SHA, initial_weights_sha256=weights_hash(load_model(parent)),
                        trainer_commit=revision, configs=configs, inputs=inputs,
                        turn_rows={t: [len(raw_bank[t]), len(b)] for t, b in bank.items()},
                        quotas=list(MILESTONES), validation_seed=VALID_SEED, final_seed=FINAL_SEED,
                        validation_games=128, sealed_games=384, inference="greedy A1 action filter",
                        sampling="uniform within central 50% by replay strength within turn, unscaled",
                        budget="10,000 distinct decisions after full episode GAE, 1 epoch per update")
        spec = run / "protocol.json"
        if not paper:
            protocol["native_rule_overrides"] = {"turn_action_caps": [50], "timewarp_enabled": True}
        if spec.exists():
            saved = read(spec)
            if paper and saved.pop("pilot", None) is True:
                saved["scope"] = "paper-throughput-only"
            if saved != json.loads(json.dumps(protocol)):
                raise ValueError("Existing experiment differs from this protocol")
        if not spec.exists() and any((run / arm).exists() for arm in ARMS):
            raise ValueError("Existing arm lacks a matching protocol")
        write_json(spec, protocol)
        stop = args.pilot_updates if pilot else (args.through_decisions or MILESTONES[-1]) // QUOTA
        boundaries = sorted({stop, *(n for n in (2, 10, 100) if n < stop)})
        for steps in boundaries:
            measurements = {arm: train_arm(run, parent, arm, bank, steps, pilot, cold) for arm in ARMS}
            manifest(run, protocol, parent)
        if pilot:
            report = dict(scope=scope, purpose="small matched throughput run", patch=protocol["patch"],
                          native=protocol["native"], trainer=revision, source_a1=A1_SHA,
                          initial_weights=protocol["initial_weights_sha256"], gpu=torch.cuda.get_device_name(),
                          medium_turn_rows=protocol["turn_rows"], inputs=inputs, measurements=measurements)
            write_json(args.pilot_report or run / "pilot-report.json", report)


if __name__ == "__main__":
    main()
