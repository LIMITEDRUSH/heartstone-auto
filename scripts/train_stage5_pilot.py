"""Six recoverable 300k PPO branches on episode-zero Battlegrounds lobbies."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import scale_stage2_cold as prior
from cold_start_rollouts import FirstEpisode, season_collector
from evaluate_season15_transfer import recorded_exam
from optimize_recorded_boards import RecordedSeats
from stage5_pilot_encounters import EncounterAudit
from train_stage_a import run_lock

old = prior.old
S15 = old.stage1.S15
ROOT = S15 / "runs/stage5-firestone-pilot-v1"
REPORT = old.ROOT / "results/curriculum-37.2/stage5-pilot"
SEEDS = {19001: 1_120_000_000, 29003: 1_140_000_000}
UTILITY = (1.6, 0.72, 0.43, 0.14, -0.14, -0.43, -0.72, -1.)
TARGET = 300_000
BANKS = {"B": S15 / "firestone-258741/train.json", "C": S15 / "firestone-dec05/combined-training/train.json"}
SEATS = tuple(range(1, 8))


class CheckedFirstEpisode(FirstEpisode):
    def observe(self):
        self.last = super().observe()
        return self.last

    def step(self, actions):
        idx = np.flatnonzero(self.last["ready"])
        if not np.all(self.last["action_mask"][idx, actions[idx]]):
            raise ValueError("Training selected an action outside the native legal mask")
        before = np.repeat(self.active, self.width)
        rewards, dones, info = super().step(actions)
        if np.any(info["rejected"][before]):
            bad = np.flatnonzero(info["rejected"] & before)
            detail = [(self.native.slot(int(i)), int(actions[i]), bool(self.last["ready"][i]),
                       int(round(self.last["features"][i, 0] * 20))) for i in bad]
            raise ValueError(f"Native training action rejected: {detail}")
        return rewards, dones, info


def collect(bank, source_rows, model, cfg, device, start, quota):
    model.eval()
    trajectories = []
    total = cohorts = injections = 0
    visits = {6: 0, 9: 0}
    while total < quota:
        seed = start + cfg.n_games * cohorts
        if seed + cfg.n_games > start + 10_000:
            raise ValueError("Exhausted cohort seed range")
        local = replace(cfg, seed=seed, decisions_per_iter=sys.maxsize)
        c = season_collector(local, device)
        if (tuple(c.env.controlled) != (0, *local.snapshot_seats) or
                not np.array_equal(np.flatnonzero(c.learner), np.arange(0, c.env.n_slots, len(c.env.controlled)))):
            raise ValueError("Unexpected learner or opponent assignments")
        c.env = CheckedFirstEpisode(c.env, local)
        if cohorts == 0:
            audit = EncounterAudit(c.env, seed, source_rows)
            c.env = audit
        if bank is not None:
            c.library_seats = RecordedSeats(c.env, SEATS, bank, seed)
        if cohorts == 0:
            audit.seats = c.library_seats
        c.filter = old.stage1.action_filter(model, c.env.n_slots)
        c.obs = c.env.observe()
        episodes, _ = c.collect(model)
        if (len(episodes) != cfg.n_games or c.env.active.any() or any(c.open) or c.dropped or
                c.rejected or c.n_forced or c.n_actions != sum(len(t) for t, _ in episodes)):
            raise ValueError("Incomplete, forced or rejected cold rollout")
        for steps, place in episodes:
            if (place not in range(1, 9) or not np.isclose(steps[-1][6], UTILITY[place-1])
                    or any(t[6] != 0 for t in steps[:-1])):
                raise ValueError("Unexpected placement utility or intermediate reward")
        if c.library_seats is not None:
            added = sum(map(len, c.library_seats.given.values()))
            if not added:
                raise ValueError("Replay cohort without accepted injections")
            injections += added
        for turn in visits:
            visits[turn] += len(c.env.timewarp_games[turn])
        if cohorts == 0:
            encounters = audit.finish()
        total += c.n_actions
        trajectories.extend(episodes)
        cohorts += 1
    return trajectories, dict(cold_cohorts=cohorts, verified_empty_players=8*len(trajectories),
                              learner_timewarp_games=visits, injected_seat_turns=injections,
                              encounters=encounters)


def inputs():
    engine = prior.exam.full_environment()
    audit = old.get_json(REPORT / "pilot-inputs.json")
    if engine.build_info()["source_hash"] != audit["native"] or not engine.build_is_current(S15 / "alternative"):
        raise ValueError("Unexpected engine binary")
    catalog = json.loads(engine.catalog_json())
    banks = {"A": (None, None)}
    for arm, path in BANKS.items():
        expected = audit["banks"][arm]
        old.expect_sha(path, expected["sha256"])
        payload = old.get_json(path)
        bank, summary = recorded_exam(path, catalog)
        if (payload["role"] != "train" or len(payload["source_games"]) != expected["independent_games"] or
                summary["rejected"] or summary["unique_boards"] != expected["rows"]):
            raise ValueError("Incorrect training bank")
        banks[arm] = bank, payload["rows"]
    return audit, banks


def config(arm, seed):
    folder = prior.PARENT / f"seed-{seed}"
    base = old.stage1.TrainConfig(**old.get_json(folder / "protocol.json")["config"])
    if (base.lr, base.lr_final, base.epochs, base.micro_batch, base.minibatch, base.decisions_per_iter) != (
            0.00015, 0.00015, 1, 80, 2500, 10_000):
        raise ValueError("Unexpected starting PPO recipe")
    return replace(base, placement_utility=UTILITY, learner_seats=(0,), iterations=30,
                   opponents="bots" if arm == "A" else "hybrid", snapshot_seats=() if arm == "A" else SEATS)


def parent(seed):
    return prior.ROOT / f"seed-{seed}/policy-3000000.pt"


def protocol(audit):
    files = ["train_stage5_pilot.py", "stage5_pilot_encounters.py", "train_curriculum37_stage2.py",
             "train_curriculum37.py", "scale_stage2_cold.py", "cold_start_rollouts.py", "curriculum37_model.py",
             "evaluate_season15_transfer.py", "optimize_recorded_boards.py"]
    for seed in SEEDS:
        old.expect_sha(parent(seed), audit["parents"][str(seed)])
    spec = dict(native=audit["native"], build=old.BUILD, rules=old.full_rules(), scope=old.COLD_SCOPE,
                base_seeds=SEEDS, seed_stride_per_iteration=10_000, seed_stride_per_cohort=64,
                target_per_branch=TARGET, parent_policy_sha256=audit["parents"], parent_stage2_budget=3_000_000,
                banks={a: audit["banks"][a]["sha256"] for a in BANKS}, validation_protocol_sha256=prior.FINGERPRINT(REPORT / "evaluation-protocol.json"),
                trainer=old.UPSTREAM, optimizer="fresh AdamW at branch birth; restore full optimizer within branch",
                limits="Exploratory 300k per branch, no early selection or promotion. No holdout access.",
                sampling="Seven script opponents in A. Seven keyed unscaled RecordedSeats in B and C. Uniform by stored row for exact or nearest round.",
                inference="Stochastic masked CUDA BF16 training policy; greedy validation.",
                counters="Complete P0 trajectories; full-episode GAE before uniformly selecting up to 10000 distinct decisions; count only minibatches updated.",
                configs={a:{str(s):asdict(config(a,s)) for s in SEEDS} for a in "ABC"},
                source_sha256={f:prior.FINGERPRINT(old.SCRIPTS / f) for f in files})
    prior.freeze(ROOT / "protocol.json", spec)
    prior.freeze(REPORT / "training-protocol.json", spec)
    return spec


class Arm:
    def __init__(self, label, seed, spec, bank):
        self.label, self.seed = label, seed
        self.folder = ROOT / label / f"seed-{seed}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.parent_sha = spec["parent_policy_sha256"][str(seed)]
        self.identity = old.hash_json([spec, label, seed])
        self.cfg = config(label,seed)
        self.bank, self.rows = bank
        self.model = old.load_policy(parent(seed), "cuda")
        self.optimizer = old.adamw(self.model, self.cfg)
        self.status = dict(iteration=0, ppo_decisions=0, collected_decisions=0, games=0,
                           optimizer_steps=0, active_seconds=0., next_rollout_seed=SEEDS[seed])
        self.restored = False
        receipts = sorted(self.folder.glob("gen-*.json"), reverse=True)
        for receipt in receipts:
            try:
                meta = old.get_json(receipt)
                path = receipt.with_suffix(".pt")
                old.expect_sha(path, meta["sha256"])
            except (KeyError, OSError, ValueError):
                continue
            if meta["identity"] != self.identity:
                raise ValueError("Stored branch identity changed")
            obj = torch.load(path, map_location="cpu", weights_only=True)
            self.status = obj["status"]
            if (obj["identity"] != self.identity or obj["parent_policy_sha256"] != self.parent_sha or
                    obj["ppo_decisions"] != self.status["ppo_decisions"] or self.status["ppo_decisions"] != meta["ppo_decisions"] or
                    self.status["next_rollout_seed"] != SEEDS[seed]+10_000*self.status["iteration"]):
                raise ValueError("Invalid checkpoint identity, sampler or budget")
            self.model.load_state_dict(obj["model"])
            self.optimizer.load_state_dict(obj["optimizer"])
            if (int(self.optimizer.state[self.model.card.projection]["step"]) != self.status["optimizer_steps"] or
                    self.optimizer.param_groups[0]["lr"] != self.cfg.lr):
                raise ValueError("Invalid checkpoint optimizer state")
            self.restored = True
            break
        if receipts and not self.restored:
            raise RuntimeError(f"No intact generation: {self.folder}")
        self.publish()

    def publish(self):
        s = self.status
        progress = dict(label=self.label, seed=self.seed, target=TARGET, **{k:v for k,v in s.items() if k!="last_update"})
        prior.save_json(self.folder / "progress.json", progress)
        prior.save_json(REPORT / f"{self.label}-{self.seed}.json", progress)
        if s["iteration"]:
            prior.save_json(self.folder / "updates" / f"{s['iteration']:07d}.json", s["last_update"])
        if s["ppo_decisions"] == TARGET:
            path = self.folder / f"policy-{TARGET}.pt"
            blob = old.stage1.policy_blob(self.model,TARGET)
            if not path.exists():
                prior.durable(path, lambda f: torch.save(blob,f))
            saved = torch.load(path,map_location="cpu",weights_only=True)
            if any(not torch.equal(v.detach().cpu(),saved["model"][k]) for k,v in blob["model"].items()):
                raise ValueError("Portable policy differs from committed model")
            prior.freeze(self.folder / "final.json", dict(budget=TARGET, policy_sha256=prior.FINGERPRINT(path),
                         parent_policy_sha256=self.parent_sha, identity=self.identity, seed=self.seed, arm=self.label))

    def update(self):
        from functools import partial
        s = self.status
        quota = min(self.cfg.decisions_per_iter,TARGET-s["ppo_decisions"])
        with patch.object(old, "collect", partial(collect, self.bank, self.rows)):
            row = old.update(self.model,self.optimizer,self.cfg,torch.device("cuda"),quota,s["next_rollout_seed"])
        s = dict(iteration=s["iteration"]+1, ppo_decisions=s["ppo_decisions"]+row["used"],
                 collected_decisions=s["collected_decisions"]+row["collected"], games=s["games"]+row["games"],
                 active_seconds=s["active_seconds"]+row["total_seconds"], next_rollout_seed=row["seed"]+10_000,
                 optimizer_steps=s["optimizer_steps"]+row["ppo"]["updates"], last_update=row)
        cp = self.folder / f"gen-{s['iteration']:07d}.pt"
        obj = dict(**old.stage1.policy_blob(self.model,s["ppo_decisions"]), optimizer=self.optimizer.state_dict(),
                   status=s, identity=self.identity, parent_policy_sha256=self.parent_sha)
        prior.durable(cp, lambda f: torch.save(obj,f))
        prior.save_json(cp.with_suffix(".json"),dict(sha256=prior.FINGERPRINT(cp),identity=self.identity,ppo_decisions=s["ppo_decisions"]))
        self.status = s
        self.publish()
        for receipt in sorted(self.folder.glob("gen-*.json"),reverse=True)[2:]:
            receipt.unlink()
            receipt.with_suffix(".pt").unlink(missing_ok=True)
        print(f"{self.label}/{self.seed}: {s['ppo_decisions']:,}, {row['used']/row['total_seconds']:.1f}/s, KL={row['ppo']['kl']:.5f}",flush=True)


def run(probe):
    ROOT.mkdir(exist_ok=True,parents=True)
    with run_lock(ROOT), run_lock(prior.PARENT / "supervisor"):
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.78)
        audit, banks = inputs()
        spec = protocol(audit)
        arms = [Arm(a,s,spec,banks[a]) for a in "ABC" for s in SEEDS]
        if not probe and not (REPORT / "restore-check.json").is_file():
            if any(not arm.restored or arm.status["ppo_decisions"] < 10_000 for arm in arms):
                raise ValueError("Run the probe before progressing beyond the first checkpoint")
            prior.freeze(REPORT/"restore-check.json",dict(utc=prior.now(),checked=[dict(arm=a.label,seed=a.seed,
                        ppo_decisions=a.status["ppo_decisions"],optimizer_steps=a.status["optimizer_steps"],
                        next_rollout_seed=a.status["next_rollout_seed"]) for a in arms]))
        cap = 10_000 if probe else TARGET
        while not (ROOT / "pause.requested").exists():
            ready = [a for a in arms if a.status["ppo_decisions"] < cap]
            if not ready:
                break
            arm = min(ready,key=lambda a:(a.status["ppo_decisions"],a.seed,a.label))
            prior.save_json(ROOT/"state.json",dict(state="training",pid=os.getpid(),arm=arm.label,seed=arm.seed,from_ppo=arm.status["ppo_decisions"],utc=prior.now()))
            arm.update()
        state = "paused" if (ROOT/"pause.requested").exists() else ("probe_complete" if probe else "complete")
        prior.save_json(ROOT/"state.json",dict(state=state,utc=prior.now()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe",action="store_true")
    try:
        run(parser.parse_args().probe)
    except BaseException as err:
        print(f"Training interrupted: {type(err).__name__} {err}",file=sys.stderr,flush=True)
        raise
