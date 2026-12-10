"""Paired full-rule PPO from the exact two archived zero-step policies."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os

import torch

import scale_stage2_cold as storage
from train_stage_a import run_lock

old = storage.old
first = old.stage1
ROOT = first.S15 / "runs/direct-full-from-zero-v1"
REPORT = old.ROOT / "results/curriculum-37.2/direct-full-from-zero"
SEEDS = tuple(first.TRAIN_BASE)
SPLIT = 3_000_000
TARGET = 2 * SPLIT
MILESTONES = (0, 10_000, 300_000, 1_000_000, SPLIT, TARGET)
BOUNDARIES = tuple(sorted(set(first.MILESTONES) | {SPLIT + n for n in old.MILESTONES}))


def zero_path(seed):
    return first.RUN / f"seed-{seed}/policy-0.pt"


def training_protocol():
    cold = old.cold_evidence()
    catalog = hashlib.sha256(first.taverngym.catalog_json().encode()).hexdigest()
    seeds = {}
    for seed in SEEDS:
        zero = old.get_json(first.PUBLIC / f"seed-{seed}-0.json")
        p1 = old.get_json(zero_path(seed).parent / "protocol.json")
        p2 = old.get_json(old.RUN / f"seed-{seed}/protocol.json")
        cfg = old.config_from_parent(dict(protocol=p1), seed)
        if (old.hash_json(p1) != zero["configuration_sha256"] or p1["native_catalog_sha256"] != catalog
                or (zero["seed"], zero["ppo_decisions"], zero["optimizer_steps"]) != (seed, 0, 0)
                or p1["seed_base"] != first.TRAIN_BASE[seed] or p2["seed_base"] != old.SEED_BASES[seed]
                or p2["parent_budget"] != SPLIT or p2["engine"] != old.NATIVE or p2["build"] != old.BUILD
                or p2["cold_gate"] != cold or p1["network"] != p2["network"]
                or json.loads(json.dumps(asdict(cfg))) != p2["config"]):
            raise ValueError(f"Historical recipe, seed or zero-step receipt changed for {seed}")
        for filename, sha in p2["source"].items():
            old.expect_sha(old.SCRIPTS / filename, sha)
        old.expect_sha(zero_path(seed), zero["policy_sha256"])
        blob = torch.load(zero_path(seed), weights_only=True, mmap=True, map_location="cpu")
        if blob["ppo_decisions"] != 0 or blob["model_config"] != p1["network"]:
            raise ValueError("Wrong initial checkpoint metadata")
        seeds[str(seed)] = dict(initial_policy_sha256=zero["policy_sha256"],
                                original_stage1_config_hash=old.hash_json(p1),
                                original_stage2_config_hash=old.hash_json(p2),
                                original_zero_receipt_sha256=first.digest(first.PUBLIC / f"seed-{seed}-0.json"),
                                rollout_seed_bases=[p1["seed_base"], p2["seed_base"]], config=p2["config"])
    return dict(build=old.BUILD, engine=old.NATIVE, trainer_revision=old.UPSTREAM, cold_gate=cold,
                catalog_sha256=catalog, rules=old.full_rules(), seeds=seeds, network=p1["network"],
                source_sha256={f:first.digest(old.SCRIPTS / f) for f in
                               (*old.PARENT_SOURCES, "train_curriculum37_stage2.py",
                                "scale_stage2_cold.py", "train_direct_full37.py")},
                split_at_effective_decisions=SPLIT, target_per_seed=TARGET,
                milestones=list(MILESTONES), quota_boundaries=list(BOUNDARIES),
                sampling="Stochastic BF16 filtered learner at seat zero, seven native bots. Complete cold cohorts. "
                         "Full-episode GAE then uniform decision subsampling without replacement. "
                         "Per iteration seed stride 10000, per cohort stride 64; KL early stops use actual minibatches.",
                reward="Exactly one terminal 1 - 2*(place-1)/7; no shaping.",
                optimizer="Fresh AdamW at zero and before the first update after 3M; otherwise restored. "
                          "At exactly 3M the archived optimizer is the completed first block.",
                opponent_data="No human training data or opponent bank.")


def seed_for_update(seed, block, block_iteration):
    base = first.TRAIN_BASE[seed] if block == 1 else old.SEED_BASES[seed]
    return base + block_iteration * 10_000


class SeedRun:
    def __init__(self, seed, spec):
        self.seed = seed
        self.folder = ROOT / f"seed-{seed}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.identity = old.hash_json([spec, seed])
        params = spec["seeds"][str(seed)]
        self.parent = params["initial_policy_sha256"]
        self.cfg = first.TrainConfig(**params["config"])
        self.model = old.load_policy(zero_path(seed), "cuda")
        self.optimizer = old.adamw(self.model, self.cfg)
        self.state = dict(iteration=0, block=1, block_iteration=0, ppo_decisions=0, collected_decisions=0,
                          games=0, active_seconds=0., optimizer_steps=0, total_optimizer_steps=0,
                          next_rollout_seed=seed_for_update(seed, 1, 0), last_update=None)
        receipts = sorted(self.folder.glob("gen-*.json"), reverse=True)
        for receipt in receipts:
            path = receipt.with_suffix(".pt")
            try:
                meta = old.get_json(receipt)
                old.expect_sha(path, meta["sha256"])
            except (OSError, KeyError, ValueError):
                continue
            if meta["identity"] != self.identity:
                raise ValueError(f"Generation identity changed for {seed}")
            obj = torch.load(path, weights_only=True, map_location="cpu")
            self.state = s = obj["status"]
            if (obj["identity"] != self.identity or obj["parent_policy_sha256"] != self.parent
                    or obj["ppo_decisions"] != s["ppo_decisions"] or s["ppo_decisions"] != meta["ppo_decisions"]):
                raise ValueError(f"Checkpoint mismatch for {seed}")
            self.model.load_state_dict(obj["model"])
            self.optimizer.load_state_dict(obj["optimizer"])
            self.verify_state()
            self.publish(path, meta["sha256"])
            print(f"Recovered {seed}: effective={s['ppo_decisions']} AdamW={s['optimizer_steps']} "
                  f"next={s['next_rollout_seed']}", flush=True)
            break
        else:
            if receipts:
                raise ValueError(f"No intact generation for {seed}")
            self.commit()

    def verify_state(self):
        s = self.state
        budget = s["ppo_decisions"]
        block = 1 if budget <= SPLIT else 2
        block_budget = budget if block == 1 else budget - SPLIT
        next_seed = (seed_for_update(self.seed, 2, 0) if budget == SPLIT else
                     seed_for_update(self.seed, block, s["block_iteration"]))
        moments = self.optimizer.state.values()
        if (s["block"] != block or s["next_rollout_seed"] != next_seed or budget > TARGET
                or s["optimizer_steps"] * self.cfg.minibatch != block_budget
                or s["total_optimizer_steps"] * self.cfg.minibatch != budget
                or (not moments) != (s["optimizer_steps"] == 0)
                or any(int(st["step"]) != s["optimizer_steps"] for st in moments)
                or self.optimizer.param_groups[0]["lr"] != self.cfg.lr):
            raise ValueError("Inconsistent optimizer, sampler, block or effective decision counts")

    def publish(self, cp, cp_hash):
        s = self.state
        budget = s["ppo_decisions"]
        if s["iteration"]:
            storage.save_json(self.folder / "updates" / f"{s['iteration']:07d}.json", s["last_update"])
        if budget in MILESTONES:
            state_file = self.folder / f"state-{budget}.pt"
            if not state_file.exists():
                os.link(cp, state_file)
            if not os.path.samefile(cp, state_file):
                old.expect_sha(state_file, cp_hash)
            policy = self.folder / f"policy-{budget}.pt"
            if not policy.exists():
                if budget == 0:
                    os.link(zero_path(self.seed), policy)
                else:
                    storage.durable(policy, lambda f: torch.save(first.policy_blob(self.model, budget), f))
            readback = torch.load(policy, weights_only=True, mmap=True, map_location="cpu")
            if (readback["ppo_decisions"] != budget or any(not torch.equal(t.detach().cpu(), readback["model"][k])
                                                          for k, t in self.model.state_dict().items())):
                raise ValueError(f"Portable weights differ from committed seed {self.seed} at {budget}")
            record = dict(seed=self.seed, ppo_decisions=budget, policy_sha256=first.digest(policy),
                          state_sha256=cp_hash, identity=self.identity, parent_policy_sha256=self.parent,
                          optimizer_steps=s["optimizer_steps"], total_optimizer_steps=s["total_optimizer_steps"],
                          block=s["block"], iteration=s["iteration"], next_rollout_seed=s["next_rollout_seed"])
            storage.freeze(self.folder / f"milestone-{budget}.json", record)
            storage.freeze(REPORT / f"seed-{self.seed}-{budget}.json", record)
        progress = dict(seed=self.seed, target=TARGET, identity=self.identity,
                        **{k:v for k,v in s.items() if k != "last_update"})
        storage.save_json(self.folder / "progress.json", progress)
        storage.save_json(REPORT / f"seed-{self.seed}-progress.json", progress)

    def commit(self):
        self.verify_state()
        s = self.state
        cp = self.folder / f"gen-{s['iteration']:07d}.pt"
        blob = dict(**first.policy_blob(self.model, s["ppo_decisions"]), optimizer=self.optimizer.state_dict(),
                    status=s, parent_policy_sha256=self.parent, identity=self.identity)
        storage.durable(cp, lambda f: torch.save(blob, f))
        sha = first.digest(cp)
        storage.save_json(cp.with_suffix(".json"), dict(sha256=sha, ppo_decisions=s["ppo_decisions"], identity=self.identity))
        self.publish(cp, sha)
        for receipt in sorted(self.folder.glob("gen-*.json"), reverse=True)[2:]:
            receipt.unlink()
            receipt.with_suffix(".pt").unlink(missing_ok=True)

    def advance(self, cap):
        s = self.state
        amount = s["ppo_decisions"]
        reset = amount == SPLIT
        if reset:
            self.optimizer = old.adamw(self.model, self.cfg)
            if self.optimizer.state:
                raise ValueError("Second block requires empty AdamW moments")
        block = 2 if amount >= SPLIT else 1
        block_iteration = 0 if reset else s["block_iteration"]
        start = seed_for_update(self.seed, block, block_iteration)
        if s["next_rollout_seed"] != start:
            raise ValueError("Sampler diverged before rollout")
        boundary = min(n for n in BOUNDARIES if n > amount)
        quota = min(self.cfg.decisions_per_iter, boundary - amount, cap - amount)
        row = old.update(self.model, self.optimizer, self.cfg, torch.device("cuda"), quota, start)
        steps = row["ppo"]["updates"]
        if row["used"] != steps * self.cfg.minibatch or not 0 < row["used"] <= quota:
            raise ValueError("Cannot account for all PPO optimizer minibatches")
        row.update(block=block, block_iteration=block_iteration+1, quota=quota, reset_before_update=reset)
        budget = amount + row["used"]
        next_seed = seed_for_update(self.seed, 2, 0) if budget == SPLIT else start + 10_000
        self.state = dict(iteration=s["iteration"]+1, block=block, block_iteration=block_iteration+1,
                          ppo_decisions=budget, collected_decisions=s["collected_decisions"]+row["collected"],
                          games=s["games"]+row["games"], active_seconds=s["active_seconds"]+row["total_seconds"],
                          optimizer_steps=steps+(0 if reset else s["optimizer_steps"]),
                          total_optimizer_steps=s["total_optimizer_steps"]+steps, next_rollout_seed=next_seed,
                          last_update=row)
        self.commit()
        print(f"{self.seed}: PPO={budget}, AdamW={self.state['optimizer_steps']}, next={next_seed}, "
              f"KL={row['ppo']['kl']:.5f}", flush=True)


def run(cap, spec):
    ROOT.mkdir(parents=True, exist_ok=True)
    with run_lock(ROOT), run_lock(old.RUN / "supervisor"):
        storage.freeze(ROOT / "protocol.json", spec)
        storage.freeze(REPORT / "training-protocol.json", spec)
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.78)
        arms = [SeedRun(seed, spec) for seed in SEEDS]
        while not (ROOT / "pause.requested").exists():
            ready = [a for a in arms if a.state["ppo_decisions"] < cap]
            if not ready:
                break
            arm = min(ready, key=lambda a:(a.state["ppo_decisions"], a.seed))
            storage.save_json(ROOT / "state.json", dict(state="training", seed=arm.seed, pid=os.getpid(),
                                                       from_ppo=arm.state["ppo_decisions"], utc=storage.now()))
            arm.advance(cap)
        status = "paused" if (ROOT / "pause.requested").exists() else (
            "training_complete" if cap == TARGET else "checkpoint")
        storage.save_json(ROOT / "state.json", dict(state=status, cap=cap, utc=storage.now(),
                                                   budgets={a.seed:a.state["ppo_decisions"] for a in arms}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--through-decisions", type=int, choices=MILESTONES[1:])
    args = parser.parse_args()
    spec = training_protocol()
    if args.check_only:
        print(json.dumps(dict(build=spec["build"], engine=spec["engine"], cold=spec["cold_gate"]["scope"],
                              seed_sha256={s:row["initial_policy_sha256"] for s,row in spec["seeds"].items()})))
    else:
        run(args.through_decisions, spec)
