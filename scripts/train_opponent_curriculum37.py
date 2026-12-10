"""Matched PPO pilot with seven recorded opponents versus one recorded and six native opponents."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import inspect
from pathlib import Path
import sys
import time

import numpy as np
import torch

import evaluate_post_triple37 as field
import train_triple_action_preference37 as paired
from train_stage_a import run_lock


base, ppo, old, storage = paired.baseline, paired.ppo, paired.old, paired.storage
c, L = field.c, field.L
ROOT = base.ROOT.parent / "opponent-curriculum-ab-v1"
OUT = base.OUT.parent / "opponent-curriculum-ab"
SEEDS = {19001: 2_052_000_000, 29003: 2_058_000_000}
ROSTERS = {"A": tuple(range(1, 8)), "B": (1,)}
START, TARGET, QUOTA = base.START, 80_000, base.QUOTA
COHORT_STRIDE, UPDATE_STRIDE = base.COHORT_STRIDE, base.UPDATE_STRIDE
sha = paired.sha


class RosterLedger(c.RecordedSeats):
    def __init__(self, env, seats, bank, seed):
        super().__init__(env, seats, bank, seed)
        self.trained_seats = set(seats)
        self.by_seat = Counter()

    def draw(self, game, episode, seat, turn, label, count):
        if episode != 0 or seat not in self.trained_seats:
            raise ValueError("Recorded opponents appeared outside the assigned episode-zero roster")
        if label == "board":
            self.by_seat[str(seat)] += 1
        return super().draw(game, episode, seat, turn, label, count)


def one_cohort(model, cfg, device, bank, seed):
    local = replace(cfg, seed=seed, decisions_per_iter=sys.maxsize)
    collector = base.season_collector(local, device)
    collector.env = base.TerminalLedger(collector.env, local)
    env = collector.env
    expected = (0, *cfg.snapshot_seats)
    if tuple(env.controlled) != expected or not np.array_equal(
            np.flatnonzero(collector.learner), np.arange(0, env.n_slots, env.width)):
        raise ValueError("Expected seat zero and only the assigned recorded seats under external control")
    games = [c.orjson.loads(env.save(lane))["game"] for lane in range(cfg.n_games)]
    source_ids = {g["seed"] for g in games}
    if source_ids != c.direct.audit.episode_seeds(seed, cfg.n_games, cfg.n_games):
        raise ValueError("Native game seeds do not match their fresh first-episode allocation")
    native_seats = set(range(8)) - set(expected)
    if any({i for i, p in enumerate(g["players"]) if p["hero"] is not None} != native_seats for g in games):
        raise ValueError("Native scripted seats did not perform the expected boot-time hero rule")
    collector.obs = env.observe()
    shared_slots = np.arange(0, env.n_slots, env.width)[:, None] + np.arange(2)
    initial_sha = c.sha(c.canonical([
        [g["seed"] for g in games],
        *[c.array_sha(collector.obs[k][shared_slots]) for k in ("features", "cards", "action_mask", "ready")],
    ]))
    collector.library_seats = RosterLedger(env, cfg.snapshot_seats, bank, seed)
    collector.filter = c.action_filter(model, env.n_slots)
    episodes, _ = collector.collect(model.eval())
    if (len(episodes) != cfg.n_games or len(env.completed) != cfg.n_games or env.active.any()
            or any(collector.open) or collector.rejected or collector.dropped or collector.n_forced
            or collector.n_actions != sum(len(steps) for steps, _ in episodes)):
        raise ValueError("Expected every episode-zero trajectory once, with legal unforced actions")
    for (steps, place), (_, native_place, reward) in zip(episodes, env.completed, strict=True):
        if (not steps or not 1 <= place <= 8 or place != native_place or not np.isclose(reward, ppo.linear_reward(place))
                or not np.isclose(steps[-1][6], reward) or any(s[6] for s in steps[:-1])):
            raise ValueError("Learner payoff differs from native linear terminal placement")
    seen = collector.library_seats.by_seat
    if set(map(int, seen)) != set(cfg.snapshot_seats) or sum(seen.values()) != sum(
            len(x) for x in collector.library_seats.given.values()):
        raise ValueError("Recorded opponent injections differ from the claimed roster")
    return episodes, source_ids, initial_sha, seen


def collect(models, configs, device, bank, start, quota):
    initial_games = configs["A"].n_games
    episodes = {a: [] for a in ROSTERS}
    counts = Counter()
    recorded = {a: Counter() for a in ROSTERS}
    initials, admitted = [], set()
    while any(counts[a] < quota for a in ROSTERS):
        seed = start + len(initials) * COHORT_STRIDE
        if seed + initial_games > start + UPDATE_STRIDE:
            raise ValueError("PPO exceeded its disjoint cohort seed window")
        cohorts = {}
        for a in ROSTERS:
            old.stage1.set_seed(seed)
            cohorts[a] = one_cohort(models[a], configs[a], device, bank, seed)
        _, native_ids, initial_sha, _ = cohorts["A"]
        if cohorts["B"][1:3] != (native_ids, initial_sha):
            raise ValueError("Recorded and mixed arms did not share native seeds and initial seat 0/1 observations")
        if admitted & native_ids:
            raise ValueError("Reused a native source within the round")
        admitted.update(native_ids)
        initials.append(initial_sha)
        for a, (rows, _, _, given) in cohorts.items():
            episodes[a].extend(rows)
            counts[a] += sum(len(steps) for steps, _ in rows)
            recorded[a].update(given)
    tensors, coverage = {}, {}
    for a, cfg in configs.items():
        rows, n = episodes[a], counts[a]
        batch = ppo.build_batch(rows, cfg.gamma, cfg.lam)
        if (len(batch["act"]) != n or not np.all(batch["mask"][np.arange(n), batch["act"]])
                or not np.all(batch["train_pi"] == 1) or not np.isfinite(batch["logp"]).all()):
            raise ValueError("Expected valid learner-policy transitions with finite behavior log probabilities")
        selected = np.random.default_rng(start).choice(n, quota, replace=False)
        tensors[a] = {k: torch.from_numpy(v[selected]) for k, v in batch.items()}
        coverage[a] = dict(cohorts=len(initials), initial_game_sha256=initials, collected=n,
                           recorded_turns_by_seat=dict(recorded[a]), games=len(rows),
                           rank_counts={str(k): v for k, v in Counter(p for _, p in rows).items()},
                           sampled_upgrades=int((batch["act"] == L.A_UPGRADE).sum()))
    return tensors, coverage


def update(models, optimizers, batches, cfg, device, seed):
    n = len(batches["A"]["act"])
    if n != len(batches["B"]["act"]) or n % cfg.minibatch:
        raise ValueError("PPO gradient updates require equal whole-minibatch quotas")
    ordered = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    history = []
    for ix in ordered.split(cfg.minibatch):
        stats = {a: paired.gradients(models[a], optimizers[a], batches[a], ix, cfg, device)[0] for a in ROSTERS}
        if any(row["kl"] > cfg.target_kl for row in stats.values()):
            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)
            return history, {a: row["kl"] for a, row in stats.items()}
        for a, opt in optimizers.items():
            opt.step()
            stats[a]["upgrades"] = int((batches[a]["act"][ix] == L.A_UPGRADE).sum())
        history.append(stats)
    return history, None


def inputs():
    _, bank, _, paths, reference = field.inputs()
    configs = {s: {a: replace(paired.config(s, TARGET), snapshot_seats=snapshot)
                   for a, snapshot in ROSTERS.items()} for s in SEEDS}
    modules = (base, paired, ppo, storage, field, base.season_collector, base.CheckedFirstEpisode,
               c.RecordedSeats, c.action_filter)
    source = {Path(__file__), *(Path(inspect.getfile(m)) for m in modules)}
    spec = dict(
        build=reference["build"], native=reference["native"], branches=list(ROSTERS),
        parent_budget=START, new_budget_per_branch=TARGET, parent_sha256={str(s): p[1] for s, p in paths.items()},
        seeds=SEEDS, configs={str(s): {a: asdict(v) for a, v in group.items()} for s, group in configs.items()},
        replay_banks=reference["replay_banks"], source_sha256={p.name: sha(p) for p in sorted(source)},
        rollout_cohort=base.COHORT, rollout_cohort_stride=COHORT_STRIDE, rollout_update_stride=UPDATE_STRIDE,
        roster=dict(A="Seat zero learns. Seats 1–7 draw keyed unscaled records from the training bank.",
                    B="Seat zero learns. Seat 1 uses the same recorded opponent distribution and draw keys. "
                      "Seats 2–7 use native scripts."),
        contrast="Only roster differs. Both arms boot normally from the same native seeds and must expose identical "
                 "initial seat 0/1 observations. Six mixed-arm scripts make native boot-time hero choices before "
                 "the first learner observation, as part of their roster behavior. Both arms use "
                 "complete episode-zero trajectories, unaltered sampled behavior likelihood, linear native "
                 "terminal reward, whole-trajectory GAE, equal effective minibatches and fresh AdamW. "
                 "A KL excursion stops the round for both arms before the attempted step. Ordinary policy "
                 "exports have no preference loss, action offset or runtime assistance.",
        scope="Conditional training contingency contingent on the opponent-payoff study. Only the frozen "
              "train recording bank. Finished policies share the same preregistered development fields.")
    return spec, bank, paths, configs


class Pair:
    def __init__(self, seed, spec, bank, source, configs, device):
        self.seed, self.bank, self.configs, self.device = seed, bank, configs, device
        self.path = ROOT / f"seed-{seed}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.identity = old.hash_json([spec, seed])
        self.parent = source[1]
        self.models = {a: c.load_policy(source[0], device) for a in ROSTERS}
        self.opts = {a: old.adamw(m, configs[a]) for a, m in self.models.items()}
        self.history, self.restored = [], None
        receipts = sorted(self.path.glob("gen-*.json"), reverse=True)
        for receipt in receipts:
            file = receipt.with_suffix(".pt")
            try:
                meta = base.read(receipt)
                old.expect_sha(file, meta["sha256"])
            except (OSError, ValueError, KeyError):
                continue
            obj = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            self.history = obj["history"]
            if obj["identity"] != self.identity or meta["identity"] != self.identity or meta["added_ppo"] != self.used:
                raise ValueError("Paired roster generation identity or budget differs")
            for a in ROSTERS:
                self.models[a].load_state_dict(obj["models"][a])
                self.opts[a].load_state_dict(obj["optimizers"][a])
            self.restored = meta
            break
        if receipts and self.restored is None:
            raise ValueError("No intact paired roster generation")
        self.verify()

    @property
    def next_seed(self):
        return SEEDS[self.seed] + len(self.history) * UPDATE_STRIDE

    @property
    def used(self):
        return sum(row["used"] for row in self.history)

    @property
    def steps(self):
        return sum(len(row["steps"]) for row in self.history)

    def verify(self):
        cfg = self.configs["A"]
        if (not 0 <= self.used <= TARGET or self.used != self.steps * cfg.minibatch
                or any(row["seed"] != SEEDS[self.seed] + i * UPDATE_STRIDE
                       or row["used"] != len(row["steps"]) * cfg.minibatch for i, row in enumerate(self.history))):
            raise ValueError("Paired roster progression or rollout seed scheduling differs")
        for a, opt in self.opts.items():
            if (any(group["lr"] != cfg.lr for group in opt.param_groups)
                    or not self.steps and opt.state
                    or self.steps and int(opt.state[self.models[a].card.projection]["step"]) != self.steps):
                raise ValueError("Restored AdamW counters disagree")

    def publish(self):
        progress = dict(seed=self.seed, target=TARGET, ppo_decisions=self.used, optimizer_steps=self.steps,
                        next_rollout_seed=self.next_seed, parent_sha256=self.parent, identity=self.identity)
        storage.save_json(OUT / f"seed-{self.seed}-progress.json", progress)
        for i, row in enumerate(self.history, 1):
            path = self.path / "updates" / f"{i:05d}.json"
            if not path.exists() or base.read(path) != row:
                storage.save_json(path, row)
        if self.used != TARGET:
            return
        for a, model in self.models.items():
            path = ROOT / a / f"seed-{self.seed}" / f"policy-{START + TARGET}.pt"
            if not path.exists():
                storage.durable(path, lambda f: torch.save(old.stage1.policy_blob(model, START + TARGET), f))
            exported = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if exported["ppo_decisions"] != START + TARGET or any(
                    not torch.equal(v.detach().cpu(), exported["model"][k]) for k, v in model.state_dict().items()):
                raise ValueError("Export differs from committed paired generation")
            receipt = dict(arm=a, seed=self.seed, identity=self.identity, added_ppo=TARGET, cumulative_ppo=START+TARGET,
                           parent_sha256=self.parent, optimizer_steps=self.steps, policy_sha256=sha(path),
                           exported_policy_bias=0)
            storage.freeze(path.parent / "final.json", receipt)
            storage.freeze(OUT / f"{a}-{self.seed}-final.json", receipt)

    def advance(self):
        tick = time.monotonic()
        seed, quota = self.next_seed, min(QUOTA, TARGET - self.used)
        batches, coverage = collect(self.models, self.configs, self.device, self.bank, seed, quota)
        cfg = self.configs["A"]
        steps, stop = update(self.models, self.opts, batches, cfg, self.device, seed)
        if not steps:
            raise ValueError(f"Fresh PPO roster pair failed the initial KL check: {stop}")
        self.history.append(dict(seed=seed, quota=quota, used=len(steps) * cfg.minibatch, steps=steps, kl_stop=stop,
                                 cohorts={a: v["cohorts"] for a, v in coverage.items()}, rollout=coverage,
                                 total_seconds=time.monotonic() - tick))
        self.verify()
        path = self.path / f"gen-{len(self.history):06d}.pt"
        data = dict(identity=self.identity, history=self.history, models={a: m.state_dict() for a, m in self.models.items()},
                    optimizers={a: o.state_dict() for a, o in self.opts.items()})
        storage.durable(path, lambda f: torch.save(data, f))
        storage.save_json(path.with_suffix(".json"), dict(identity=self.identity, added_ppo=self.used, sha256=sha(path)))
        self.publish()
        for stale in sorted(self.path.glob("gen-*.json"), reverse=True)[2:]:
            stale.unlink()
            stale.with_suffix(".pt").unlink(missing_ok=True)
        print(f"{self.seed}: {self.used:,} effective PPO per branch, KL stop {stop}", flush=True)


def run(mode, max_rounds):
    from evaluate_opponent_switch37 import OUT as SWITCH

    ROOT.mkdir(parents=True, exist_ok=True)
    with run_lock(ROOT), run_lock(storage.PARENT / "supervisor"):
        torch.set_num_threads(3)
        spec, bank, paths, configs = inputs()
        gate_protocol, gate_evidence = SWITCH / "protocol.json", SWITCH / "evidence.json"
        protocol, evidence = base.read(gate_protocol), base.read(gate_evidence)
        if (evidence["protocol_sha256"] != sha(gate_protocol) or protocol["native"] != spec["native"]
                or protocol["weights"] != spec["parent_sha256"]
                or protocol["train_bank"] != spec["replay_banks"]["warmstart"]):
            raise ValueError("Conditional opponent payoff evidence does not match this rollout field")
        spec["prior_opponent_payoff"] = dict(protocol_sha256=evidence["protocol_sha256"],
                                            evidence_sha256=sha(gate_evidence), effects=evidence["effects"])
        storage.freeze(ROOT / "training-protocol.json", spec)
        storage.freeze(OUT / "training-protocol.json", spec)
        if mode == "prepare":
            return
        device = torch.device("cpu" if mode == "resume-check" else "cuda")
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.78)
        pairs = [Pair(s, spec, bank, paths[s], configs[s], device) for s in SEEDS]
        if mode == "resume-check":
            if any(not p.restored for p in pairs):
                raise ValueError("Cross-process resume needs one committed paired rollout for both seeds")
            storage.save_json(OUT / "resume-check.json", {str(p.seed): dict(
                checkpoint=p.restored, optimizer_steps=p.steps, next_rollout_seed=p.next_seed) for p in pairs})
            return
        for p in pairs:
            p.publish()
        rounds = 0
        while not (ROOT / "pause.requested").exists():
            p = min(pairs, key=lambda x: (x.used, x.seed))
            if p.used >= TARGET or max_rounds is not None and rounds >= max_rounds:
                break
            p.advance()
            rounds += 1
        counts = {str(p.seed): p.used for p in pairs}
        storage.save_json(ROOT / "state.json", dict(state="complete" if all(v == TARGET for v in counts.values())
                                                   else "paused", counts=counts, target=TARGET, utc=storage.now()))


def smoke():
    torch.set_num_threads(1)
    _, bank, paths, configs = inputs()
    seed = next(iter(SEEDS))
    model = c.load_policy(paths[seed][0], "cpu")
    device = torch.device("cpu")
    reduced = {a: replace(configs[seed][a], n_games=2, threads=1) for a in ROSTERS}
    batches, coverage = collect({a: model for a in ROSTERS}, reduced, device, bank, SEEDS[seed] - UPDATE_STRIDE, 12)
    for a, v in coverage.items():
        assert len(batches[a]["act"]) == 12
        print(f'{a}: {v["games"]} native completions, {v["collected"]} legal learner actions, '
              f'recorded injection counts {v["recorded_turns_by_seat"]}', flush=True)
    print("Both rosters matched native initial seeds, seat 0/1 observations and learner sampling quota.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "prepare", "train", "resume-check"))
    parser.add_argument("--max-rounds", type=int)
    args = parser.parse_args()
    if args.max_rounds is not None and (args.mode != "train" or args.max_rounds < 1):
        parser.error("--max-rounds requires a positive value in train mode")
    if args.mode == "smoke":
        smoke()
    else:
        run(args.mode, args.max_rounds)
