"""Matched on-policy PPO pilot for a bounded, temporary visible-context exploration offset."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import inspect
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import train_midgame_ab37 as baseline
import train_triple_action_preference37 as paired
from train_stage_a import run_lock
from bgagent import layout as L


ROOT = baseline.ROOT.parent / "triple-action-exploration-ab-v1"
OUT = baseline.OUT.parent / "triple-action-exploration-ab"
SEEDS = {19001: 1_980_000_000, 29003: 1_986_000_000}
PARENT_BUDGET, TARGET = baseline.START, 40_000
BRANCHES, QUOTA = baseline.BRANCHES, baseline.QUOTA
COHORT, COHORT_STRIDE, UPDATE_STRIDE = baseline.COHORT, baseline.COHORT_STRIDE, baseline.UPDATE_STRIDE
UP, TARGET_PROBABILITY, MAX_OFFSET, RESERVE = L.A_UPGRADE, 0.05, 18.0, 3
SCHEDULE = ((10_000, TARGET_PROBABILITY), (20_000, 0.025), (TARGET, 0.0))
HAND, HAND_IDS = slice(*L.F["hand"]), slice(*L.C["hand"])
BOARD, BOARD_IDS = slice(*L.F["board"]), slice(*L.C["board"])
SHOP, SHOP_IDS = slice(*L.F["shop"]), slice(*L.C["shop"])
PENDING, GOLDEN_ITEM = L.F["pending"][0], 9 + 5
storage, old, ppo, sha = paired.storage, paired.old, paired.ppo, paired.sha


def eligible(features, cards, mask, mode):
    turn = (features[:, 0] * 20).round()
    gold = (features[:, 7] * 10).round()
    tier = (features[:, 10] * 6).round()
    price = (features[:, 11] * 10).round()
    hand = features[:, HAND].reshape(-1, L.N_HAND, L.ITEM_F)
    ordinary = ((turn >= 5) & (turn <= 8) & (features[:, 1] == 0) & (tier == 1) & (features[:, PENDING] > 0)
                & mask[:, UP] & (mask.sum(-1) > 1))
    if mode == "post-buy":
        golden = ((cards[:, HAND_IDS] > 0) & (hand[:, :, 1] > 0) & (hand[:, :, GOLDEN_ITEM] > 0)).any(-1)
        return ordinary & golden & (gold - price >= RESERVE)
    shop = features[:, SHOP].reshape(-1, L.N_SHOP, L.ITEM_F)
    board = features[:, BOARD].reshape(-1, L.N_BOARD, L.MINION_F)
    normal_hand = (hand[:, :, 1] > 0) & (hand[:, :, GOLDEN_ITEM] == 0)
    own_h = cards[:, HAND_IDS].masked_fill(~normal_hand, 0)
    own_b = cards[:, BOARD_IDS].masked_fill(board[:, :, 5] > 0, 0)
    owned = torch.cat((own_b, own_h), dim=1)
    offered = cards[:, SHOP_IDS]
    copies = (offered[:, :, None] == owned[:, None, :]).sum(-1)
    shop_cost = (shop[:, :, 2] * 5).round()
    buy_actions = mask[:, L.A_BUY:L.A_BUY + L.N_SHOP]
    triple = ((offered > 0) & (shop[:, :, 1] > 0) & (shop[:, :, GOLDEN_ITEM] == 0) & buy_actions
              & (copies == 2) & (gold[:, None] - price[:, None] >= shop_cost))
    return ordinary & triple.any(-1)


def upgrade_log_odds(logits):
    alternatives = logits.clone()
    alternatives[:, UP] = -torch.inf
    return logits[:, UP].float() - torch.logsumexp(alternatives.float(), -1)


def apply_offset(logits, offset):
    shifted = logits.clone()
    shifted[:, UP] = shifted[:, UP] + offset.detach()
    return shifted


class Behaviour:
    """The stock collector samples from these offset logits and stores their true log-probability."""

    def __init__(self, learner, reference, target_probability, context):
        self.learner, self.reference = learner, reference
        self.target_probability, self.context = target_probability, context
        self.pending = None

    @torch.inference_mode()
    def __call__(self, feats, cards, mask):
        if self.pending is not None:
            raise ValueError("The previous sampled learner batch has no native step")
        logits, value, place = self.learner(feats, cards, mask)
        context = eligible(feats, cards, mask, self.context)
        local_logits = logits[context]
        odds = upgrade_log_odds(local_logits)
        offset = torch.zeros(len(feats), device=feats.device, dtype=torch.float32)
        if self.target_probability and len(odds):
            ref_logits = self.reference(feats[context], cards[context], mask[context])[0]
            target_odds = math.log(self.target_probability / (1 - self.target_probability))
            offset[context] = (target_odds - upgrade_log_odds(ref_logits)).clamp(0, MAX_OFFSET)
        shifted = apply_offset(logits, offset)
        self.pending = {
            "context": context.cpu().numpy(),
            "offset": offset.cpu().numpy(),
            "odds": odds.cpu().numpy(),
            "unassisted_greedy_upgrade": int((local_logits.argmax(1) == UP).sum().item()),
            "raw_probability": odds.sigmoid().cpu().numpy(),
            "sampling_probability": (odds + offset[context]).sigmoid().cpu().numpy(),
        }
        return shifted, value, place


class TrainingView(torch.nn.Module):
    """Reapply the exact detached behavior offset recorded with every transition."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, cards, mask):
        logits, value, place = self.model(features[:, :-1], cards, mask)
        return apply_offset(logits, features[:, -1]), value, place


class ExplorationLedger(baseline.TerminalLedger):
    def __init__(self, collector, config, behaviour):
        super().__init__(collector.env, config)
        self.collector, self.behaviour = collector, behaviour
        self.counts = Counter(decisions=0, proposed_upgrades=0, accepted_upgrades=0, biased_decisions=0,
                              unassisted_greedy_upgrades=0)
        self.context_lobbies, self.upgrade_lobbies = set(), set()
        self.context_values = []

    def step(self, actions):
        slots = np.flatnonzero(self.last["ready"] & self.collector.learner)
        pending = self.behaviour.pending
        if len(slots):
            if pending is None or len(pending["offset"]) != len(slots):
                raise ValueError("Each sampled learner action must have its recorded offset")
            self.behaviour.pending = None
            in_context = pending["context"]
            if np.any(pending["offset"][~in_context] != 0):
                raise ValueError("Exploration offset escaped the declared context")
            for slot, offset, condition in zip(slots, pending["offset"], in_context, strict=True):
                action = self.collector.open[slot][-1]
                if len(action) != 8 or action[3] != actions[slot] or not math.isfinite(float(offset)):
                    raise ValueError("Could not bind the offset to its sampled transition")
                action.extend((float(offset), bool(condition)))
            context_slots = slots[in_context]
            upgrades = actions[context_slots] == UP
            self.counts.update(decisions=len(context_slots), proposed_upgrades=int(upgrades.sum()),
                               biased_decisions=int((pending["offset"] > 0).sum()),
                               unassisted_greedy_upgrades=pending["unassisted_greedy_upgrade"])
            self.context_lobbies.update((context_slots // self.width).tolist())
            self.upgrade_lobbies.update((context_slots[upgrades] // self.width).tolist())
            if len(context_slots):
                self.context_values.append(np.column_stack((
                    pending["offset"][in_context], pending["odds"],
                    pending["raw_probability"], pending["sampling_probability"])))
        elif pending is not None:
            raise ValueError("Unexpected behavior record without a learner action")
        rewards, dones, info = super().step(actions)
        if len(slots):
            accepted = ~info["rejected"][context_slots]
            self.counts["accepted_upgrades"] += int((accepted & upgrades).sum())
        return rewards, dones, info


def one_cohort(model, reference, target_probability, context, cfg, device, bank, seed):
    local = replace(cfg, seed=seed, decisions_per_iter=sys.maxsize)
    collector = baseline.season_collector(local, device)
    behaviour = Behaviour(model.eval(), reference, target_probability, context)
    collector.env = ExplorationLedger(collector, local, behaviour)
    collector.library_seats = baseline.c.MappedSeats(
        collector.env, bank, list(range(cfg.n_games)), [seed] * cfg.n_games)
    collector.filter = baseline.c.action_filter(model, collector.env.n_slots)
    collector.obs = collector.env.observe()
    if (tuple(collector.env.controlled) != (0, *baseline.SEATS)
            or not np.array_equal(np.flatnonzero(collector.learner),
                                  np.arange(0, collector.env.n_slots, baseline.c.WIDTH))):
        raise ValueError("Learner or recorded-seat assignment changed")
    episodes, _ = collector.collect(behaviour)
    ledger = collector.env
    if (len(episodes) != cfg.n_games or len(ledger.completed) != cfg.n_games or ledger.active.any()
            or any(collector.open) or collector.rejected or collector.dropped or collector.n_forced
            or collector.n_actions != sum(len(steps) for steps, _ in episodes) or behaviour.pending is not None):
        raise ValueError("Every episode-zero trajectory must complete without forced or rejected actions")
    for (steps, rank), (_, native_rank, reward) in zip(episodes, ledger.completed, strict=True):
        if (not steps or not 1 <= rank <= 8 or rank != native_rank or not np.isclose(reward, ppo.linear_reward(rank))
                or not np.isclose(steps[-1][6], reward) or any(s[6] for s in steps[:-1])):
            raise ValueError("Exploration changed the normal terminal placement reward")
    if ledger.counts["proposed_upgrades"] != ledger.counts["accepted_upgrades"]:
        raise ValueError("Native engine disagreed with the sampled upgrade accounting")
    ledger.counts.update(context_lobbies=len(ledger.context_lobbies), upgrade_lobbies=len(ledger.upgrade_lobbies),
                         recorded_turns=sum(len(m) for m in collector.library_seats.given.values()))
    if not ledger.counts["recorded_turns"]:
        raise ValueError("Missing normal recorded opponents")
    return episodes, ledger.counts, ledger.context_values


def collect(model, reference, target_probability, context, cfg, device, bank, start, quota):
    old.stage1.set_seed(start)
    episodes, counts, profiles = [], Counter(), []
    collected = cohorts = 0
    while collected < quota:
        seed = start + cohorts * COHORT_STRIDE
        if seed + cfg.n_games > start + UPDATE_STRIDE:
            raise ValueError("Exhausted disjoint cohort seed window")
        rows, metrics, values = one_cohort(model, reference, target_probability, context, cfg, device, bank, seed)
        episodes.extend(rows)
        counts.update(metrics)
        profiles.extend(values)
        collected += sum(len(t) for t, _ in rows)
        cohorts += 1
    batch = ppo.build_batch(episodes, cfg.gamma, cfg.lam)
    offsets = np.array([s[8] for steps, _ in episodes for s in steps], dtype=np.float32)
    contexts = np.array([s[9] for steps, _ in episodes for s in steps], dtype=bool)
    ranks = Counter(rank for _, rank in episodes)
    if (len(batch["act"]) != collected or not np.isfinite(batch["logp"]).all()
            or not np.all(batch["mask"][np.arange(collected), batch["act"]])
            or not np.all(batch["train_pi"] == 1) or not np.isfinite(offsets).all()
            or (offsets < 0).any() or (offsets > (MAX_OFFSET if target_probability else 0)).any()
            or (offsets[~contexts] != 0).any() or int(contexts.sum()) != counts["decisions"]):
        raise ValueError("Exploration transition, action support or likelihood audit failed")
    selected = np.random.default_rng(start).choice(collected, quota, replace=False)
    batch = {k: v[selected] for k, v in batch.items()}
    batch["feats"] = np.column_stack((batch["feats"].astype(np.float32), offsets[selected]))
    batch["context"] = contexts[selected]
    details = {}
    if profiles:
        values = np.concatenate(profiles)
        for name, val in zip(("offset", "unassisted_log_odds", "unassisted_probability", "behavior_probability"),
                             values.T, strict=True):
            details[name] = dict(min=float(val.min()), median=float(np.median(val)),
                                 mean=float(val.mean()), max=float(val.max()))
    coverage = dict(cohorts=cohorts, collected=collected, target_probability=target_probability, context=dict(counts),
                    place_counts={str(k): v for k, v in ranks.items()}, context_profile=details)
    return {k: torch.from_numpy(v) for k, v in batch.items()}, coverage


def update(models, opts, batches, cfg, device, rollout_seed):
    quota = len(batches["A"]["act"])
    if len(batches["B"]["act"]) != quota or quota % cfg.minibatch:
        raise ValueError("Both PPO arms require the same whole-minibatch quota")
    order = torch.randperm(quota, generator=torch.Generator().manual_seed(rollout_seed))
    views = {a: TrainingView(model) for a, model in models.items()}
    steps = []
    for mb in order.split(cfg.minibatch):
        stats = {}
        for a in BRANCHES:
            batch = batches[a]
            row, _ = paired.gradients(views[a], opts[a], batch, mb, cfg, device)
            context = batch["context"][mb]
            offsets = batch["feats"][mb, -1]
            row.update(context_decisions=int(context.sum()), biased_decisions=int((offsets > 0).sum()),
                       context_upgrades=int((context & (batch["act"][mb] == UP)).sum()))
            stats[a] = row
        if any(v["kl"] > cfg.target_kl for v in stats.values()):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            return steps, dict(kl={a: v["kl"] for a, v in stats.items()}, attempted=len(steps) + 1)
        for opt in opts.values():
            opt.step()
        steps.append(stats)
    return steps, None


def inputs(context):
    import evaluate_post_triple37 as trial

    _, bank, _, paths, reference = trial.inputs()
    cfgs = {s: paired.config(s, TARGET) for s in SEEDS}
    files = {Path(__file__), *(Path(inspect.getfile(obj)) for obj in
             (baseline, paired, ppo, storage, trial, baseline.season_collector, baseline.CheckedFirstEpisode,
              baseline.c.MappedSeats, baseline.c.MappedSeats.__bases__[0], baseline.c.action_filter))}
    spec = dict(
        build=reference["build"], native=reference["native"], branches=list(BRANCHES), parent_budget=PARENT_BUDGET,
        new_budget_per_branch=TARGET, parent_sha256={str(s): p[1] for s, p in paths.items()}, seeds=SEEDS,
        configs={str(s): asdict(cfg) for s, cfg in cfgs.items()}, replay_banks=reference["replay_banks"],
        rollout_cohort=COHORT, rollout_cohort_stride=COHORT_STRIDE, rollout_update_stride=UPDATE_STRIDE,
        source_sha256={p.name: sha(p) for p in sorted(files)},
        exploration=dict(branch_A_target_probability=0, branch_B_target_probability_by_boundary=SCHEDULE,
                         max_logit_offset=MAX_OFFSET, purchase_reserve_gold=RESERVE, exported_policy_bias=0,
                         context=context, common_context="Legal ordinary tier-one recruit decision in turns "
                                 "5–8, with a legal non-upgrade alternative.",
                         context_rules={
                             "post-buy": "A visible golden minion on the current hand page and at least three "
                                         "gold remaining after upgrade. Uses no history of how the golden was acquired.",
                             "pre-buy": "A legal shop purchase of a visible normal minion for which the learner "
                                        "has exactly two visible normal copies on board or current hand page. "
                                        "Enough gold to pay for both upgrade and the shop purchase at its shown price.",
                         }),
        method="Use the frozen parent log odds to calibrate B's bounded action logit offset. Save the exact "
               "detached offset with each sampled decision and reuse it in the current masked distribution "
               "for PPO likelihoods, entropy and KL. Same seven turn-keyed training recorded seats, fresh "
               "normal starts, original PPO losses and rewards for both arms. Neither branch trains on replay "
               "state preferences or holdout material. The last 20k effective decisions in both arms have "
               "zero offset. Export ordinary policy weights with no sampling wrapper.",
        interpretation="Coverage pilot for almost-never-sampled upgrades. Decision opportunities, sampled and "
                       "accepted actions, unassisted log odds and probabilities are reported. Outcome gains "
                       "require an independent normal-start evaluation.")
    return spec, cfgs, bank, paths


class PilotPair:
    def __init__(self, seed, spec, cfg, bank, source, device):
        self.seed, self.cfg, self.bank, self.device = seed, cfg, bank, device
        self.context = spec["exploration"]["context"]
        self.path = ROOT / f"seed-{seed}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.identity = old.hash_json([spec, seed])
        path, self.parent_sha = source
        self.parent = baseline.c.load_policy(path, device).requires_grad_(False)
        self.models = {a: baseline.c.load_policy(path, device) for a in BRANCHES}
        self.opts = {a: old.adamw(m, cfg) for a, m in self.models.items()}
        self.history = []
        self.used = self.steps = 0
        self.restored = None
        receipts = sorted(self.path.glob("gen-*.json"), reverse=True)
        for receipt in receipts:
            try:
                meta = baseline.read(receipt)
                file = receipt.with_suffix(".pt")
                old.expect_sha(file, meta["sha256"])
            except (OSError, KeyError, ValueError):
                continue
            state = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            if (state["identity"] != meta["identity"] or self.identity != meta["identity"]
                    or state["parent_sha256"] != self.parent_sha or state["used"] != meta["added_ppo"]):
                raise ValueError("Paired exploration checkpoint lineage mismatch")
            self.history, self.used, self.steps = state["history"], state["used"], state["steps"]
            for a in BRANCHES:
                self.models[a].load_state_dict(state["models"][a])
                self.opts[a].load_state_dict(state["optimizers"][a])
            self.restored = meta
            break
        if receipts and not self.restored:
            raise ValueError("No intact paired exploration generation")
        if (self.used != sum(row["used"] for row in self.history)
                or not 0 <= self.used <= TARGET or self.steps * cfg.minibatch != self.used
                or any(row["seed"] != SEEDS[seed] + i * UPDATE_STRIDE
                       or row["used"] != len(row["steps"]) * cfg.minibatch for i, row in enumerate(self.history))):
            raise ValueError("Paired exploration checkpoint counters disagree")
        self.check_steps()

    def check_steps(self):
        for a, opt in self.opts.items():
            if (any(g["lr"] != self.cfg.lr for g in opt.param_groups)
                    or self.steps and int(opt.state[self.models[a].card.projection]["step"]) != self.steps
                    or not self.steps and opt.state):
                raise ValueError(f"Exploration AdamW step or learning rate mismatch in {a}")

    @property
    def next_seed(self):
        return SEEDS[self.seed] + UPDATE_STRIDE * len(self.history)

    def publish(self):
        progress = dict(seed=self.seed, target=TARGET, ppo_decisions=self.used, optimizer_steps=self.steps,
                        next_rollout_seed=self.next_seed, parent_sha256=self.parent_sha, identity=self.identity,
                        zero_offset_ppo=sum(row["used"] for row in self.history if row["target_probability"]["B"] == 0))
        storage.save_json(self.path / "progress.json", progress)
        storage.save_json(OUT / f"seed-{self.seed}-progress.json", progress)
        for i, row in enumerate(self.history, 1):
            file = self.path / "updates" / f"{i:05d}.json"
            if not file.exists() or baseline.read(file) != row:
                storage.save_json(file, row)
        if self.used != TARGET:
            return
        if progress["zero_offset_ppo"] != 20_000:
            raise ValueError("The exploration pilot did not complete its full zero-offset tail")
        for a, model in self.models.items():
            path = ROOT / a / f"seed-{self.seed}" / f"policy-{PARENT_BUDGET + TARGET}.pt"
            blob = old.stage1.policy_blob(model, PARENT_BUDGET + TARGET)
            if not path.exists():
                storage.durable(path, lambda f: torch.save(blob, f))
            disk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if (disk.keys() != blob.keys() or disk["ppo_decisions"] != PARENT_BUDGET + TARGET
                    or any(not torch.equal(value.detach().cpu(), disk["model"][key])
                           for key, value in model.state_dict().items())):
                raise ValueError("Exploration export differs from the unassisted learner")
            receipt = dict(arm=a, seed=self.seed, identity=self.identity, added_ppo=TARGET,
                           cumulative_ppo=PARENT_BUDGET + TARGET, parent_sha256=self.parent_sha,
                           policy_sha256=sha(path), optimizer_steps=self.steps, exported_policy_bias=0,
                           zero_offset_ppo=TARGET if a == "A" else progress["zero_offset_ppo"])
            storage.freeze(path.parent / "final.json", receipt)
            storage.freeze(OUT / f"{a}-{self.seed}-final.json", receipt)

    def advance(self):
        tick = time.monotonic()
        end, target_probability = next((end, v) for end, v in SCHEDULE if end > self.used)
        quota, seed = min(QUOTA, end - self.used), self.next_seed
        targets = dict(A=0.0, B=target_probability)
        batches, coverage = {}, {}
        for a in BRANCHES:
            batches[a], coverage[a] = collect(self.models[a], self.parent, targets[a], self.context, self.cfg, self.device,
                                               self.bank, seed, quota)
        steps, stop = update(self.models, self.opts, batches, self.cfg, self.device, seed)
        if not steps:
            raise ValueError(f"Fresh paired exploration failed the initial KL check at rollout {seed}: {stop}")
        used = len(steps) * self.cfg.minibatch
        self.history.append(dict(seed=seed, target_probability=targets, used=used, quota=quota, stop=stop, steps=steps,
                                 cohorts={a: v["cohorts"] for a, v in coverage.items()}, rollout=coverage,
                                 total_seconds=time.monotonic() - tick))
        self.used += used
        self.steps += len(steps)
        self.check_steps()
        file = self.path / f"gen-{len(self.history):06d}.pt"
        payload = dict(identity=self.identity, parent_sha256=self.parent_sha, used=self.used, steps=self.steps,
                       history=self.history, models={a: m.state_dict() for a, m in self.models.items()},
                       optimizers={a: o.state_dict() for a, o in self.opts.items()})
        storage.durable(file, lambda f: torch.save(payload, f))
        storage.save_json(file.with_suffix(".json"), dict(identity=self.identity, sha256=sha(file), added_ppo=self.used))
        self.publish()
        for stale in sorted(self.path.glob("gen-*.json"), reverse=True)[2:]:
            stale.unlink()
            stale.with_suffix(".pt").unlink(missing_ok=True)
        print(f"{self.seed}: {self.used:,} PPO per arm, B reference target {target_probability:.1%}, "
              f"B accepted {coverage['B']['context']['accepted_upgrades']} upgrades in "
              f"{coverage['B']['context']['decisions']} contexts, KL stop {stop}", flush=True)


def run(mode, max_rounds, context):
    ROOT.mkdir(parents=True, exist_ok=True)
    with run_lock(ROOT), run_lock(storage.PARENT / "supervisor"):
        torch.set_num_threads(3)
        spec, cfgs, bank, paths = inputs(context)
        storage.freeze(ROOT / "training-protocol.json", spec)
        storage.freeze(OUT / "training-protocol.json", spec)
        if mode == "prepare":
            print("Frozen reward-neutral exploration A/B with 40,000 PPO decisions per arm and seed.", flush=True)
            return
        device = torch.device("cpu" if mode == "resume-check" else "cuda")
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.78)
        pairs = [PilotPair(s, spec, cfgs[s], bank, paths[s], device) for s in SEEDS]
        if mode == "resume-check":
            if any(not p.restored for p in pairs):
                raise ValueError("Missing committed paired checkpoint for cross-process resume")
            storage.save_json(OUT / "resume-check.json", {str(p.seed): dict(
                checkpoint=p.restored, next_rollout_seed=p.next_seed, optimizer_steps=p.steps) for p in pairs})
            print("Both exploration pairs restored with matched optimizer and sampler counters.", flush=True)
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
        done = all(n == TARGET for n in counts.values())
        storage.save_json(ROOT / "state.json", dict(state="complete" if done else "paused",
                                                   counts=counts, target=TARGET, utc=storage.now()))


def smoke():
    """Prove exact behavior-logp replay, context gates, unchanged support and the zero-offset path."""
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.zeros(L.N_ACTIONS))
            with torch.no_grad():
                self.logits[UP] = -18

        def forward(self, feats, cards, mask):
            return (self.logits.expand_as(mask).masked_fill(~mask, -torch.inf),
                    feats[:, 0], feats.new_zeros((len(mask), 8)))

    torch.set_num_threads(1)
    torch.manual_seed(37)
    f = torch.zeros(5, L.OBS_FLOATS)
    cards = torch.zeros(5, L.OBS_CARDS, dtype=torch.long)
    mask = torch.zeros(5, L.N_ACTIONS, dtype=torch.bool)
    mask[:, [L.A_END, UP, L.A_BUY]] = True
    f[:, [0, 7, 10, 11, PENDING]] = torch.tensor([0.3, 0.7, 1/6, 0.4, 1.0])
    f[:, HAND.start + 1] = 1
    f[0, HAND.start + GOLDEN_ITEM] = 1
    cards[:, HAND_IDS.start] = 37
    cards[1:, BOARD_IDS.start] = 37
    cards[1:, SHOP_IDS.start] = 37
    f[1:, [SHOP.start + 1, SHOP.start + 2]] = torch.tensor([1.0, 0.6])
    f[2, 7] = 0.6
    f[3, 0] = 0.45
    mask[4, UP] = False
    assert eligible(f, cards, mask, "post-buy").tolist() == [True, False, False, False, False]
    assert eligible(f, cards, mask, "pre-buy").tolist() == [False, True, False, False, False]
    learner, reference = Fixture(), Fixture().eval().requires_grad_(False)
    device = torch.device("cpu")
    for mode, expected, requested in (("post-buy", 0, 0.05), ("pre-buy", 1, 0.025)):
        policy = Behaviour(learner, reference, requested, mode)
        act, old_logp, _ = ppo.act(policy, f.numpy(), cards.numpy(), mask.numpy(), device, False)
        offset = torch.from_numpy(policy.pending["offset"])
        assert offset.nonzero().flatten().tolist() == [expected] and 0 < offset[expected] <= MAX_OFFSET
        assert abs(policy.pending["sampling_probability"].item() - requested) < 1e-7
        padded = torch.column_stack((f, offset))
        logits = TrainingView(learner)(padded, cards, mask)[0]
        new_logp = F.log_softmax(logits, -1).gather(1, torch.from_numpy(act)[:, None]).squeeze(1)
        torch.testing.assert_close(new_logp.detach(), torch.from_numpy(old_logp), atol=0, rtol=0)
        assert torch.equal(logits.isfinite(), mask)
        assert new_logp.requires_grad and not offset.requires_grad
        no_bias = Behaviour(learner, reference, 0.0, mode)
        bare = learner(f, cards, mask)[0]
        torch.testing.assert_close(no_bias(f, cards, mask)[0], bare, atol=0, rtol=0)
        zero_padded = torch.column_stack((f, torch.zeros(len(f))))
        torch.testing.assert_close(TrainingView(learner)(zero_padded, cards, mask)[0], bare, atol=0, rtol=0)
    cfg = replace(paired.config(19001, TARGET), minibatch=5, micro_batch=2)
    models = {a: Fixture() for a in BRANCHES}
    opts = {a: old.adamw(net, cfg) for a, net in models.items()}
    batches = {}
    for a, target in (("A", 0), ("B", TARGET_PROBABILITY)):
        behavior = Behaviour(models[a], reference, target, "pre-buy")
        action, logp, value = ppo.act(behavior, f.numpy(), cards.numpy(), mask.numpy(), device, False)
        offset = torch.from_numpy(behavior.pending["offset"])
        batches[a] = dict(feats=torch.column_stack((f, offset)), cards=cards, mask=mask,
                          act=torch.from_numpy(action), logp=torch.from_numpy(logp), ret=torch.from_numpy(value),
                          adv=torch.linspace(-1, 1, len(f)), place=torch.arange(len(f)),
                          context=torch.from_numpy(behavior.pending["context"]))
    steps, stop = update(models, opts, batches, cfg, device, 37)
    assert len(steps) == 1 and stop is None
    assert steps[0]["A"]["biased_decisions"] == 0 and steps[0]["B"]["biased_decisions"] == 1
    assert all(int(opts[a].state[models[a].logits]["step"]) == 1 and steps[0][a]["kl"] < 1e-7 for a in BRANCHES)
    print("CPU fixture passed for both contexts: unchanged support, 5% and 2.5% calibration, exact "
          "old-logp replay, zero-bias parity and one matched AdamW step.", flush=True)


def smoke_native(context):
    """Check the real CPU collector without updating a policy or writing a checkpoint."""
    torch.set_num_threads(1)
    _, cfgs, bank, paths = inputs(context)
    seed = next(iter(SEEDS))
    device = torch.device("cpu")
    model = baseline.c.load_policy(paths[seed][0], device)
    ref = baseline.c.load_policy(paths[seed][0], device).requires_grad_(False)
    cfg = replace(cfgs[seed], n_games=2, threads=1)
    old.stage1.set_seed(SEEDS[seed] - UPDATE_STRIDE)
    episodes, counts, _ = one_cohort(model, ref, TARGET_PROBABILITY, context, cfg, device, bank,
                                    SEEDS[seed] - UPDATE_STRIDE)
    assert all(len(step) == 10 for steps, _ in episodes for step in steps)
    print(f"CPU native collector completed {len(episodes)} lobbies and "
          f"{sum(len(s) for s, _ in episodes)} verified transitions: {dict(counts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "smoke-native", "prepare", "train", "resume-check"))
    parser.add_argument("--context", choices=("post-buy", "pre-buy"), default="post-buy")
    parser.add_argument("--max-rounds", type=int)
    args = parser.parse_args()
    if args.max_rounds is not None and (args.mode != "train" or args.max_rounds < 1):
        parser.error("--max-rounds needs a positive number in train mode")
    if args.mode == "smoke":
        smoke()
    elif args.mode == "smoke-native":
        smoke_native(args.context)
    else:
        run(args.mode, args.max_rounds, args.context)
