"""Matched 37.2 on-policy PPO with an optional masked action-pair preference loss."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import gzip
import inspect
from itertools import product
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import train_midgame_ab37 as baseline
from train_stage_a import run_lock
from bgagent import layout


storage, old, ppo = baseline.storage, baseline.old, baseline.ppo
ROOT = baseline.ROOT.parent / "triple-action-preference-ab-v1"
OUT = baseline.OUT.parent / "triple-action-preference-ab"
SEEDS = {19001: 1_948_000_000, 29003: 1_958_000_000}
BRANCHES, START = baseline.BRANCHES, baseline.START
QUOTA, COHORT, COHORT_STRIDE, UPDATE_STRIDE = (
    baseline.QUOTA, baseline.COHORT, baseline.COHORT_STRIDE, baseline.UPDATE_STRIDE)
sha, parent = baseline.sha, baseline.parent
ROOT_STEP_KL_CAP = 0.10
LABEL_FIELDS = ("root_id", "native_seed", "preferred_action", "rejected_action", "paired_n",
                "mean_reward_difference", "lower_reward_difference", "upper_reward_difference")


def load_labels(path, minimum):
    """Read one legal, confirmed training decision per independent native lobby."""
    digest = sha(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if data["schema_version"] != 1 or data["split"] != "train" or sha(path) != digest:
        raise ValueError("Expected stable v1 training labels")
    evidence_path = Path(data["evidence_path"])
    if evidence_path.is_absolute():
        raise ValueError("Evidence path must be relative to the label archive")
    old.expect_sha(path.parent / evidence_path, data["evidence_sha256"])
    rows = data["rows"]
    if not rows or len(rows) < minimum:
        raise ValueError(f"Training label bank has {len(rows)} independent roots, need {minimum}")
    ids, seeds, feats, cards, masks, pairs = [], [], [], [], [], []
    for row in rows:
        root_id, seed = row["root_id"], row["native_seed"]
        pair = [row["preferred_action"], row["rejected_action"]]
        f, c, m = row["features"], row["cards"], row["mask"]
        estimate, low, high = (row[key] for key in (
            "mean_reward_difference", "lower_reward_difference", "upper_reward_difference"))
        if (not isinstance(root_id, str) or not root_id or type(seed) is not int or not 0 <= seed < 2**64
                or type(row["paired_n"]) is not int or row["paired_n"] < 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in (low, estimate, high))
                or not 0 < low <= estimate <= high <= 2):
            raise ValueError(f"Invalid independent root or confirmed reward difference for {root_id}")
        if (len(f) != layout.OBS_FLOATS or len(c) != layout.OBS_CARDS or len(m) != layout.N_ACTIONS
                or not all(type(x) in (int, float) and math.isfinite(x) for x in f)
                or not all(type(x) is int and 0 <= x <= layout.N_CARDS for x in c)
                or not all(type(x) is bool for x in m)
                or not all(type(a) is int and 0 <= a < layout.N_ACTIONS and m[a] for a in pair)
                or pair[0] == pair[1]):
            raise ValueError(f"Invalid observation or illegal action pair for {root_id}")
        ids.append(root_id)
        seeds.append(seed)
        feats.append(f)
        cards.append(c)
        masks.append(m)
        pairs.append(pair)
    if len(set(ids)) != len(rows) or len(set(seeds)) != len(rows):
        raise ValueError("Label roots are not independent native lobbies")
    tensors = tuple(torch.tensor(values, dtype=dtype) for values, dtype in zip(
        (feats, cards, masks, pairs), (torch.float32, torch.long, torch.bool, torch.long), strict=True))
    if not torch.isfinite(tensors[0]).all():
        raise ValueError("Nonfinite features after conversion to model input")
    meta = dict(label_sha256=digest, evidence_sha256=data["evidence_sha256"],
                evidence_path=str((path.parent / evidence_path).resolve()),
                root_ids=ids, native_seeds=seeds, rows=len(rows))
    return tensors, meta, rows


def verify_fork_evidence(meta, rows, reference):
    """Recompute the producer's direct-action decision labels from its paired terminal receipts."""
    import report_post_triple37 as report

    evidence_path = Path(meta["evidence_path"])
    folder = evidence_path.parent
    old.expect_sha(evidence_path, meta["evidence_sha256"])
    evidence = baseline.read(evidence_path)
    old.expect_sha(folder / "protocol.json", evidence["protocol_sha256"])
    old.expect_sha(folder / "atomic-plan.json", evidence["atomic_plan_sha256"])
    protocol = baseline.read(folder / "protocol.json")
    if (evidence["schema_version"] != 1 or evidence["split"] != "train"
            or any(evidence[k] != protocol[k] for k in ("native", "weights", "train_bank"))
            or evidence["weights"] != reference["weights"] or evidence["native"] != reference["native"]
            or protocol["build"] != reference["build"]
            or evidence["train_bank"] != reference["replay_banks"]["warmstart"]):
        raise ValueError("The matched action evidence did not use the frozen training-only sources")
    for name, digest in protocol["source_sha256"].items():
        old.expect_sha(Path(report.__file__).with_name(name), digest)
    for name, digest in evidence["raw_receipts"].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Fork receipt is outside its evidence archive")
        old.expect_sha(path, digest)
    roots, native_seeds = {}, set()
    audit = baseline.c.direct.audit
    for phase, seed in product(("pilot", "confirm"), SEEDS):
        path = folder / phase / f"roots-{seed}.json"
        old.expect_sha(path, evidence["source_manifests"][phase][str(seed)])
        manifest = baseline.read(path)
        expected_start = protocol["phases"][phase]["starts"][str(seed)]
        expected_ids = audit.episode_seeds(expected_start, protocol["halls_per_seed_phase"],
                                           protocol["halls_per_seed_phase"])
        ids = set(manifest["all_native_seeds"])
        if (manifest["protocol_sha256"] != evidence["protocol_sha256"] or manifest["hall_batch_seed"] != expected_start
                or ids != expected_ids or native_seeds & ids or any(
                    m["native_seed"] != audit.splitmix64(audit.splitmix64(expected_start ^ audit.splitmix64(m["hall"])))
                    or m["native_seed"] not in ids for m in manifest["items"])):
            raise ValueError("Fork manifests reuse a source lobby or disagree with the native source schedule")
        native_seeds.update(ids)
        roots[phase, seed] = manifest["items"]
    picks = baseline.read(folder / "atomic-plan.json")
    if picks["protocol_sha256"] != evidence["protocol_sha256"]:
        raise ValueError("Atomic shortlist belongs to another fork plan")
    confirm = [m for seed in SEEDS for m in roots["confirm", seed]]
    by_id = {m["id"]: m for m in confirm}
    with patch.object(report, "OUT", folder):
        table = report.table_for(evidence["protocol_sha256"], "confirm", roots)
        atomic = report.atomic_results(evidence["protocol_sha256"], confirm, picks["selected"])
    if atomic != evidence["atomic"]:
        raise ValueError("Atomic effects and signed tests differ from the actual paired terminal receipts")
    futures = protocol["phases"]["confirm"]["futures"]
    accepted = {e["root_id"]: e for e in atomic if e["accepted"]}
    counts = Counter(e["direction"] for e in accepted.values())
    if (dict(counts) != evidence["accepted_direction_counts"] or set(counts) != {"up", "defer"}
            or set(accepted) != {r["root_id"] for r in rows}):
        raise ValueError(f"Need both confirmed action directions on independent training roots, got {dict(counts)}")
    for row in rows:
        root = by_id[row["root_id"]]
        result = accepted[row["root_id"]]
        if (any(row[k] != result[k] for k in LABEL_FIELDS)
                or any(row[k] != root["observation"][k] for k in ("features", "cards", "mask"))
                or any(result[k] != root[k] for k in ("feature_sha256", "cards_sha256", "effective_mask_sha256"))):
            raise ValueError(f"Label differs from frozen observation or trial result: {row['root_id']}")
        for profile in report.PROFILES:
            direction = result["direction"]
            screen = report.ranked_margins(table, root, futures[:4], direction, profile)
            confirmation = report.ranked_margins(table, root, futures[4:], direction, profile)
            if (screen.mean() < 0.25 or (screen > 0).sum() < 2 or confirmation.mean() < 0.5
                    or min(x.mean() for x in np.split(confirmation, 2)) <= 0):
                raise ValueError(f"Label failed the independent continuation checks: {row['root_id']}/{profile}")
    return dict(direction_counts=dict(counts), protocol_sha256=evidence["protocol_sha256"],
                source_lobbies=len(native_seeds), raw_receipts=len(evidence["raw_receipts"]))


def config(seed, target):
    cfg = baseline.config(seed)
    if cfg.epochs != 1 or cfg.anchor_coef or cfg.combat_coef or cfg.minibatch < 2:
        raise ValueError("Expected the standard one-epoch three-head PPO configuration")
    return replace(cfg, iterations=math.ceil(target / cfg.decisions_per_iter))


def inputs(args):
    import evaluate_post_triple37 as trial

    configs = {s: config(s, args.target) for s in SEEDS}
    if any(args.target % cfg.minibatch for cfg in configs.values()):
        raise ValueError("Target must be a positive multiple of the original PPO minibatch size")
    labels, label_meta, rows = load_labels(args.labels, args.min_labels)
    foundation = baseline.foundation
    _, bank, _, paths, reference = trial.inputs()
    ref_path = foundation.OUT / "protocol.json"
    parents = {str(s): paths[s][1] for s in SEEDS}
    label_meta["verification"] = verify_fork_evidence(label_meta, rows, reference)
    exam = baseline.read(foundation.OUT / "exam-manifest.json")
    overlap = set(label_meta["native_seeds"]) & {m["native_seed"] for m in exam["items"]}
    if overlap:
        raise ValueError("Training labels reuse lobbies from the 36-question development exam")
    modules = (baseline, foundation, ppo, storage, old.stage1, trial)
    dependencies = (baseline.season_collector, baseline.CheckedFirstEpisode, baseline.c.MappedSeats,
                    baseline.c.MappedSeats.__bases__[0], baseline.c.action_filter)
    source_files = {Path(__file__), *(Path(inspect.getfile(obj)) for obj in (*modules, *dependencies))}
    spec = dict(
        native=reference["native"], build=reference["build"], branches=list(BRANCHES),
        parent_budget=START, new_budget_per_branch=args.target, parent_sha256=parents, seeds=SEEDS,
        configs={str(s): asdict(cfg) for s, cfg in configs.items()}, rollout_cohort=COHORT,
        rollout_cohort_stride=COHORT_STRIDE, rollout_update_stride=UPDATE_STRIDE,
        replay_banks=reference["replay_banks"], foundation_protocol_sha256=sha(ref_path),
        development_operations_manifest_sha256=sha(foundation.OUT / "exam-manifest.json"),
        labels=label_meta, source_sha256={p.name: sha(p) for p in sorted(source_files)},
        minimum_training_labels=args.min_labels, preference_weight=args.preference_weight,
        preference_batch=args.preference_batch, preference_step_root_kl_cap=ROOT_STEP_KL_CAP,
        contrast={"A": "standard PPO", "B": "standard PPO plus masked pair logistic loss"},
        sampling="Both arms start fresh with the same source seeds, recorded training bank, seven keyed seats, "
                 "action filter and terminal reward. Each policy samples its own actions. GAE uses whole episodes "
                 "and each batch uniformly samples decisions without replacement.",
        optimizer="Identical fresh AdamW and matched accepted PPO optimizer steps and decisions. "
                  "If either arm's pre-step PPO KL exceeds target, discard remaining decisions in both arms "
                  "and collect fresh paired cohorts. Neither arm uses the KL-exceeding minibatch.",
        auxiliary="B only. Uniform distinct training roots per accepted minibatch. Binary logistic loss "
                  "on the preferred minus alternative full-mask logits. No auxiliary optimizer steps, reward changes, "
                  "or off-policy samples in PPO. B is monitored with exact post-step KL over full legal "
                  "actions at sampled label roots. The current paired round is uncommitted if that KL exceeds its cap.")
    return spec, configs, bank, labels


def collect(model, cfg, device, bank, start, quota, label_seeds):
    old.stage1.set_seed(start)
    with patch.object(baseline, "DEVICE", device):
        episodes, origin, coverage, _, _, _, injections, cohorts = baseline.multi_collect(
            "A", model, cfg, bank, (), {}, start, quota)
    seed_ids = baseline.c.direct.audit.episode_seeds
    native_seeds = set()
    for k in range(cohorts):
        current = seed_ids(start + k * COHORT_STRIDE, cfg.n_games, cfg.n_games)
        if current & (label_seeds | native_seeds):
            raise ValueError("Reused first-episode PPO lobby or action-label lobby")
        native_seeds.update(current)
    batch = ppo.build_batch(episodes, cfg.gamma, cfg.lam)
    n = len(batch["act"])
    if (origin.any() or n != len(origin) or not np.all(batch["mask"][np.arange(n), batch["act"]])
            or not np.all(batch["train_pi"] == 1) or not np.isfinite(batch["logp"]).all()):
        raise ValueError("Expected only valid behavior-policy actions with their sampled log-probabilities")
    picked = np.random.default_rng(start).choice(n, quota, replace=False)
    tensors = {key: torch.from_numpy(value[picked]) for key, value in batch.items()}
    return tensors, dict(cohorts=cohorts, collected=n, coverage=coverage["cold"], injections=injections)


def preference_forward(model, labels, idx, device):
    f, cards, mask, pair = (t[idx].to(device) for t in labels)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(f, cards, mask)[0]
    chosen = logits.gather(1, pair)
    margin = chosen[:, 0].float() - chosen[:, 1].float()
    return logits, mask, pair, margin


@torch.no_grad()
def preference_profile(model, labels, root_ids, device):
    model.eval()
    logits, _, pair, margins = preference_forward(model, labels, slice(None), device)
    probs = F.softmax(logits, -1)
    pair_probs = probs.gather(1, pair).cpu().tolist()
    return {key: dict(preferred_probability=pp[0], alternative_probability=pp[1],
                      upgrade_probability=pu, greedy_action=action, pair_log_odds=margin)
            for key, pp, pu, action, margin in zip(root_ids, pair_probs, probs[:, layout.A_UPGRADE].cpu().tolist(),
                logits.argmax(1).cpu().tolist(), margins.cpu().tolist(), strict=True)}


def gradients(model, optimizer, batch, mb, cfg, device, labels=None, label_idx=None, weight=0.0):
    """The original three-head PPO losses and minibatch advantage normalization."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    adv_mb = batch["adv"][mb]
    adv_mean = adv_mb.mean().to(device)
    adv_std = (adv_mb.std() + 1e-8).to(device)
    label_logp = None
    stats = dict.fromkeys(("pg", "vf", "ent", "aux", "kl", "clipfrac"), 0.0)
    for ix in mb.split(cfg.micro_batch):
        def tensor(key, dtype=None):
            return batch[key][ix].to(device, dtype)

        w = len(ix) / len(mb)
        mask = tensor("mask")
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, value, place = model(tensor("feats", torch.float32), tensor("cards"), mask)
        logp_all = F.log_softmax(logits, -1)
        logp = logp_all.gather(1, tensor("act")[:, None]).squeeze(-1)
        ratio = (logp - tensor("logp")).exp()
        adv = (tensor("adv") - adv_mean) / adv_std
        pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        vf = 0.5 * (value - tensor("ret")).square().mean()
        ent = -(logp_all.exp() * logp_all.masked_fill(~mask, 0.0)).sum(-1).mean()
        aux = F.cross_entropy(place, tensor("place"))
        ((pg + cfg.vf_coef * vf - cfg.ent_coef * ent + cfg.aux_coef * aux) * w).backward()
        with torch.no_grad():
            kl = ((ratio - 1) - ratio.log()).mean()
            clipfrac = ((ratio - 1).abs() > cfg.clip).float().mean()
            for key, val in zip(stats, (pg, vf, ent, aux, kl, clipfrac), strict=True):
                stats[key] += val.item() * w
    if labels is not None:
        logits, _, _, margin = preference_forward(model, labels, label_idx, device)
        loss = F.softplus(-margin).mean()
        (weight * loss).backward()
        label_logp = F.log_softmax(logits.detach(), -1)
        stats.update(preference_loss=loss.item(), preference_margin=margin.mean().item(),
                     preference_agreement=(margin > 0).float().mean().item())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    stats["grad_norm"] = norm.item()
    if not all(math.isfinite(v) for v in stats.values()):
        raise ValueError(f"Nonfinite PPO or preference gradient: {stats}")
    return stats, label_logp


def paired_steps(models, optimizers, batches, cfg, device, labels, label_count, weight, seed):
    n = len(batches["A"]["act"])
    if len(batches["B"]["act"]) != n or n % cfg.minibatch:
        raise ValueError("PPO batches must have the same whole-minibatch decision count")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    label_rng = np.random.default_rng(np.random.SeedSequence([seed, 37, 2]))
    history = []
    for mb in order.split(cfg.minibatch):
        chosen = label_rng.choice(len(labels[0]), min(label_count, len(labels[0])), replace=False)
        a, _ = gradients(models["A"], optimizers["A"], batches["A"], mb, cfg, device)
        b, old_label_logp = gradients(models["B"], optimizers["B"], batches["B"], mb, cfg, device,
                                      labels=labels, label_idx=chosen, weight=weight)
        stats = dict(A=a, B=b)
        if any(s["kl"] > cfg.target_kl for s in stats.values()):
            stop = dict(kl={a: row["kl"] for a, row in stats.items()}, attempted=len(history) + 1)
            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)
            return history, stop
        for opt in optimizers.values():
            opt.step()
        with torch.no_grad():
            logits, legal, _, _ = preference_forward(models["B"], labels, chosen, device)
            label_logp = F.log_softmax(logits, -1)
            change = (old_label_logp - label_logp).masked_fill(~legal, 0)
            label_kl = (old_label_logp.exp() * change).sum(-1).clamp_min(0)
            b["post_step_root_kl_mean"], b["post_step_root_kl_max"] = label_kl.mean().item(), label_kl.max().item()
        if not math.isfinite(b["post_step_root_kl_max"]) or b["post_step_root_kl_max"] > ROOT_STEP_KL_CAP:
            raise ValueError(f"Uncommitted paired round at rollout {seed}: B root KL {b['post_step_root_kl_max']} "
                             f"exceeded {ROOT_STEP_KL_CAP}")
        history.append(dict(ppo=stats, labels=chosen.tolist()))
    return history, None


class PairRun:
    """Commit both branches together so a restart cannot change their PPO exposure."""

    def __init__(self, seed, spec, cfg, bank, labels, device):
        self.seed, self.spec, self.cfg = seed, spec, cfg
        self.bank, self.labels, self.device = bank, labels, device
        self.label_seeds = set(spec["labels"]["native_seeds"])
        self.path = ROOT / f"seed-{seed}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.identity = old.hash_json([spec, seed])
        source, self.parent_sha = parent(seed)
        if self.parent_sha != spec["parent_sha256"][str(seed)]:
            raise ValueError("Parent checkpoint differs from the frozen run protocol")
        self.models = {a: baseline.c.load_policy(source, device) for a in BRANCHES}
        self.opts = {a: old.adamw(m, cfg) for a, m in self.models.items()}
        self.status = dict(iteration=0, ppo_decisions=0, optimizer_steps=0,
                           next_rollout_seed=SEEDS[seed], history=[])
        self.restored = None
        receipts = sorted(self.path.glob("gen-*.json"), reverse=True)
        for receipt in receipts:
            path = receipt.with_suffix(".pt")
            try:
                meta = baseline.read(receipt)
                old.expect_sha(path, meta["sha256"])
            except (OSError, KeyError, ValueError):
                continue
            if meta["identity"] != self.identity:
                raise ValueError("Paired checkpoint protocol identity changed")
            obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            self.status = obj["status"]
            if (obj["identity"] != self.identity or obj["parent_sha256"] != self.parent_sha
                    or self.status["ppo_decisions"] != meta["added_ppo"]):
                raise ValueError("Paired checkpoint receipt or lineage mismatch")
            for a in BRANCHES:
                self.models[a].load_state_dict(obj["arms"][a]["model"])
                self.opts[a].load_state_dict(obj["arms"][a]["optimizer"])
            self.restored = meta
            break
        if receipts and self.restored is None:
            raise ValueError("No recoverable paired checkpoint")
        if not receipts and device.type == "cuda":
            ids = self.spec["labels"]["root_ids"]
            self.status["initial_label_profile"] = preference_profile(self.models["A"], labels, ids, device)
        self.validate()

    def validate(self):
        s = self.status
        if (s["iteration"] != len(s["history"])
                or s["next_rollout_seed"] != SEEDS[self.seed] + UPDATE_STRIDE * s["iteration"]
                or s["ppo_decisions"] != self.cfg.minibatch * s["optimizer_steps"]
                or not 0 <= s["ppo_decisions"] <= self.spec["new_budget_per_branch"]
                or sum(u["used"] for u in s["history"]) != s["ppo_decisions"]
                or any(u["seed"] != SEEDS[self.seed] + UPDATE_STRIDE * i
                       or u["used"] != len(u["steps"]) * self.cfg.minibatch
                       for i, u in enumerate(s["history"]))):
            raise ValueError("Paired checkpoint decision or sampler counters disagree")
        for a, opt in self.opts.items():
            if (not all(g["lr"] == self.cfg.lr for g in opt.param_groups)
                    or not s["optimizer_steps"] and opt.state
                    or s["optimizer_steps"] and int(opt.state[self.models[a].card.projection]["step"])
                    != s["optimizer_steps"]):
                raise ValueError(f"AdamW step or learning rate mismatch for {a}")

    def publish(self):
        s = self.status
        progress = {k: v for k, v in s.items() if k != "history"}
        progress.update(seed=self.seed, identity=self.identity, parent_sha256=self.parent_sha,
                        target=self.spec["new_budget_per_branch"], restored=self.restored)
        storage.save_json(self.path / "progress.json", progress)
        storage.save_json(OUT / f"seed-{self.seed}-progress.json", progress)
        for i, row in enumerate(s["history"], 1):
            path = self.path / "updates" / f"{i:05d}.json"
            if not path.exists() or baseline.read(path) != row:
                storage.save_json(path, row)
        if progress["ppo_decisions"] != progress["target"]:
            return
        for a, model in self.models.items():
            budget = START + s["ppo_decisions"]
            home = ROOT / a / f"seed-{self.seed}"
            policy = home / f"policy-{budget}.pt"
            if not policy.exists():
                storage.durable(policy, lambda stream: torch.save(old.stage1.policy_blob(model, budget), stream))
            blob = torch.load(policy, map_location="cpu", weights_only=True, mmap=True)
            if (blob["ppo_decisions"] != budget or any(
                    not torch.equal(t.detach().cpu(), blob["model"][k]) for k, t in model.state_dict().items())):
                raise ValueError(f"Published policy disagrees with paired generation for {a}")
            final = dict(arm=a, seed=self.seed, added_ppo=s["ppo_decisions"], cumulative_ppo=budget,
                         policy_sha256=sha(policy), parent_sha256=self.parent_sha, identity=self.identity,
                         optimizer_steps=s["optimizer_steps"])
            storage.freeze(home / "final.json", final)
            storage.freeze(OUT / f"{a}-{self.seed}-final.json", final)

    def advance(self):
        started = time.monotonic()
        s = self.status
        start = s["next_rollout_seed"]
        quota = min(QUOTA, self.spec["new_budget_per_branch"] - s["ppo_decisions"])
        batches, samples = {}, {}
        for a in BRANCHES:
            batches[a], samples[a] = collect(self.models[a], self.cfg, self.device, self.bank,
                                            start, quota, self.label_seeds)
        if s["iteration"] == 0 and any(not torch.equal(v, batches["B"][k]) for k, v in batches["A"].items()):
            raise ValueError("Identical initial policies and rollout seeds did not produce identical trajectories")
        sample_seconds = time.monotonic() - started
        iterations, stop = paired_steps(
            self.models, self.opts, batches, self.cfg, self.device, self.labels,
            self.spec["preference_batch"], self.spec["preference_weight"], start)
        used = len(iterations) * self.cfg.minibatch
        if used == 0:
            raise ValueError(f"Fresh paired rollouts failed the initial KL check at seed {start}: {stop}")
        counts = Counter(self.spec["labels"]["root_ids"][i] for step in iterations for i in step["labels"])
        profiles = {a: preference_profile(model, self.labels, self.spec["labels"]["root_ids"], self.device)
                    for a, model in self.models.items()}
        row = dict(seed=start, quota=quota, used=used, discarded=quota - used, steps=iterations, stop=stop,
                   cohorts={a: item["cohorts"] for a, item in samples.items()}, rollout=samples,
                   label_exposure=dict(counts), label_profile=profiles,
                   sample_seconds=sample_seconds, total_seconds=time.monotonic() - started)
        self.status = dict(iteration=s["iteration"] + 1, optimizer_steps=s["optimizer_steps"] + len(iterations),
                           ppo_decisions=s["ppo_decisions"] + used, next_rollout_seed=start + UPDATE_STRIDE,
                           initial_label_profile=s["initial_label_profile"], history=[*s["history"], row])
        self.validate()
        path = self.path / f'gen-{self.status["iteration"]:06d}.pt'
        payload = dict(identity=self.identity, parent_sha256=self.parent_sha, status=self.status,
                       arms={a: dict(model=self.models[a].state_dict(), optimizer=self.opts[a].state_dict())
                             for a in BRANCHES})
        storage.durable(path, lambda stream: torch.save(payload, stream))
        storage.save_json(path.with_suffix(".json"), dict(identity=self.identity, sha256=sha(path),
                                                        added_ppo=self.status["ppo_decisions"]))
        self.publish()
        for receipt in sorted(self.path.glob("gen-*.json"), reverse=True)[2:]:
            receipt.unlink()
            receipt.with_suffix(".pt").unlink(missing_ok=True)
        print(f"{self.seed}: {self.status['ppo_decisions']:,} PPO per arm, "
              f"{len(iterations)} paired steps, {len(counts)} labeled roots, KL stop {stop}", flush=True)


def run(args):
    ROOT.mkdir(parents=True, exist_ok=True)
    with run_lock(ROOT), run_lock(storage.PARENT / "supervisor"):
        torch.set_num_threads(3)
        spec, configs, bank, labels = inputs(args)
        storage.freeze(ROOT / "training-protocol.json", spec)
        storage.freeze(OUT / "training-protocol.json", spec)
        if args.mode == "prepare":
            print(f"Frozen matched plan for {spec['labels']['rows']} independent labeled roots.", flush=True)
            return
        device = torch.device("cpu" if args.mode == "resume-check" else "cuda")
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.78)
        pairs = [PairRun(s, spec, configs[s], bank, labels, device) for s in SEEDS]
        if args.mode == "resume-check":
            if any(not pair.restored for pair in pairs):
                raise ValueError("Each seed must have a committed pair before the cross-process resume check")
            proof = {str(p.seed): dict(checkpoint=p.restored, optimizer_steps=p.status["optimizer_steps"],
                                      next_rollout_seed=p.status["next_rollout_seed"]) for p in pairs}
            storage.save_json(OUT / "resume-check.json", proof)
            print("Restored both pairs with equal optimizer counters and intact rollout ledgers.", flush=True)
            return
        for pair in pairs:
            pair.publish()
        remaining = list(pairs)
        iterations = 0
        while remaining and not (ROOT / "pause.requested").exists():
            if args.max_rounds is not None and iterations >= args.max_rounds:
                break
            pair = min(remaining, key=lambda p: (p.status["ppo_decisions"], p.seed))
            if pair.status["ppo_decisions"] >= args.target:
                break
            pair.advance()
            iterations += 1
            remaining = [p for p in pairs if p.status["ppo_decisions"] < args.target]
        counts = {str(p.seed): p.status["ppo_decisions"] for p in pairs}
        done = all(n == args.target for n in counts.values())
        storage.save_json(ROOT / "state.json", dict(state="complete" if done else "paused",
                                                   counts=counts, target=args.target, utc=storage.now()))


def smoke():
    """Exercise masking, PPO parity, paired accounting and KL rejection on a CPU fixture."""
    from copy import deepcopy

    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = torch.nn.Linear(3, 4)
            self.v = torch.nn.Linear(3, 1)
            self.place = torch.nn.Linear(3, 8)

        def forward(self, feats, cards, mask, combat=False):
            return (self.pi(feats).masked_fill(~mask, -torch.inf),
                    self.v(feats).squeeze(-1), self.place(feats))

    torch.set_num_threads(1)
    torch.manual_seed(37)
    device = torch.device("cpu")
    model = Fixture()
    cfg = replace(baseline.config(19001), minibatch=8, micro_batch=3, lr=0.002,
                  target_kl=0.05, max_grad_norm=100)
    seed = 217
    f = torch.rand(8, 3)
    cards = torch.zeros((8, 2), dtype=torch.long)
    mask = torch.ones((8, 4), dtype=torch.bool)
    mask[:, 3] = False
    actions = torch.arange(8) % 3
    with torch.no_grad():
        logits, val, _ = model(f, cards, mask)
        logp = F.log_softmax(logits, -1).gather(1, actions[:, None]).squeeze(1)
    batch = dict(feats=f, cards=cards, mask=mask, act=actions, logp=logp,
                 ret=val + 0.3, adv=torch.linspace(-0.5, 0.5, 8), place=torch.arange(8))
    labels = (f[:3], cards[:3], mask[:3], torch.tensor([[0, 1]] * 3))
    ref = deepcopy(model)
    ref_opt = old.adamw(ref, cfg)
    models = {a: deepcopy(model) for a in BRANCHES}
    opts = {a: old.adamw(m, cfg) for a, m in models.items()}
    torch.manual_seed(seed)
    stock = ppo.ppo_update(ref, ref_opt, {k: v.numpy() for k, v in batch.items()}, cfg, device)
    history, stop = paired_steps(models, opts, dict(A=batch, B=batch), cfg, device, labels, 3, 0.05, seed)
    assert stock["updates"] == len(history) == 1 and stop is None
    for k, v in ref.state_dict().items():
        torch.testing.assert_close(models["A"].state_dict()[k], v, atol=1e-7, rtol=1e-6)
    with torch.no_grad():
        loss_a = F.softplus(-preference_forward(models["A"], labels, [0, 1, 2], device)[3]).mean()
        loss_b = F.softplus(-preference_forward(models["B"], labels, [0, 1, 2], device)[3]).mean()
    assert loss_b < loss_a
    root_kl = history[0]["ppo"]["B"]["post_step_root_kl_max"]
    assert 0 <= root_kl <= ROOT_STEP_KL_CAP
    for a in BRANCHES:
        assert int(opts[a].state[models[a].pi.weight]["step"]) == 1
    weights_before = {a: deepcopy(m.state_dict()) for a, m in models.items()}
    history, stop = paired_steps(models, opts, dict(A=batch, B={**batch, "logp": logp - 1}),
                                 cfg, device, labels, 3, 0.05, seed)
    assert not history and stop["kl"]["A"] <= cfg.target_kl < stop["kl"]["B"]
    for a in BRANCHES:
        assert int(opts[a].state[models[a].pi.weight]["step"]) == 1
        for k, v in models[a].state_dict().items():
            torch.testing.assert_close(v, weights_before[a][k], atol=0, rtol=0)
    print("CPU fixture passed: branch A matched upstream PPO, branch B lowered pair loss, "
          "both used one AdamW step, and an asymmetric KL stop changed neither.")
    print(f"Fixture pair loss A={loss_a.item():.6f}, B={loss_b.item():.6f}; B post-step root KL={root_kl:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "prepare", "train", "resume-check"))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--target", type=int, help="New effective PPO decisions per arm and seed.")
    parser.add_argument("--preference-weight", type=float, default=0.025)
    parser.add_argument("--preference-batch", type=int, default=24)
    parser.add_argument("--min-labels", type=int, default=1)
    parser.add_argument("--max-rounds", type=int, help="Pause after this many committed paired updates this invocation.")
    options = parser.parse_args()
    if options.mode == "smoke":
        smoke()
    else:
        if (options.labels is None or options.target is None or options.target < 1 or options.min_labels < 1
                or not math.isfinite(options.preference_weight) or options.preference_weight <= 0
                or not 1 <= options.preference_batch <= baseline.config(19001).micro_batch
                or options.max_rounds is not None and options.max_rounds < 1):
            parser.error("Need labels, a positive PPO target and valid preference parameters.")
        run(options)
