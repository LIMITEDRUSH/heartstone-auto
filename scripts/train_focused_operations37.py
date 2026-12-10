"""Scale the frozen 37.2 PPO recipe with or without targeted native warm starts."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import inspect
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import evaluate_post_triple37 as field
import train_midgame_ab37 as base
from train_stage_a import run_lock


c, old, storage, ppo = base.c, base.old, base.storage, base.ppo
np, torch, sha = base.np, base.torch, base.sha
ROOT = base.ROOT.parent / "focused-operations-ab-v1"
OUT = base.OUT.parent / "focused-operations-ab-v1"
BANK = OUT / "root-bank"
SEEDS = {19001: 2_128_000_000, 29003: 2_138_000_000}
BRANCHES, START = base.BRANCHES, base.START
MILESTONES = (500_000, 1_000_000, 2_000_000)
TARGET = MILESTONES[-1]
QUOTA, COHORT, COHORT_STRIDE, UPDATE_STRIDE = base.QUOTA, base.COHORT, base.COHORT_STRIDE, base.UPDATE_STRIDE
FAMILIES = ("post_upgrade", "post_triple", "protected_transition")
SEED_MASK = (1 << 64) - 1
MIX64 = c.direct.audit.splitmix64
ROOT_FIELDS = ("feature_sha256", "cards_sha256", "native_mask_sha256", "effective_mask_sha256")
MINIBATCH = 2500
MAX_UPDATES = TARGET // MINIBATCH


def unmix(z):
    """Inverse of the native SplitMix64 function, for exact source-lobby exclusion."""
    def undo_shift(original, width):
        value = original
        for offset in range(width, 64, width):
            value ^= original >> offset
        return value

    y = undo_shift(z, 31) * pow(0x94D049BB133111EB, -1, 1 << 64) & SEED_MASK
    y = undo_shift(y, 27) * pow(0xBF58476D1CE4E5B9, -1, 1 << 64) & SEED_MASK
    return (undo_shift(y, 30) - 0x9E3779B97F4A7C15) & SEED_MASK


def scheduled(native_seed):
    raw = unmix(unmix(native_seed))
    for lane in range(COHORT):
        cohort_base = raw ^ MIX64(lane)
        for base_seed in SEEDS.values():
            step, offset = divmod(cohort_base - base_seed, UPDATE_STRIDE)
            if 0 <= step < MAX_UPDATES and offset % COHORT_STRIDE == 0 and offset + COHORT <= UPDATE_STRIDE:
                return True
    return False


def verify_windows():
    lower = sorted(SEEDS.values())
    span = UPDATE_STRIDE * MAX_UPDATES
    if (any(a + span > b for a, b in zip(lower, lower[1:]))
            or lower[-1] + span > 2**31
            or len({MIX64(lane) >> 31 for lane in range(COHORT)}) != COHORT
            or COHORT > COHORT_STRIDE):
        raise ValueError("Native seed reservations are not disjoint under the actual lane-seed function")


def cfg_for(seed):
    cfg = base.config(seed)
    if (cfg.n_games != COHORT or cfg.minibatch != MINIBATCH or cfg.epochs != 1 or cfg.level_curve
            or cfg.move_cost or cfg.placement_utility or cfg.combat_coef or cfg.anchor_coef):
        raise ValueError("Expected the frozen ordinary PPO objective and single-epoch minibatches")
    return replace(cfg, iterations=TARGET // QUOTA)


def load_bank(reference):
    original = BANK / "manifest.json"
    state_path, protocol_path = BANK / "states.json.gz", BANK / "protocol.json"
    stable = sha(original)
    manifest = base.read(original)
    old.expect_sha(state_path, manifest["archive_sha256"])
    old.expect_sha(protocol_path, manifest["protocol_sha256"])
    if (manifest["schema_version"] != 1 or manifest["role"] != "train" or manifest["build"] != reference["build"]
            or manifest["native"] != reference["native"] or manifest["weights"] != reference["weights"]
            or manifest["train_bank"] != reference["replay_banks"]["warmstart"]):
        raise ValueError("Wrong train-only warm-state release")
    archive = c.read_gz(state_path)
    items = manifest["items"]
    if (len({m["id"] for m in items}) != len(items) or set(archive) != {m["id"] for m in items}
            or len({m["native_seed"] for m in items}) != len(items)):
        raise ValueError("Expected separate episode-zero source lobbies for the focused state bank")
    all_native = manifest["all_native_seeds"]
    if (len(set(all_native)) != len(all_native) or not {m["native_seed"] for m in items} <= set(all_native)
            or any(type(s) is not int or not 0 <= s <= SEED_MASK or scheduled(s) for s in all_native)):
        raise ValueError("Focused bank reuses a source lobby or intersects the reserved training seed domain")
    for m in items:
        snapshot = base.foundation.fork.rerandomized_data(archive[m["id"]], m, 0)
        native = snapshot["native"]
        game = native["game"]
        if (native["index"] != 0 or len(native["finished"]) != c.WIDTH or native["finished"][0]
                or game["seed"] != m["native_seed"] or not 3 <= m["root"]["turn"] <= 8
                or len(game["players"]) != c.WIDTH or game["players"][0]["pending"]
                or game["players"][0]["tier"] != m["root"]["tier"] or any(not m[k] for k in ROOT_FIELDS)):
            raise ValueError(f"Focused snapshot is not a verified ordinary unfinished native root: {m['id']}")
    by_family = {name: tuple(m for m in items if m["family"] == name) for name in FAMILIES}
    if (sum(map(len, by_family.values())) != len(items)
            or min(map(len, by_family.values())) < COHORT * 3 // 10 // len(FAMILIES)):
        raise ValueError("Need six independent warm starts in each locked family for a balanced cohort")
    if sha(original) != stable:
        raise ValueError("Focused bank manifest changed during validation")
    meta = dict(manifest_sha256=stable, archive_sha256=manifest["archive_sha256"],
                protocol_sha256=manifest["protocol_sha256"], counts={k: len(v) for k, v in by_family.items()},
                native_seeds=sorted(m["native_seed"] for m in items), all_native_seeds=sorted(all_native))
    return by_family, archive, meta


def inputs():
    verify_windows()
    engine, bank, _, paths, reference = field.inputs()
    by_family, archive, warm_meta = load_bank(reference)
    dependencies = (base, field, base.foundation, ppo, storage, base.season_collector,
                    base.CheckedFirstEpisode, c.MappedSeats, c.MappedSeats.__bases__[0], c.action_filter)
    files = {Path(__file__), *(Path(inspect.getfile(x)) for x in dependencies)}
    spec = dict(
        native=engine.build_info()["source_hash"], build=engine.game_version(), branches=list(BRANCHES),
        parent_budget=START, new_budget_per_branch=TARGET, milestones=MILESTONES,
        parent_sha256={str(s): v[1] for s, v in paths.items()}, seeds=SEEDS,
        configs={str(s): asdict(cfg_for(s)) for s in SEEDS}, warm_bank=warm_meta,
        replay_banks=reference["replay_banks"], roster="Seat zero is the only learner. Seats 1–7 use keyed "
            "unscaled board draws from the same training bank in both branches.",
        rollout_cohort=COHORT, rollout_cohort_stride=COHORT_STRIDE, rollout_update_stride=UPDATE_STRIDE,
        max_update_windows=MAX_UPDATES, source_sha256={p.name: sha(p) for p in sorted(files)},
        warm_start="A is 100% fresh-start. Every complete B cohort has exactly 42 fresh starts and 18 "
                   "native warm starts, six independent roots per family, sampled and assigned uniformly "
                   "by a fixed hash-keyed rule before outcomes. Hidden native RNG words and future replay "
                   "draw keys are refreshed using the inherited state loader. No forced learner decisions.",
        comparison="The two branches use ordinary stochastic PPO and equal effective accepted decisions, "
                   "whole-episode GAE, terminal linear placement, and AdamW step counts at each milestone. "
                   "Native seed windows share equal sampling rules across arms. Checkpoint only after a "
                   "complete accepted update, count only minibatches actually consumed before a KL stop, "
                   "and retain the latest two atomically committed generations per arm.",
        scope="Training replay bank and trained parent receipts only. No evaluation or sealed holdout "
              "assets are inputs to this driver.")
    return spec, bank, by_family, archive, paths


def assignment(arm, n, seed, by_family):
    if arm == "A":
        return {}
    amount = n * 3 // 10
    if amount % len(FAMILIES):
        raise ValueError("Every warm family needs the same number of lanes")
    rng = np.random.default_rng(base.foundation.keyed("focused-operations-v1", "assignment", seed))
    lanes = sorted(rng.choice(n, amount, replace=False).tolist())
    rows = [by_family[family][i] for family in FAMILIES
            for i in rng.choice(len(by_family[family]), amount // len(FAMILIES), replace=False)]
    rng.shuffle(rows)
    return dict(zip(lanes, rows, strict=True))


def one_cohort(arm, model, cfg, device, bank, by_family, archive, start):
    local = replace(cfg, seed=start, decisions_per_iter=sys.maxsize)
    collector = base.season_collector(local, device)
    env = collector.env = base.TerminalLedger(collector.env, local)
    collector.library_seats = c.MappedSeats(env, bank, list(range(cfg.n_games)), [start] * cfg.n_games)
    collector.filter = c.action_filter(model, env.n_slots)
    if tuple(env.controlled) != (0, *base.SEATS) or not np.array_equal(
            np.flatnonzero(collector.learner), np.arange(0, env.n_slots, c.WIDTH)):
        raise ValueError("Only seat zero may use the learner in our full recorded field")
    native_seeds = [c.orjson.loads(env.save(lane))["game"]["seed"] for lane in range(cfg.n_games)]
    if set(native_seeds) != c.direct.audit.episode_seeds(start, cfg.n_games, cfg.n_games):
        raise ValueError("Boot rollouts do not use the expected independent source seed schedule")
    assigned = assignment(arm, cfg.n_games, start, by_family)
    obs = base.restore_roots(collector, assigned, archive, start)
    warm_start = {lane: (ppo.store_features(obs["features"][lane * c.WIDTH]), obs["cards"][lane * c.WIDTH].copy())
                  for lane in assigned}
    episodes, _ = collector.collect(model)
    ledger = env.completed
    if (len(episodes) != cfg.n_games or len(ledger) != len(episodes) or any(collector.open) or env.active.any()
            or collector.rejected or collector.dropped or collector.n_forced
            or collector.n_actions != sum(len(steps) for steps, _ in episodes)
            or len({lane for lane, _, _ in ledger}) != cfg.n_games):
        raise ValueError("Complete legal native episode-zero terminals are required for the learner")
    labels, counts, keys, trace = [], {k: Counter() for k in ("cold", *FAMILIES)}, Counter(), hashlib.sha256()
    for (steps, rank), (lane, terminal_rank, reward) in zip(episodes, ledger, strict=True):
        if (not steps or rank != terminal_rank or not 1 <= rank <= 8 or not np.isclose(reward, ppo.linear_reward(rank))
                or not np.isclose(steps[-1][6], reward) or any(s[6] for s in steps[:-1]) or any(s[7] for s in steps)):
            raise ValueError("PPO trajectory reward or action ownership differs from the native terminal ledger")
        item = assigned.get(lane)
        origin = item["family"] if item else "cold"
        if item:
            f, cards = warm_start[lane]
            if not np.array_equal(steps[0][0], f) or not np.array_equal(steps[0][1], cards):
                raise ValueError("Warm game first learner action did not use the verified native observation")
            keys[item["id"]] += 1
        labels.append(np.full(len(steps), ("cold", *FAMILIES).index(origin), dtype=np.uint8))
        counts[origin].update(starts=1, collected=len(steps), voluntary_upgrade=int(any(s[3] == 3 for s in steps)),
                              tier3_reached=int(any(float(s[0][10]) >= 0.49 for s in steps)))
        counts[origin][f"rank_{rank}"] += 1
        trace.update(c.canonical([lane, rank, origin, item["id"] if item else None, [s[3] for s in steps]]))
    injected = sum(len(v) for v in collector.library_seats.given.values())
    if not injected:
        raise ValueError("Recorded seats were not injected")
    return episodes, np.concatenate(labels), counts, keys, injected, trace.hexdigest()


def sample(arm, model, cfg, device, bank, families, archive, start, quota):
    model.eval()
    trajectories, tags, trace = [], [], []
    counts = {k: Counter() for k in ("cold", *FAMILIES)}
    total = injected = 0
    items = Counter()
    while total < quota:
        seed = start + len(tags) * COHORT_STRIDE
        if seed + cfg.n_games > start + UPDATE_STRIDE:
            raise ValueError("Rolled beyond the disjoint update seed schedule")
        rows, origin, tally, chosen, givens, digest = one_cohort(
            arm, model, cfg, device, bank, families, archive, seed)
        trajectories.extend(rows)
        tags.append(origin)
        trace.append(digest)
        total += len(origin)
        injected += givens
        for k, v in tally.items():
            counts[k].update(v)
        items.update(chosen)
    return trajectories, np.concatenate(tags), counts, items, injected, trace


def update(arm, model, optimizer, cfg, device, data, seed, quota):
    started = time.monotonic()
    old.stage1.set_seed(seed)
    episodes, origin, counts, items, injections, traces = sample(arm, model, cfg, device, *data, seed, quota)
    batch = ppo.build_batch(episodes, cfg.gamma, cfg.lam)
    del episodes
    if (len(batch["act"]) != len(origin) or not np.all(batch["mask"][np.arange(len(origin)), batch["act"]])
            or not np.all(batch["train_pi"] == 1) or not np.isfinite(batch["logp"]).all()):
        raise ValueError("PPO received an invalid, forced or unlogged learner action")
    sampled = np.random.default_rng(seed).choice(len(origin), quota, replace=False)
    batch = {k: v[sampled] for k, v in batch.items()}
    permutations = []
    randperm = torch.randperm

    def remember(*args, **kwargs):
        order = randperm(*args, **kwargs)
        permutations.append(order.detach().cpu().numpy().copy())
        return order

    sample_seconds = time.monotonic() - started
    model.train()
    with patch.object(torch, "randperm", remember):
        metrics = ppo.ppo_update(model, optimizer, batch, cfg, device)
    used = int(metrics["updates"]) * cfg.minibatch
    if (metrics["skipped"] or len(permutations) != 1 or len(permutations[0]) != quota
            or not 0 < used <= quota or not all(np.isfinite(v) for v in metrics.values())):
        raise ValueError("Cannot account for accepted upstream PPO AdamW minibatches")
    minibatch_indices = permutations[0][:used]
    accepted = origin[sampled[minibatch_indices]]
    for i, (k, tally) in enumerate(counts.items()):
        member = accepted == i
        tally["ppo_used"] = int(member.sum())
        tally["ppo_tier3_plus"] = int((member & (batch["feats"][minibatch_indices, 10] >= 0.49)).sum())
    games = sum(t["starts"] for t in counts.values())
    if (games != cfg.n_games * len(traces) or len(origin) != sum(t["collected"] for t in counts.values())
            or used != sum(t["ppo_used"] for t in counts.values())
            or any(counts[f]["starts"] != (0 if arm == "A" else games // 10) for f in FAMILIES)):
        raise ValueError("PPO's effective sample or balanced native start exposure ledgers disagree")
    return dict(seed=seed, quota=quota, used=used, collected=len(origin), games=games, cohorts=len(traces),
                starts={k: dict(v) for k, v in counts.items()}, warm_items=dict(items), injections=injections,
                cohort_trace_sha256=traces, ppo=metrics, sample_seconds=sample_seconds,
                total_seconds=time.monotonic() - started)


class Branch:
    """Use the midgame runner's atomic generation receipt with focused exposure accounting."""
    def __init__(self, arm, seed, spec, data, source, device):
        self.arm, self.seed, self.device, self.data = arm, seed, device, data
        self.cfg = cfg_for(seed)
        self.path = ROOT / arm / f"seed-{seed}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.parent = source[1]
        self.identity = old.hash_json([spec, arm, seed])
        self.model = c.load_policy(source[0], device)
        self.optimizer = old.adamw(self.model, self.cfg)
        self.state = dict(iteration=0, ppo_decisions=0, collected_decisions=0, games=0, optimizer_steps=0,
                          next_rollout_seed=SEEDS[seed], active_seconds=0.0,
                          starts={k: {} for k in ("cold", *FAMILIES)}, warm_items={}, injections=0)
        self.restored = None
        generations = sorted(self.path.glob("gen-*.json"), reverse=True)
        for receipt in generations:
            file = receipt.with_suffix(".pt")
            try:
                meta = base.read(receipt)
                old.expect_sha(file, meta["sha256"])
            except (OSError, ValueError, KeyError):
                continue
            blob = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            self.state = blob["status"]
            if (blob["identity"] != self.identity or meta["identity"] != self.identity
                    or blob["parent_sha256"] != self.parent
                    or blob["ppo_decisions"] != START + self.state["ppo_decisions"]
                    or meta["added_ppo"] != self.state["ppo_decisions"]):
                raise ValueError("Focused generation identity, parent or decisions differ")
            self.model.load_state_dict(blob["model"])
            self.optimizer.load_state_dict(blob["optimizer"])
            self.restored = meta
            break
        if generations and not self.restored:
            raise ValueError("No intact focused training generation")
        self.validate()

    def validate(self):
        s = self.state
        if (s["ppo_decisions"] != self.cfg.minibatch * s["optimizer_steps"]
                or not 0 <= s["iteration"] <= s["optimizer_steps"] <= MAX_UPDATES
                or s["next_rollout_seed"] != SEEDS[self.seed] + UPDATE_STRIDE * s["iteration"]
                or sum(t.get("ppo_used", 0) for t in s["starts"].values()) != s["ppo_decisions"]
                or sum(t.get("starts", 0) for t in s["starts"].values()) != s["games"]
                or sum(t.get("collected", 0) for t in s["starts"].values()) != s["collected_decisions"]
                or any(g["lr"] != self.cfg.lr for g in self.optimizer.param_groups)
                or not s["optimizer_steps"] and self.optimizer.state
                or s["optimizer_steps"] and int(self.optimizer.state[self.model.card.projection]["step"])
                != s["optimizer_steps"]):
            raise ValueError("Focused branch seed windows, exposures or AdamW counters disagree")
        count = 0 if self.arm == "A" else s["games"] // 10
        if any(s["starts"][f].get("starts", 0) != count for f in FAMILIES):
            raise ValueError("Focused family exposures do not reconcile to exact cohort starts")

    def publish(self):
        s = self.state
        net_added = s["ppo_decisions"]
        progress = dict(arm=self.arm, seed=self.seed, target=TARGET, identity=self.identity,
                        parent_sha256=self.parent, **{k: v for k, v in s.items() if k != "last_update"})
        storage.save_json(self.path / "progress.json", progress)
        storage.save_json(OUT / f"{self.arm}-{self.seed}-progress.json", progress)
        if s["iteration"]:
            storage.save_json(self.path / "updates" / f'{s["iteration"]:05d}.json', s["last_update"])
        if net_added not in MILESTONES:
            return
        total = START + net_added
        policy = self.path / f"policy-{total}.pt"
        if not policy.exists():
            storage.durable(policy, lambda stream: torch.save(old.stage1.policy_blob(self.model, total), stream))
        disk = torch.load(policy, map_location="cpu", weights_only=True, mmap=True)
        if disk["ppo_decisions"] != total or any(not torch.equal(v.detach().cpu(), disk["model"][k])
                                                 for k, v in self.model.state_dict().items()):
            raise ValueError("Exported focused policy differs from the committed generation")
        receipt = dict(arm=self.arm, seed=self.seed, added_ppo=net_added, cumulative_ppo=total, identity=self.identity,
                       parent_sha256=self.parent, policy_sha256=sha(policy), optimizer_steps=s["optimizer_steps"],
                       starts=s["starts"], exported_policy_bias=0, collected_decisions=s["collected_decisions"],
                       games=s["games"], updates=s["iteration"], active_seconds=s["active_seconds"])
        storage.freeze(self.path / f"milestone-{total}.json", receipt)
        storage.freeze(OUT / f"{self.arm}-{self.seed}-{net_added}.json", receipt)
        if net_added == TARGET:
            storage.freeze(self.path / "final.json", receipt)
            storage.freeze(OUT / f"{self.arm}-{self.seed}-final.json", receipt)

    def advance(self, through):
        previous = self.state
        upcoming = next(x for x in MILESTONES if x > previous["ppo_decisions"])
        quota = min(QUOTA, through - previous["ppo_decisions"], upcoming - previous["ppo_decisions"])
        row = update(self.arm, self.model, self.optimizer, self.cfg, self.device, self.data,
                     previous["next_rollout_seed"], quota)
        combined = {k: dict(Counter(previous["starts"][k]) + Counter(row["starts"][k])) for k in previous["starts"]}
        items = dict(Counter(previous["warm_items"]) + Counter(row["warm_items"]))
        self.state = dict(iteration=previous["iteration"] + 1, ppo_decisions=previous["ppo_decisions"] + row["used"],
                          optimizer_steps=previous["optimizer_steps"] + row["ppo"]["updates"],
                          next_rollout_seed=previous["next_rollout_seed"] + UPDATE_STRIDE,
                          collected_decisions=previous["collected_decisions"] + row["collected"],
                          games=previous["games"] + row["games"], starts=combined, warm_items=items,
                          injections=previous["injections"] + row["injections"],
                          active_seconds=previous["active_seconds"] + row["total_seconds"], last_update=row)
        self.validate()
        s = self.state
        file = self.path / f'gen-{s["iteration"]:05d}.pt'
        blob = dict(**old.stage1.policy_blob(self.model, START + s["ppo_decisions"]), optimizer=self.optimizer.state_dict(),
                    status=s, identity=self.identity, parent_sha256=self.parent)
        storage.durable(file, lambda stream: torch.save(blob, stream))
        storage.save_json(file.with_suffix(".json"),
                          dict(sha256=sha(file), identity=self.identity, added_ppo=s["ppo_decisions"]))
        self.publish()
        for stale in sorted(self.path.glob("gen-*.json"), reverse=True)[2:]:
            stale.with_suffix(".pt").unlink(missing_ok=True)
            stale.unlink()
        warmed = sum(row["starts"][k]["ppo_used"] for k in FAMILIES)
        print(f"{self.arm}/{self.seed}: {s['ppo_decisions']:,} PPO, warm {warmed}/{row['used']}, "
              f"{row['used']/row['total_seconds']:.0f}/s", flush=True)


def self_check():
    verify_windows()
    for a in (0, 1, 31, 2**31 - 1, 2**63, SEED_MASK, *SEEDS.values()):
        if unmix(MIX64(a)) != a:
            raise ValueError("Native seed inverse does not round-trip")
    for base_seed in SEEDS.values():
        for i, offset in ((0, 0), (1, 64), (MAX_UPDATES - 1, 9920)):
            start = base_seed + i * UPDATE_STRIDE + offset
            if not all(scheduled(s) for s in c.direct.audit.episode_seeds(start, COHORT, COHORT)):
                raise ValueError("A native scheduled window escaped our full-reservation audit")
    for start, n, block in ((2_100_000_000, 256, 256), (2_110_000_000, 256, 256),
                            (2_111_000_000, 256, 256), (2_120_000_000, 256, 32), (2_121_000_000, 128, 32)):
        if any(scheduled(s) for s in c.direct.audit.episode_seeds(start, n, block)):
            raise ValueError("Training reservation intersects a prospective dev/source namespace")
    pool = {f: tuple(dict(id=f"{f}-{i}", family=f) for i in range(32)) for f in FAMILIES}
    for n in (10, COHORT):
        expected = assignment("B", n, next(iter(SEEDS.values())), pool)
        if (len(set(r["id"] for r in expected.values())) != n * 3 // 10
                or Counter(r["family"] for r in expected.values()) != {f: n // 10 for f in FAMILIES}
                or expected != assignment("B", n, next(iter(SEEDS.values())), pool)
                or assignment("A", n, next(iter(SEEDS.values())), pool)):
            raise ValueError("Focused deterministic assignment did not balance isolated family starts")
    print("CPU self-check passed: schedule inversion, 800-window headroom, reserved native-ID isolation "
          "and balanced deterministic family allocation.", flush=True)


def smoke(device, run_sha, bank, families, archive, paths):
    verified = {}
    for seed in SEEDS:
        model = c.load_policy(paths[seed][0], device).eval()
        cfg = replace(cfg_for(seed), n_games=10)
        for arm in BRANCHES:
            started = time.monotonic()
            start = SEEDS[seed] - 20_000
            old.stage1.set_seed(start)
            rows, tags, counts, warm_items, injections, trace = one_cohort(
                arm, model, cfg, device, bank, families, archive, start)
            expected = 0 if arm == "A" else 1
            if (len(rows) != cfg.n_games or len(tags) != sum(v["collected"] for v in counts.values())
                    or any(counts[k]["starts"] != expected for k in FAMILIES)
                    or counts["cold"]["starts"] != cfg.n_games - expected * len(FAMILIES)):
                raise ValueError("Native focused smoke miscounted successful origins or terminal actions")
            key = f"{arm}-{seed}"
            verified[key] = dict(start=start, counts=counts, warm_items=warm_items, injections=injections, trace=trace,
                                 episodes=len(rows), learner_actions=len(tags), seconds=time.monotonic() - started)
            print(f"{device.type} {key}: {len(rows)} legal native terminals, {len(tags)} learner actions, "
                  f"{sum(v['starts'] for k, v in counts.items() if k != 'cold')} warm roots", flush=True)
        del model
    receipt = dict(protocol_sha256=run_sha, device=device.type, episodes=sum(v["episodes"] for v in verified.values()),
                   verified=verified, terminal_reward_verified=True, illegal=0, rejected=0, forced=0)
    storage.freeze(OUT / f"sampler-smoke-{device.type}.json", receipt)


def run(args):
    ROOT.mkdir(parents=True, exist_ok=True)
    with run_lock(ROOT), run_lock(storage.PARENT / "supervisor"):
        torch.set_num_threads(3)
        spec, bank, families, archive, paths = inputs()
        storage.freeze(ROOT / "training-protocol.json", spec)
        protocol_path = OUT / "training-protocol.json"
        storage.freeze(protocol_path, spec)
        run_sha = sha(protocol_path)
        if args.mode == "prepare":
            print(f"Prepared frozen focused training protocol {run_sha}, sources {spec['warm_bank']['counts']}", flush=True)
            return
        device = torch.device(args.device if args.mode == "smoke" else (
            "cpu" if args.mode == "resume-check" else "cuda"))
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.78)
        if args.mode == "smoke":
            receipt = OUT / f"sampler-smoke-{device.type}.json"
            if receipt.exists():
                evidence = base.read(receipt)
                if evidence["protocol_sha256"] != run_sha or evidence["episodes"] != 40:
                    raise ValueError("Existing smoke proof and frozen training protocol disagree")
                print(f"Verified existing {device.type} sampler smoke receipt.", flush=True)
                return
            smoke(device, run_sha, bank, families, archive, paths)
            return
        cuda_smoke = base.read(OUT / "sampler-smoke-cuda.json")
        if cuda_smoke["protocol_sha256"] != run_sha or cuda_smoke["episodes"] != 40:
            raise ValueError("Need same-protocol CUDA sampler smoke")
        data = bank, families, archive
        branches = [Branch(a, seed, spec, data, paths[seed], device) for seed in SEEDS for a in BRANCHES]
        if args.mode == "resume-check":
            if any(not b.restored for b in branches):
                raise ValueError("A cross-process check requires one committed generation in every branch")
            storage.save_json(OUT / "resume-check.json", dict(protocol_sha256=run_sha,
                branches={f"{b.arm}-{b.seed}": dict(generation=b.restored, optimizer_steps=b.state["optimizer_steps"],
                                                  next_rollout_seed=b.state["next_rollout_seed"]) for b in branches}))
            print("A fresh CPU process restored every model, AdamW state, exposure ledger and seed counter.", flush=True)
            return
        for b in branches:
            b.publish()
        counts = lambda: {f"{b.arm}-{b.seed}": b.state["ppo_decisions"] for b in branches}
        commits = 0
        while not (ROOT / "pause.requested").exists():
            if args.max_updates is not None and commits >= args.max_updates:
                break
            b = min(branches, key=lambda x: (x.state["ppo_decisions"], x.seed, x.arm))
            if b.state["ppo_decisions"] >= args.through:
                break
            storage.save_json(ROOT / "state.json", dict(state="training", through=args.through, pid=os.getpid(),
                arm=b.arm, seed=b.seed, counts=counts(), utc=storage.now()))
            b.advance(args.through)
            commits += 1
        status = "milestone_complete" if all(n >= args.through for n in counts().values()) else "paused"
        storage.save_json(ROOT / "state.json", dict(state=status, through=args.through, counts=counts(), utc=storage.now()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("self-check", "prepare", "smoke", "train", "resume-check"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Sampler smoke device.")
    cli.add_argument("--through", type=int, choices=MILESTONES, default=MILESTONES[0], help="Added PPO milestone per branch.")
    cli.add_argument("--max-updates", type=int, help="Stop after this many total committed updates this invocation.")
    args = cli.parse_args()
    if args.max_updates is not None and (args.mode != "train" or args.max_updates < 1):
        cli.error("--max-updates needs a positive commit limit in train mode.")
    self_check() if args.mode == "self-check" else run(args)
