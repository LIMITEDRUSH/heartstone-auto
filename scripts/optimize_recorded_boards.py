"""Fine-tune the frozen A1 policy using observed, unscaled solo opponent boards."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import orjson
import torch
import taverngym
from bgagent.evaluation import _choose
from bgagent.filters import ActionFilter
from bgagent.library import Difficulty, LibrarySeats, inject
from bgagent.model import TavernNet
from bgagent.policy import model_config_from
from bgagent.ppo import TrainConfig, Trainer
from bgagent.replay import Board, EntryBuilder, Minion
from bgagent.rules import rules_config

from train_stage_a import repair_metrics, run_lock, weights_hash, write_json


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path.home() / ".local/share/heartstone-stage-a"
PARENT = ROOT / "results/stage-a/policy.pt"
PARENT_SHA = "7f5bb7fd1c1a5e8a34a6886ec08bd2b8fa4b22ed5c20f0001f5ff1895e5ad2f9"
INDEX = STAGE / "real-board-downloads/opponents-index.jsonl.gz"
if not INDEX.is_file():
    INDEX = ROOT / "results/real-board-downloads/opponents-index.jsonl.gz"
UPDATES = (12, 24, 36, 48)
VALID_SEED, TEST_SEED = 41_000_000, 42_000_000
BATCH_SIZE = 32


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_recordings(source):
    if taverngym.game_version() != "36.6.3.253932" or sha(PARENT) != PARENT_SHA:
        raise ValueError("Engine version or frozen A1 fingerprint mismatch")
    catalog = {x["id"]: x for x in json.loads(taverngym.catalog_json()) if x["kind"] == "minion"}
    builder = EntryBuilder()
    # These two flags are not captured by either local parser. Keep their native printed values.
    builder.tag_mask &= ~(builder.kw_bit["WINDFURY"] | builder.kw_bit["MEGA_WINDFURY"])
    groups = defaultdict(list)
    rejects = Counter()
    with gzip.open(INDEX, "rb") as f:
        for line in f:
            r = orjson.loads(line)
            if r["source"] != source or r["mode"] != "solo":
                continue
            if r["timing"] != "end_of_first_visible_combat_setup_block":
                raise ValueError("Unexpected snapshot phase")
            if not r["tier"]:
                rejects["missing tavern tier"] += 1
                continue
            cards = sorted(r["minions"], key=lambda x: x["position"])
            if any(not catalog.get(m["card_id"], {}).get("implemented") for m in cards):
                rejects["unsupported minion"] += 1
                continue
            if [m["position"] for m in cards] != list(range(1, len(cards) + 1)):
                raise ValueError("Unexpected board positions")
            minions = []
            expected = []
            for m in cards:
                d = catalog[m["card_id"]]
                normal = d["normal_id"] or m["card_id"]
                actual = catalog[normal]["golden_id"] if m["golden"] else normal
                if not actual or not catalog.get(actual, {}).get("implemented"):
                    break
                expected.append(catalog[actual]["cid"])
                minions.append(Minion(normal, m["attack"], m["health"], m["golden"], m["keywords"]))
            if len(minions) != len(cards):
                rejects["unavailable golden variant"] += 1
                continue
            e = builder.entry(Board(r["turn"], "opponent", r["hero"], r["tier"], minions))
            if not e or [m["card"] for m in e["board"]] != expected:
                raise ValueError("Card conversion changed identity or board order")
            for obs, sim in zip(minions, e["board"], strict=True):
                if (sim["atk"], sim["hp"], sim["golden"]) != (obs.atk, obs.hp, obs.golden):
                    raise ValueError("Engine changed observed minion stats")
            groups[r["game"]].append(e)
    return groups, rejects


def prepare_data(run):
    groups, rejects = load_recordings("netease-hsar")
    ids = sorted(groups, key=lambda k: hashlib.sha256(("real-boards-v1/" + k).encode()).digest())
    n = len(ids)
    cuts = (int(0.7 * n), int(0.85 * n))
    split = {"train": ids[:cuts[0]], "validation": ids[cuts[0]:cuts[1]], "test": ids[cuts[1]:]}
    banks, summary = {}, {}
    for name, games in split.items():
        by_turn = defaultdict(list)
        for game in games:
            for entry in groups[game]:
                by_turn[entry["turn"]].append(entry)
        banks[name] = dict(by_turn)
        summary[name] = {"game_ids": games, "games": len(games), "rows": sum(map(len, by_turn.values())),
                         "rows_by_turn": {k: len(v) for k, v in sorted(by_turn.items())}}
    spec = {"engine": taverngym.game_version(), "index_sha256": sha(INDEX), "a1_sha256": sha(PARENT),
            "source": "local solo HSAR, visible pre-combat setup, complete tier and implemented cards",
            "rejected_local_solo_rows": rejects, "splits": summary, "iterations": list(UPDATES),
            "decisions_per_iteration": 16_384, "train_seed": 40_000_000,
            "validation_seed": VALID_SEED, "test_seed": TEST_SEED, "validation_games_per_task": 64,
            "test_games_per_task": 256, "selection": "lowest mean recorded-board validation placement; earlier on tie",
            "train_seats": "4 learners, 2 recorded-board seats, 2 native bots; control: 4 learners, 4 bots",
            "evaluation": "one greedy seat vs 7 recorded-board seats or 7 bots, fixed per-game/turn/seat draws",
            "board_sampling": "uniform by turn, no scaling, nearest recorded turn if absent; no hidden data"}
    path = run / "protocol.json"
    if path.exists() and json.loads(path.read_bytes()) != json.loads(json.dumps(spec)):
        raise ValueError("Existing run has a different protocol")
    write_json(path, spec)
    return banks


class RecordedSeats(LibrarySeats):
    """Use keyed draws so a different trajectory cannot change other games' opponents."""

    def __init__(self, env, seats, bank, seed):
        super().__init__(env, seats, None, Difficulty([{1: 1}]), seed=seed)
        self.bank = bank
        self.turns = sorted(bank)
        self.seed = seed

    def draw(self, game, episode, seat, turn, label, count):
        key = f"{self.seed}/{game}/{episode}/{seat}/{turn}/{label}".encode()
        return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % count

    def prepare(self, o, active=None):
        ready = o["ready"] & self.mask
        if active is not None:
            ready &= active
        pending = defaultdict(list)
        for i in np.flatnonzero(ready):
            f = o["features"][i]
            if f[1] != 0:
                continue
            g, s = self.env.slot(int(i))
            t = int(round(f[0] * 20))
            ep = self.env.episode_index(g)
            if self.done.get(i) != (ep, t):
                pending[g].append((i, s, t, ep))
        for g, slots in pending.items():
            state = orjson.loads(self.env.save(g))
            for i, s, t, ep in slots:
                available = t if t in self.bank else min(self.turns, key=lambda v: (abs(v - t), -v))
                entries = self.bank[available]
                entry = entries[self.draw(g, ep, s, t, "board", len(entries))]
                inject(state["game"], s, entry, scale=1.0)
                self.given[t].append((entry["strength"], entry["strength"]))
                self.done[i] = (ep, t)
            self.env.load(g, orjson.dumps(state).decode())
        return bool(pending)

    def actions(self, o, idx):
        result = np.zeros(len(idx), dtype=np.int64)
        for j, i in enumerate(idx):
            mask = o["action_mask"][i]
            if not mask[0]:
                g, s = self.env.slot(int(i))
                legal = np.flatnonzero(mask)
                result[j] = legal[self.draw(g, self.env.episode_index(g), s,
                                            int(round(20 * o["features"][i, 0])), "choice", len(legal))]
        return result


def load_model(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    net = TavernNet(model_config_from(blob))
    net.load_state_dict(blob["model"])
    return net.cuda().eval()


@torch.inference_mode()
def evaluate_games(model, bank, seed, games, level_curve=(), *, config=None):
    from bgagent.bootcamp import LevelCurve, F_TURN

    out = []
    for first in range(0, games, BATCH_SIZE):
        count = min(BATCH_SIZE, games - first)
        # Each batch has its own random stream; replay the same batches for all policies.
        block_seed = seed + first
        controlled = tuple(range(8)) if bank is not None else (0,)
        env = taverngym.BatchEnv(count, seed=block_seed, controlled=controlled,
                                config=rules_config("full") if config is None else config, threads=6)
        if config is not None and "timewarp_enabled" in config:
            if orjson.loads(env.save(0))["game"]["cfg"]["timewarp_enabled"] != config["timewarp_enabled"]:
                raise ValueError("The active native lobby has a different Timewarp rule")
        k = len(controlled)
        mine = np.arange(env.n_slots) % k == 0
        seats = RecordedSeats(env, tuple(range(1, 8)), bank, block_seed) if bank is not None else None
        filt = ActionFilter.for_model(env.n_slots, model)
        guide = LevelCurve(env, level_curve) if level_curve else None
        placements = np.zeros(count, dtype=int)
        for _ in range(4000):
            active = np.repeat(placements == 0, k)
            o = env.observe()
            if seats and seats.prepare(o, active):
                o = env.observe()
            ready = o["ready"] & active
            idx = np.flatnonzero(ready & mine)
            actions = np.zeros(env.n_slots, dtype=np.int64)
            if len(idx):
                mask = filt.apply(o["features"][idx], o["action_mask"][idx], idx)
                chosen = _choose(model, o["features"][idx], o["cards"][idx], mask,
                                 False, torch.device("cuda"), True, None)
                if guide is not None:
                    early = np.rint(o["features"][idx, F_TURN] * 20) <= level_curve[-1][0]
                    if np.any(early):
                        guided = chosen[early].copy()
                        guide.apply(o["features"][idx[early]], mask[early], guided, idx[early])
                        chosen[early] = guided
                actions[idx] = chosen
                filt.record(idx, chosen)
            if seats:
                other = np.flatnonzero(ready & ~mine)
                actions[other] = seats.actions(o, other)
            _, done, info = env.step(actions)
            for i in np.flatnonzero(done & active & mine):
                place = info["placement"][i]
                if not 1 <= place <= 8:
                    raise RuntimeError("Invalid terminal placement")
                placements[i // k] = place
            if placements.all():
                break
        if not placements.all():
            raise RuntimeError("Evaluation exceeded driver limit")
        out.extend(placements.tolist())
    return out


def assess(path, bank, seed, games):
    model = load_model(path)
    return {task: evaluate_games(model, lib, seed, games) for task, lib in (("recorded", bank), ("script", None))}


def train_arm(run, banks, arm):
    folder = run / arm
    folder.mkdir(exist_ok=True)
    cfg = TrainConfig.preset("small")
    cfg.init_from, cfg.device, cfg.seed = str(PARENT), "cuda", 40_000_000
    cfg.opponents = "hybrid" if arm == "recorded" else "mixed"
    cfg.learner_seats, cfg.snapshot_seats = (0, 1, 2, 3), (4, 5)
    cfg.n_games, cfg.threads, cfg.torch_threads = 32, 6, 4
    cfg.decisions_per_iter, cfg.micro_batch = 16_384, 512
    cfg.iterations = UPDATES[-1]
    cfg.lr, cfg.lr_final, cfg.lr_schedule_iters = 3.5e-4, 1.2e-4, UPDATES[-1]
    cfg.anchor_coef, cfg.anchor_iters = 0.02, UPDATES[-1]
    cfg.eval_every, cfg.snapshot_every, cfg.checkpoint_every = 0, 10000, 4
    write_json(folder / "config.json", asdict(cfg))
    latest = folder / "latest.pt"
    resumed_at = torch.load(latest, map_location="cpu", weights_only=True)["iteration"] if latest.exists() else 0
    repair_metrics(folder / "metrics.jsonl", resumed_at)
    # The upstream checkpoint excludes in-flight games. Start a new training stream on resume.
    cfg.seed += resumed_at
    trainer = Trainer(cfg, folder)
    try:
        if arm == "recorded":
            trainer.collector.library_seats = RecordedSeats(trainer.collector.env, (4, 5), banks["train"], cfg.seed)
        if trainer.it == 0 and weights_hash(trainer.model) != weights_hash(trainer.anchor):
            raise ValueError("A1 warm start failed")
        for it in UPDATES:
            path = folder / f"policy_{it:05d}.pt"
            val = folder / f"validation-{it}.json"
            if trainer.it < it:
                cfg.iterations = it
                trainer.run()
            if trainer.it == it and not path.exists():
                trainer.save_policy()
            if not val.exists():
                scores = assess(path, banks["validation"], VALID_SEED, 64)
                write_json(val, scores)
                print(arm, it, "validation", {k: np.mean(v) for k, v in scores.items()}, flush=True)
    finally:
        trainer.metrics.close()
        if trainer.tb:
            trainer.tb.close()
    it = min(UPDATES, key=lambda i: (np.mean(json.loads((folder / f"validation-{i}.json").read_bytes())["recorded"]), i))
    return folder / f"policy_{it:05d}.pt"


def compare(new, old):
    delta = np.array(new) - np.array(old)
    rng = np.random.default_rng(179)
    boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
    return {"mean_placement_difference": float(delta.mean()), "paired_seed_ci95": np.quantile(boot, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with run_lock(run):
        torch.set_num_threads(4)
        banks = prepare_data(run)
        baseline_validation = run / "validation-A1.json"
        if not baseline_validation.exists():
            write_json(baseline_validation, assess(PARENT, banks["validation"], VALID_SEED, 64))
        policies = {"A1": PARENT}
        for arm in ("recorded", "control"):
            policies[arm] = train_arm(run, banks, arm)
        result = {}
        for arm, ckpt in policies.items():
            p = run / f"holdout-{arm}.json"
            if not p.exists():
                write_json(p, {"sha256": sha(ckpt), "path": str(ckpt),
                               "placements": assess(ckpt, banks["test"], TEST_SEED, 256)})
            result[arm] = json.loads(p.read_bytes())
            if result[arm]["sha256"] != sha(ckpt):
                raise ValueError("Holdout checkpoint fingerprint mismatch")
        stats = {arm: {k: {"mean": np.mean(v), "top4": np.mean(np.array(v) <= 4), "first": np.mean(np.array(v) == 1)}
                       for k, v in row["placements"].items()} for arm, row in result.items()}
        diffs = {arm: {k: compare(result["recorded"]["placements"][k], result[arm]["placements"][k])
                       for k in ("recorded", "script")} for arm in ("A1", "control")}
        summary = {"policy_checksums": {k: sha(p) for k, p in policies.items()}, "selected": {k: str(p) for k, p in policies.items()},
                   "holdout": stats, "recorded_minus_comparator": diffs}
        write_json(run / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
