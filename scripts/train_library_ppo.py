"""PPO continuation on the paper patch, with one learner and seven replay opponents."""
import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import taverngym
from bgagent.ppo import TrainConfig, Trainer

from optimize_recorded_boards import (
    ROOT, STAGE, PARENT, INDEX, RecordedSeats, assess, compare, prepare_data, sha,
)
from train_stage_a import repair_metrics, run_lock, weights_hash, write_json


RUN = STAGE / "runs/seven-library-ppo-v1"
OUT = ROOT / "results/stage-d"
UPDATES = (8, 16, 24, 32)
VALID, TEST = 96_000_000, 97_000_000


class GradedReplaySeats(RecordedSeats):
    """Schedule the strength of real boards and correlate a seat's strength across turns."""
    def __init__(self, env, seats, bank, seed):
        ordered = {turn:sorted(entries, key=lambda e:e["strength"]) for turn,entries in bank.items()}
        super().__init__(env, seats, ordered, seed)
        self.quantile_ceiling = 1.0

    def draw(self, game, episode, seat, turn, label, count):
        if label != "board":
            return super().draw(game, episode, seat, turn, label, count)
        size = max(1, int(np.ceil(count*self.quantile_ceiling)))
        coherent = super().draw(game, episode, seat, turn, "keep-opponent-rank", 4) != 0
        draw_turn = 0 if coherent else turn
        percentile = super().draw(game, episode, seat, draw_turn, "strength-percentile", 1 << 24)
        return (percentile * size) >> 24


def stats(places):
    p = np.asarray(places)
    return {"mean": float(p.mean()), "first": float(np.mean(p == 1)), "top4": float(np.mean(p <= 4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="continue the selected D1 at the paper's width, depth and head count")
    parser.add_argument("--card-features", action="store_true", help="continue E1 with shared rule-text and printed-card projections and the paper's final optimizer settings")
    args = parser.parse_args()
    args.full = args.full or args.card_features
    run = STAGE / "runs/seven-library-full-v1" if args.full else RUN
    out = ROOT / "results/stage-e" if args.full else OUT
    updates = (8, 16, 24) if args.full else UPDATES
    name = "E1" if args.full else "D1"
    if args.card_features:
        run, out, updates, name = STAGE/"runs/seven-library-text-v1", ROOT/"results/stage-f", (4,8,12), "F1"
    out.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with run_lock(run):
        banks = prepare_data(run)
        parent = PARENT
        if args.card_features:
            previous = ROOT / "results/stage-e"
            parent = previous / "policy.pt"
            if sha(parent) != json.loads((previous/"selection.json").read_bytes())["sha256"]:
                raise ValueError("E1 parent has changed")
        elif args.full:
            from widen_tavern_policy import widen
            source = OUT / "policy.pt"
            if sha(source) != json.loads((OUT/"selection.json").read_bytes())["sha256"]:
                raise ValueError("D1 parent has changed")
            parent = run / "initial-expanded.pt"
            if not parent.is_file():
                anchor_dir = STAGE / "runs/long-term-r24"
                if not (anchor_dir / "anchors.npz").is_file():
                    from optimize_recorded_boards import load_model
                    from train_long_term import a1_anchors
                    anchor_dir.mkdir(parents=True, exist_ok=True)
                    a1_anchors(anchor_dir, load_model(PARENT))
                expansion = widen(source, parent, anchor_dir / "anchors.npz")
                write_json(out / "expansion.json", dict(source_sha256=sha(source), result_sha256=sha(parent), **expansion))
            audit = json.loads((out / "expansion.json").read_bytes())
            if sha(source) != audit["source_sha256"] or sha(parent) != audit["result_sha256"]:
                raise ValueError("Expanded parent fingerprint mismatch")
        cfg = TrainConfig.preset("small")
        cfg.init_from, cfg.seed, cfg.device = str(parent), 98_000_000 if args.full else 95_000_000, "cuda"
        cfg.opponents, cfg.learner_seats, cfg.snapshot_seats = "hybrid", (0,), tuple(range(1, 8))
        cfg.n_games, cfg.threads, cfg.torch_threads = 32, 6, 4
        cfg.iterations, cfg.decisions_per_iter = updates[-1], 8192
        cfg.lr, cfg.lr_final, cfg.lr_schedule_iters = (0.00012 if args.full else 0.0004), (0.00004 if args.full else 0.00012), updates[-1]
        cfg.anchor_coef, cfg.anchor_iters = 0.025, (8 if args.full else 11)
        cfg.placement_utility = (1.6, 0.72, 0.43, 0.14, -0.14, -0.43, -0.72, -1.0)
        cfg.micro_batch, cfg.minibatch, cfg.epochs = 512, 2048, 2
        if args.full:
            cfg.model, cfg.micro_batch = "full", 96
        if args.card_features:
            cfg.seed, cfg.decisions_per_iter = 100_000_000, 24576
            cfg.minibatch, cfg.epochs, cfg.anchor_coef, cfg.anchor_iters = 8192, 1, 0.1, 4
            cfg.lr, cfg.lr_final = 6e-6, 5e-6
        cfg.eval_every, cfg.checkpoint_every, cfg.snapshot_every = 0, 4, 10000
        protocol = dict(patch=taverngym.game_version(), parent_sha256=sha(parent),
                        index_sha256=sha(INDEX), config=asdict(cfg), updates=updates,
                        seats="one PPO learner, seven recorded turn-matched opponent boards",
                        replay_split_counts={k:sum(map(len,b.values())) for k,b in banks.items()},
                        validation_seed=VALID, test_seed=TEST, validation_games=96,
                        test_games=384, selection="lowest validation mean replay placement, then higher first-place rate, then earlier checkpoint",
                        primary="paired held-out replay placement versus A1; upper 95% bound below zero for promotion on this exam",
                        benchmark="official paper eval after freezing weights; same combat adapter as A1/C1")
        if args.full:
            protocol["curriculum"] = {"training_board_quantile_ceiling": "0.45 at update 1, linearly to 1.00 at update 13, then 1.00",
                "coupling":"75% of seat-turn draws reuse a seat/episode percentile; 25% draw a fresh percentile",
                "full_games":"validation and test retain the original unscaled, uniform per-turn examiner"}
        if args.card_features:
            protocol["curriculum"]["training_board_quantile_ceiling"] = "1.00 throughout"
            protocol["card_representation"] = "ID plus learned printed-card and hashed TF-IDF rule-text projections; folded into the served embedding table"
        protocol_path = out / "protocol.json"
        if protocol_path.exists():
            previous_protocol = json.loads(protocol_path.read_bytes())
            # The parent's SHA-256 above identifies the bytes across checkout locations.
            previous_protocol["config"]["init_from"] = str(parent)
            if previous_protocol != json.loads(json.dumps(protocol)):
                raise ValueError("Run configuration changed")
        write_json(protocol_path, protocol)
        latest = run / "latest.pt"
        it = torch.load(latest, map_location="cpu", weights_only=True)["iteration"] if latest.is_file() else 0
        repair_metrics(run / "metrics.jsonl", it)
        cfg.seed += it
        trainer = Trainer(cfg, run)
        seats_type = GradedReplaySeats if args.full else RecordedSeats
        trainer.collector.library_seats = seats_type(trainer.collector.env, cfg.snapshot_seats, banks["train"], cfg.seed)
        projection = None
        if args.card_features:
            from paper_card_features import CardProjection
            projection = CardProjection(trainer, json.loads(taverngym.catalog_json()),
                STAGE/"AutoTavern/crates/taverngym/data/cards.json",run)
            stock_save = trainer.save
            def save_with_projection():
                projection.save(trainer.it)
                stock_save()
            trainer.save = save_with_projection
        if not it and weights_hash(trainer.model) != weights_hash(trainer.anchor):
            raise RuntimeError("Parent differs from initial policy")
        try:
            for update in updates:
                path = run / f"policy_{update:05d}.pt"
                val = run / f"validation-{update}.json"
                if args.full:
                    while trainer.it < update:
                        trainer.collector.library_seats.quantile_ceiling = 1.0 if args.card_features else 0.45 + 0.55*min(1.0, trainer.it/12)
                        cfg.iterations = trainer.it + 1
                        trainer.run()
                if trainer.it < update:
                    cfg.iterations = update
                    trainer.run()
                if trainer.it == update and not path.is_file():
                    trainer.save_policy()
                if not val.is_file():
                    data = assess(path, banks["validation"], VALID, 96)
                    write_json(val, data)
                    print("validation", update, {k:stats(v) for k,v in data.items()}, flush=True)
        finally:
            if projection is not None:
                projection.close()
            trainer.metrics.close()
            if trainer.tb:
                trainer.tb.close()
        validation = {n:json.loads((run / f"validation-{n}.json").read_bytes()) for n in updates}
        best = min(updates, key=lambda n:(np.mean(validation[n]["recorded"]),
                   -np.mean(np.array(validation[n]["recorded"]) == 1), n))
        selected = run / f"policy_{best:05d}.pt"
        shutil.copyfile(selected, out / "policy.pt")
        if projection is not None:
            side = torch.load(projection.path(best),map_location="cpu",weights_only=True)
            if not torch.isfinite(side["projection"]).all() or side["projection"].abs().max()==0:
                raise ValueError("Rule-text projection did not learn")
            torch.save({k:side[k] for k in ("projection", "idf")},out/"card-features.pt")
        metrics = [json.loads(l) for l in (run / "metrics.jsonl").read_bytes().splitlines()]
        write_json(out / "selection.json", dict(selected=best, sha256=sha(selected),
                   validation={n:{k:stats(v) for k,v in vs.items()} for n,vs in validation.items()},
                   iterations=metrics))
        targets = {"A1": PARENT, "C1":ROOT / "results/stage-c/policy.pt", name:selected}
        if args.full:
            targets["D1"] = OUT / "policy.pt"
        if args.card_features:
            targets["E1"] = ROOT / "results/stage-e/policy.pt"
        results = {}
        for label,path in targets.items():
            cache_dir = RUN if args.full and label != name else run
            if label=="E1" and args.card_features:
                cache_dir = STAGE/"runs/seven-library-full-v1"
            cache = cache_dir / f"test-{label}.json"
            if not cache.is_file():
                write_json(cache, dict(sha256=sha(path), placements=assess(path, banks["test"], TEST, 384)))
            record = json.loads(cache.read_bytes())
            if sha(path) != record["sha256"]:
                raise ValueError("Test checkpoint mismatch")
            results[label] = record["placements"]
        write_json(out / "placements.json", results)
        write_json(out / "full-games.json", {
            "summary":{label:{k:stats(v) for k,v in sets.items()} for label,sets in results.items()},
            f"paired_{name}_minus":{label:{k:compare(results[name][k],v) for k,v in results[label].items()}
                                   for label in targets if label != name}})


if __name__ == "__main__":
    main()
