"""Read the warbands actually faced by frozen policies against the Firestone training split."""

import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

import scale_stage2_cold as run
from scale_stage2_exam import CheckedLobbies
import diagnose_recorded_games as diag
from curriculum37_model import PageAwareFilter, load_policy
from bgagent import filters


SEED = 986_412_000
COUNT = 32
REPORT = run.old.ROOT / "results/curriculum-37.2/stage4"


def board_sum(board):
    return sum(unit["atk"] + unit["hp"] for unit in board)


def measure(engine, model, bank):
    observed = {}
    seeded = {}
    projected = set()
    unretained = set()
    snapshot = diag.snapshot
    native_env = engine.BatchEnv

    def inspect(game, lane):
        for c in game["last_combats"]:
            if c["turn"] not in range(6, 13) or 0 not in (c["a"], c["b"]):
                continue
            turn = c["turn"]
            key = (lane, turn)
            seen = [(i, s["board"]) for i, s in enumerate(game["players"][0]["scouted"]) if s["turn"] == turn]
            if len(seen) != 1:
                raise ValueError("Missing or ambiguous native scout record for actual combat")
            opponent, board = seen[0]
            ghost = c["b"] is None
            if not ghost and opponent not in (c["a"], c["b"]):
                raise ValueError("Mismatch between actual combat and retained opposing board")
            strength = board_sum(board)
            row = (opponent, ghost, strength)
            if key in observed and observed[key] != row:
                raise ValueError("Inconsistent repeated encounter")
            observed[key] = row

    def on_snapshot(record, game, lane, turn, seats, heroes):
        inspect(game, lane)
        if turn in range(6, 13):
            projected.add((lane, turn))
            for seat in range(1, 8):
                slot = 8 * lane + seat
                if seats.done.get(slot) == (0, turn):
                    idx = seats.draw(lane, 0, seat, turn, "board", len(bank[turn]))
                    seeded[lane, turn, seat] = board_sum(bank[turn][idx]["board"])
        snapshot(record, game, lane, turn, seats, heroes)

    class Lobbies(CheckedLobbies):
        def step(self, actions):
            before = self.live.copy()
            result = super().step(actions)
            for lane in np.flatnonzero(before & ~self.live):
                lane = int(lane)
                if self.env.episode_index(lane) == 0:
                    import orjson
                    inspect(orjson.loads(self.env.save(lane))["game"], lane)
                else:
                    unretained.add(lane)
            return result

    def make_env(n, **kwargs):
        if n != COUNT or kwargs["config"] != run.old.full_rules() or tuple(kwargs["controlled"]) != tuple(range(8)):
            raise ValueError("Evaluation settings changed")
        return Lobbies(native_env(n, **kwargs), n)

    with patch.object(engine, "BatchEnv", side_effect=make_env), patch.object(diag, "snapshot", on_snapshot), \
            patch.object(filters, "ActionFilter", PageAwareFilter):
        results = diag.evaluate_policy(model, bank, SEED, COUNT, timewarp_enabled=True, growth_cards=())
    if len(results) != COUNT:
        raise ValueError("Incomplete games")
    by_turn = {}
    for turn in range(6, 13):
        rows = [(i, v) for (i, t), v in observed.items() if t == turn]
        known = [strength for _, (_, _, strength) in rows]
        catalog = [board_sum(e["board"]) for e in bank[turn]]
        drawn = [(strength, seeded[(lane, turn, seat)]) for lane, (seat, ghost, strength) in rows
                 if not ghost and (lane, turn, seat) in seeded]
        by_turn[turn] = dict(reached=sum(turn in r["recruits_reached"] for r in results),
                             end_recruit=sum(t == turn for _, t in projected), native_combat_snapshots=len(rows),
                             actual_ghost_encounters=sum(ghost for _, (_, ghost, _) in rows),
                             native_strength=known, actual_median=median(known) if known else None,
                             library_n=len(catalog), library_median=median(catalog),
                             paired_non_ghost_draws=len(drawn), actual_exceeding_draw=sum(a>b for a,b in drawn),
                             actual_below_draw=sum(a<b for a,b in drawn))
    return dict(by_turn=by_turn, native_auto_resets_on_terminal=len(unretained))


def main():
    engine = run.exam.full_environment()
    source = Path.home() / ".local/share/heartstone-37.2/firestone-258741/train.json"
    release = run.old.get_json(run.old.ROOT / "results/diagnosis-37.2/opponents/firestone-258741/release.json")
    run.old.expect_sha(source, release["roles"]["train"]["sha256"])
    bank, info = diag.load_exam(source, json.loads(engine.catalog_json()))
    if info["rejected"] or info["unique_boards"] != release["roles"]["train"]["totals"]["usable_rows"]:
        raise ValueError("Not the complete frozen training bank")
    fields = {}
    for train_seed in run.SEEDS:
        directory = run.ROOT / f"seed-{train_seed}"
        path = directory / f"policy-{run.TARGET}.pt"
        sha = run.old.get_json(directory / "final.json")["policy_sha256"]
        run.old.expect_sha(path, sha)
        with torch.inference_mode():
            fields[train_seed] = dict(checkpoint_sha256=sha, **measure(engine, load_policy(path, "cuda"), bank))
    report = dict(build=engine.game_version(), native=engine.build_info()["source_hash"], bank_sha256=run.FINGERPRINT(source),
                  source_games=release["roles"]["train"]["source_games"], raw_boards=info["unique_boards"],
                  lobby_seed=SEED, lobbies_per_policy=COUNT, policy="greedy CUDA BF16, frozen",
                  scope="Training-split Firestone proxy. Actual previous-combat pairing is read from native last_combats and joined to the learner's turn-stamped scouted warband. Includes ghosts. Terminal/reset and missing snapshots reduce coverage.",
                  actual_strength="Sum of attack and health on the scouted opposing warband. Distinct lobbies are repeated across policies. No population-percentile label or candidate selection.",
                  by_policy=fields)
    path = REPORT / "encounters.json"
    if path.exists() and run.old.get_json(path) != json.loads(json.dumps(report)):
        raise ValueError("Existing diagnostic differs")
    if not path.exists():
        run.save_json(path, report)
    print(f"{len(fields)} policies on {COUNT} matched training-proxy lobbies")


if __name__ == "__main__":
    main()
