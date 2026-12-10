"""Compare independent and shared cross-seat draws from the frozen 37.2 exam."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import orjson
import torch

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_recorded_games as diag
from train_stage_a import write_json


SEED = 99_100_000
GAMES = 128
SHARED_SEAT = 1
PROOF = DIRECTORY.parent / "opponents/provenance.json"
VALIDATION = DIRECTORY.parent / "opponents/validation.json"
REFERENCE = DIRECTORY.parent / "cold-start/corrected-comparison/summary.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(optimize, bank, *, shared):
    seen = defaultdict(lambda: defaultdict(dict))
    original = optimize.RecordedSeats

    class ObservedSeats(original):
        def draw(self, game, episode, seat, turn, label, count):
            key_seat = SHARED_SEAT if shared and label == "board" else seat
            index = super().draw(game, episode, key_seat, turn, label, count)
            if label == "board":
                key = (self.seed - SEED + game, episode)
                round_draws = seen[key][turn]
                if round_draws.setdefault(seat, index) != index:
                    raise ValueError("Board draw changed within a game, turn and seat")
            return index

    with patch.object(optimize, "RecordedSeats", ObservedSeats):
        games = diag.evaluate_policy(None, bank, SEED, GAMES, kind="script", timewarp_enabled=True)

    if sorted(seen) != [(i, 0) for i in range(GAMES)]:
        raise ValueError("Board draws must span exactly the initial episode per game slot")
    for (game, episode), rounds in seen.items():
        record = games[game]
        record["episode_index"] = episode
        record["injected_board_draws"] = dict(sorted(rounds.items()))
        if max(rounds) > record["last_turn"]:
            raise ValueError("Board draws were observed after the tested seat finished")
        if shared and any(len(set(draws.values())) != 1 for draws in rounds.values()):
            raise ValueError("Shared draws supplied distinct board indices in one live round")
    return games


def draw_summary(games, bank):
    result = {}
    for turn in sorted({turn for game in games for turn in game["injected_board_draws"]}):
        draw_rounds = [g["injected_board_draws"][turn] for g in games if turn in g["injected_board_draws"]]
        pool_turn = min(bank, key=lambda value: (abs(value - turn), -value))
        counts = [len(set(draws.values())) for draws in draw_rounds]
        result[turn] = {
            "pool_turn": pool_turn,
            "pool_rows": len(bank[pool_turn]),
            "rounds_with_injections": len(draw_rounds),
            "mean_injected_seats": float(np.mean([len(draws) for draws in draw_rounds])),
            "mean_distinct_injected_rows": float(np.mean(counts)),
            "min_distinct_injected_rows": min(counts),
            "max_distinct_injected_rows": max(counts),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = [args.out / name for name in ("independent.games.jsonl.gz", "shared.games.jsonl.gz", "summary.json")]
    if any(path.exists() for path in files):
        parser.error("Choose a fresh output directory to preserve the existing study")

    sys.path.insert(0, str(diag.transfer.S15 / ".venv/Lib/site-packages"))
    import taverngym
    import optimize_recorded_boards as optimize

    build = taverngym.build_info()["source_hash"]
    version = taverngym.game_version()
    if build != diag.FROZEN_HASH or version != "37.2.0.258741":
        raise ValueError("This ablation requires the frozen 37.2 engine")
    exam_hash = sha(diag.EXAM)
    reference = json.loads(REFERENCE.read_bytes())
    if (build, version, exam_hash, SEED, GAMES) != (
            reference["native_hash"], reference["build"], reference["exam_sha256"],
            reference["seed_start"], reference["games_per_policy"]):
        raise ValueError("Build, exam or seeds differ from the corrected comparison")
    if not reference["effective_native_rules"]["timewarp_enabled"]:
        raise ValueError("The reference comparison must enable Timewarp")
    probe = taverngym.BatchEnv(1, seed=SEED, controlled=tuple(range(8)),
                              config=diag.effective_config(True), threads=6)
    if orjson.loads(probe.save(0))["game"]["cfg"] != reference["effective_native_rules"]:
        raise ValueError("The active rules differ from the corrected comparison")
    bank, info = diag.load_exam(diag.EXAM, json.loads(taverngym.catalog_json()))
    if info["rejected"] or info["unique_boards"] != 116:
        raise ValueError("The frozen exam must contain all 116 boards")

    proof = json.loads(PROOF.read_bytes())
    validation = json.loads(VALIDATION.read_bytes())
    if (proof["frozen_sha256"], proof["validation_sha256"]) != (exam_hash, sha(VALIDATION)):
        raise ValueError("The source provenance cannot be matched to the input libraries")
    summary = {
        "build": version, "native_hash": build, "exam_sha256": exam_hash,
        "seed_start": SEED, "games_per_mode": GAMES, "tested_seat": 0,
        "native_rules": reference["effective_native_rules"], "batch_size": optimize.BATCH_SIZE,
        "driver_threads": 6, "tested_policy": "native bot_action(0)", "shared_seat_key": SHARED_SEAT,
        "frozen_source_games": len(proof["frozen_game_ids"]),
        "frozen_board_rows_by_turn": {turn: len(rows) for turn, rows in sorted(bank.items())},
        "validation_source_games": len(validation["source_games"]),
        "validation_board_rows_by_turn": validation["counts_by_turn"],
        "modes": {},
    }
    torch.set_num_threads(2)
    for mode, file in zip(("independent", "shared"), files[:2], strict=True):
        records = measure(optimize, bank, shared=mode == "shared")
        report = diag.summarize(records)
        if mode == "independent":
            if report["placements"] != reference["policies"]["script"]["placements"]:
                raise ValueError("Independent mode did not reproduce corrected native-script placements")
            report["corrected_reference_placements_equal"] = True
        report["board_draws_by_turn"] = draw_summary(records, bank)
        summary["modes"][mode] = report
        payload = b"".join(orjson.dumps(dict(game=i, **record), option=orjson.OPT_NON_STR_KEYS) + b"\n"
                           for i, record in enumerate(records))
        file.write_bytes(gzip.compress(payload, mtime=0))
        print(mode, report["placement_summary"], flush=True)
    summary["shared_minus_independent"] = optimize.compare(summary["modes"]["shared"]["placements"],
                                                          summary["modes"]["independent"]["placements"])
    write_json(files[2], summary)


if __name__ == "__main__":
    main()
