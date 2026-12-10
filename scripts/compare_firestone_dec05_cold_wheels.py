"""Compare every step of eight cold script-only lobbies in isolated wheel processes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path.home() / ".local/share/heartstone-37.2"
RELEASE = ROOT / "results/curriculum-37.2/firestone-dec05"
SEEDS = range(2_026_120_501, 2_026_120_509)
ORIGINAL_WHEEL = "0f3063e7841573c22f400c9ebe398100f66ac9e5eba308e7273f40387bb6fac3"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def play(gym, seed, rules):
    import orjson

    game = gym.Game(seed=seed, config_json=json.dumps(rules))
    snapshot = orjson.loads(game.state_json())
    assert game.turn == 0 and len(snapshot["players"]) == 8
    assert snapshot["cfg"] == {**json.loads(gym.default_config_json()), **rules}
    assert snapshot["cfg"]["timewarp_turns"] == [6, 9]
    turns = Counter()
    per_seat = [0]*8
    frames = []
    cursor = 0
    while not game.is_over():
        if len(frames) > 5000:
            raise RuntimeError("Step limit exceeded")
        assert all(p["previous_warband"] == [] for p in snapshot["players"])
        ready = [game.needs_action(i) for i in range(8)]
        seat = next((cursor+offset)%8 for offset in range(8) if ready[(cursor+offset)%8])
        mask = game.legal_mask(seat)
        features, cards = game.observe(seat)
        action = game.bot_action(seat)
        assert len(mask) == 245 and mask[action] == 1
        if any("Timewarp" in v for v in snapshot["players"][seat]["pending"]):
            turns[game.turn] += 1
        state_hash = digest(orjson.dumps(snapshot, option=orjson.OPT_SORT_KEYS))
        frames.append([seat, action, digest(bytes(ready) + mask), digest(features + cards), state_hash])
        per_seat[seat] += 1
        game.step(seat, action)
        cursor = (seat+1)%8
        snapshot = orjson.loads(game.state_json())
    placements = list(game.placements())
    assert all(p["previous_warband"] == [] for p in snapshot["players"])
    assert sorted(placements) == list(range(1,9))
    return dict(seed=seed, frames=frames, decision_count=len(frames), decisions_by_seat=per_seat,
                timewarp_decisions_by_turn=dict(turns), final_turn=game.turn, placements=placements,
                reached_turn_cap=game.turn_limit_end, truncated_combats=game.truncated_combats,
                terminal_state_sha256=digest(orjson.dumps(snapshot, option=orjson.OPT_SORT_KEYS)))


def worker(site, wheel, expected_wheel_sha, native_hash, folder):
    sys.path.insert(0, str(site))
    import taverngym as gym
    assert gym.game_version() == "37.2.0.258741" and gym.build_info()["source_hash"] == native_hash
    extension = Path(gym.build_info()["file"]).resolve()
    assert extension.is_relative_to(site.resolve())
    assert file_hash(wheel) == expected_wheel_sha
    with ZipFile(wheel) as z:
        name, = [entry for entry in z.namelist() if entry.endswith("/_core.pyd")]
        with z.open(name) as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest() == file_hash(extension)
    rules = json.loads((ROOT / "results/curriculum-37.2/stage2/evaluation-protocol.json").read_bytes())["rules"]
    assert rules == {"turn_action_caps":[50], "timewarp_enabled":True}
    result = [play(gym, seed, rules) for seed in SEEDS]
    (folder / f"{native_hash}.json").write_bytes(encode(result))


def compare():
    info_path = RELEASE / "engine-966/candidate.json"
    info = json.loads(info_path.read_bytes())
    base = LOCAL / "firestone-dec05/engine-966"
    wheel, = (LOCAL / "wheels").glob("*.whl")
    cases = [(LOCAL / ".venv/Lib/site-packages", wheel, ORIGINAL_WHEEL, info["frozen"]["source_hash"]),
             (base / "site", base / "wheels" / info["candidate_wheel"]["name"], info["candidate_wheel"]["sha256"],
              info["candidate"]["source_hash"])]
    python = str(Path.home() / ".local/share/heartstone-stage-a/.venv/Scripts/python.exe")
    with tempfile.TemporaryDirectory() as path:
        directory = Path(path)
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = [pool.submit(subprocess.run, [python, "-I", str(Path(__file__).resolve()),
                                "--worker", str(site), str(whl), sha, native, path], check=True) for site, whl, sha, native in cases]
            for run in runs:
                run.result()
        raw = [json.loads((directory / f"{native}.json").read_bytes()) for _, _, _, native in cases]
    summary = []
    for frozen, candidate in zip(*raw, strict=True):
        if frozen != candidate:
            for i, (left, right) in enumerate(zip(frozen["frames"],candidate["frames"])):
                if left != right:
                    raise ValueError(f"First mismatch at seed {frozen['seed']} decision {i}, columns {[k for k in range(5) if left[k] != right[k]]}")
            raise ValueError(f"Decision count or terminal result differs at seed {frozen['seed']}")
        steps = frozen.pop("frames")
        summary.append(dict(**frozen, trajectory_sha256=digest(encode(steps))))
    report = dict(build=258741, frozen=info["frozen"], candidate=info["candidate"], candidate_receipt_sha256=file_hash(info_path),
                  wheels_sha256=dict(frozen=cases[0][2], candidate=cases[1][2]),
                  scope="Eight fixed seeds, full Stage 2 rules, new Game per seed, all eight previous warbands empty throughout. All eight seats use native bot_action, with a rotating seat order. No policy checkpoints, recordings or reconstruction inputs.",
                  seed_first=SEEDS.start, seed_last=SEEDS.stop-1, matched_lobbies=len(summary),
                  matched_decisions=sum(s["decision_count"] for s in summary),
                  trajectory_columns=["acting seat", "legal script action","SHA256 eight ready flags + 245 legal mask bytes",
                                      "SHA256 acting-seat feature and card observation bytes","SHA256 canonical complete pre-action game state"],
                  final_state_and_all_seat_placements_equal=True, lobbies=summary)
    target = RELEASE / "rules/cold-wheel-regression.json"
    blob = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if target.exists() and target.read_bytes() != blob:
        raise RuntimeError("Existing regression receipt differs")
    target.write_bytes(blob)
    print(json.dumps({k: report[k] for k in ("matched_lobbies","matched_decisions","final_state_and_all_seat_placements_equal")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=5, metavar=("SITE","WHEEL","WHEEL_SHA","NATIVE","OUT"))
    settings = parser.parse_args()
    if settings.worker:
        site, whl, sha, fingerprint, directory = settings.worker
        worker(Path(site), Path(whl), sha, fingerprint, Path(directory))
    else:
        compare()
