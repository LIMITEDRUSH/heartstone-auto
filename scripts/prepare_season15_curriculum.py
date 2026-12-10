"""Recover the source lobbies of the frozen transfer exam and release disjoint 37.2 splits."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from hearthstone.enums import GameType

from archive_local_boards import native_boards
from read_netease_hsar import OpponentBoards, fields
from season15_hsar import visible_board
from train_stage_a import write_json


ROOT = Path(__file__).resolve().parents[1]
EXAM = ROOT / "results/patch-37.2/transfer/exam-boards.json"
LAST_SESSION = "Hearthstone_2026_12_02_00_19_17"
OUTPUT = ROOT / "results/diagnosis-37.2/opponents"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def board(row):
    return {k: row[k] for k in ("turn", "hero", "tier", "minions")}


def native_key(row):
    return json.dumps(board(row), sort_keys=True)


def decoded_archives(folders):
    signatures = set()
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            with path.open("rb") as f:
                if f.read(4) != b"HSAR":
                    continue
                hdr = {k: v for k, v in fields(f.read()) if k in (2, 3, 23)}
            if hdr.get(2) != b"37.2.0.0" or hdr.get(3) != GameType.GT_BATTLEGROUNDS:
                continue
            rows = OpponentBoards().read(hdr[23])
            sig = frozenset((visible_board(r), r["tier"]) for r in rows if r["tier"] and r["minions"])
            if sig:
                signatures.add(sig)
    return signatures


def collect(logs):
    groups, metadata = defaultdict(dict), {}
    for session in sorted(logs.glob("Hearthstone_2026_12_0*")):
        if session.name > LAST_SESSION:
            continue
        paths = sorted(session.glob("Power*log"))
        if len(paths) > 1:
            raise ValueError("Multiple native power streams in one session require explicit stitching")
        for path in paths:
            prefix = digest(("heartstone/s15/source/" + session.name).encode())[:20]
            mulligan = False
            if session.name == LAST_SESSION:
                with path.open(encoding="utf8", errors="replace") as f:
                    for line in f:
                        if "GameState.DebugPrintEntityChoices()" in line and "ChoiceType=MULLIGAN" in line:
                            mulligan = True
                            break
            for r in native_boards(path, prefix):
                if r["client_build"] != 258741 or r["mode"] != "solo" or not r["tier"] or not r["minions"]:
                    continue
                game = r["game"]
                groups[game][native_key(r)] = board(r)
                metadata[game] = (session.name == LAST_SESSION and game == prefix + "-1" and mulligan)
    return groups, metadata


def prepare(logs, folders, out):
    frozen = json.loads(EXAM.read_bytes())["rows"]
    frozen_keys = {native_key(r) for r in frozen}
    if len(frozen_keys) != len(frozen) or len(frozen) != 116:
        raise ValueError("Unexpected frozen transfer examiner")
    frozen_visual = {visible_board(r) for r in frozen}
    groups, validation_start = collect(logs)
    archived = decoded_archives(folders)
    recovered, roles, reasons = set(), defaultdict(list), {}
    for game, observations in sorted(groups.items()):
        rows = list(observations.values())
        sig = {(visible_board(r), r["tier"]) for r in rows}
        matches = frozen_keys.intersection(observations)
        if matches or any(visible_board(r) in frozen_visual for r in rows):
            role, reason = "frozen", "entire source group reserved on any frozen board overlap"
            recovered.update(matches)
        elif frozenset(sig) in archived:
            role, reason = "train", "all eligible setups and observed tiers agree with a distinct binary replay"
        elif validation_start[game]:
            role, reason = "validation", "subsequent native game with a recorded fresh hero selection"
        else:
            role, reason = "quarantine", "fragment lacking an independently verified new game start"
        roles[role].append(game)
        reasons[game] = dict(role=role, reason=reason, boards=len(rows), frozen_boards=len(matches))
    if recovered != frozen_keys:
        raise ValueError(f"Only {len(recovered)} of the original 116 snapshots mapped back to source")
    if (len(roles["train"]), len(roles["validation"])) != (2, 1):
        raise ValueError("Source inventory differs from the predeclared December 2 split")
    # Exclude even a partial reconnect or binary copy that crosses a role boundary.
    visual_by_role = {role: {visible_board(r) for g in games for r in groups[g].values()}
                      for role, games in roles.items()}
    for role in ("train", "validation"):
        for other in roles:
            if role != other and visual_by_role[role] & visual_by_role[other]:
                raise ValueError(f"Overlapping board provenance: {role} and {other}")
    out.mkdir(exist_ok=True, parents=True)
    proof = dict(build=258741, frozen_sha256=digest(EXAM.read_bytes()), recovered_frozen_boards=len(recovered),
                 frozen_game_ids=roles["frozen"], complete_frozen_sources=True, sources=reasons,
                 cutoff_session=LAST_SESSION, split_unit="original native game, stitching consecutive reconnects")
    releases = {}
    for role in ("train", "validation"):
        rows = [dict(r, game=g, source_game=g, split=role) for g in roles[role]
                for r in sorted(groups[g].values(), key=lambda row: row["turn"])]
        releases[role] = dict(build=258741, role=role, source_games=roles[role],
                              counts_by_turn=dict(sorted(Counter(r["turn"] for r in rows).items())), rows=rows)
    for role, value in releases.items():
        payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
        proof[role + "_sha256"] = digest(payload)
        target = out / (role + ".json")
        if target.exists() and target.read_bytes() != payload:
            raise ValueError(f"Existing split changed; choose a new release directory: {target}")
    manifest = out / "provenance.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != proof:
        raise ValueError("Existing source audit changed; publish a separately versioned release")
    for role, value in releases.items():
        target = out / (role + ".json")
        payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
        if not target.exists():
            temp = target.with_suffix(".tmp")
            temp.write_bytes(payload)
            temp.replace(target)
    write_json(manifest, proof)
    print({k: (len(v), sum(len(groups[g]) for g in v)) for k, v in roles.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("E:/Battle.net/Hearthstone/Logs"))
    parser.add_argument("--replays", type=Path, nargs="+", default=[
        Path("E:/Battle.net/Hearthstone/HsReplay"), Path.home() / "OneDrive/Documents/HSAng/replays"])
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.logs, args.replays, args.out)
