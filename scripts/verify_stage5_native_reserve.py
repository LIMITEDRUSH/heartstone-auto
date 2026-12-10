"""Verify the anonymous reserve with the historical board extractor and measure seat sampling."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import tempfile
import shutil
import sys
from types import SimpleNamespace
from zipfile import ZipFile

from archive_local_boards import native_boards
from build_firestone_season15_bank import save, signature
from build_stage5_native_reserve import read_session, source_id
from snapshot_stage5_client_inputs import LOCAL, REPORT, ROOT, hash_stream


def sampler_audit(rows, draw):
    # Match RecordedSeats.prepare: available row order and the keyed first-episode draw.
    turns = defaultdict(list)
    for row in rows:
        turns[row["turn"]].append(row["source_game"])
    result = {}
    for turn in range(6, 13):
        at = turn if turn in turns else min(turns, key=lambda t: (abs(t-turn), -t))
        entries = turns[at]
        histogram = Counter()
        for batch in range(8):
            key = SimpleNamespace(seed=735190000 + batch * 32)
            for game in range(32):
                ids = {entries[draw(key,game,0,seat,turn,"board",len(entries))] for seat in range(1,8)}
                histogram[len(ids)] += 1
        result[turn] = dict(sampled_turn=at,available_rows=len(entries),available_sources=len(set(entries)),
                            mean_distinct_sources_per_seven=round(mean(histogram.elements()),3),
                            histogram=dict(sorted(histogram.items())))
    return result


def verify():
    plan = json.loads((REPORT / "intake-plan.json").read_bytes())
    report = json.loads((REPORT / "intake.json").read_bytes())
    receipt = json.loads((LOCAL / "raw-receipt.json").read_bytes())
    bank_rows, expected = {}, set()
    for role, details in report["roles"].items():
        raw = (LOCAL / "banks" / (role + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != details["bank_sha256"]:
            raise ValueError("Reserve digest differs")
        rows = json.loads(raw)["rows"]
        ids = {r["source_game"] for r in rows}
        if ids != set(details["source_ids"]) or ids & {k[0] for k in expected}:
            raise ValueError("Source membership mismatch")
        bank_rows[role] = rows
        expected.update((r["source_game"], signature(r)) for r in rows)
    recovered, board_only, source_turn = set(), set(), set()
    for session, role in plan["native_session_roles"].items():
        if role == "rules_development":
            continue
        segments = {i: s.seed for i,s in enumerate(read_session(session,False), 1)}
        with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
            path = Path(tmp) / "Power_old.log"
            with ZipFile(LOCAL/"originals"/(session+".zip")) as ar, ar.open(path.name) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            with path.open("rb") as f:
                if hash_stream(f) != receipt[session][path.name]["sha256"]:
                    raise ValueError("Local backup differs")
            for row in native_boards(path):
                if row["client_build"] != 258741 or row["mode"] != "solo":
                    continue
                sid = "native-" + source_id(segments[row["segment"]])
                recovered.add((sid,signature(row)))
                source_turn.add((sid, row["turn"]))
                board_only.add((sid, signature(dict(row,tier=0))))
    diff = [(r["source_game"],r["turn"], (r["source_game"],r["turn"]) in source_turn,
             (r["source_game"],signature(dict(r,tier=0))) in board_only)
            for rows in bank_rows.values() for r in rows if (r["source_game"],signature(r)) not in recovered]
    if diff:
        raise ValueError(f"Historical extractor differs on {len(diff)} source-turn records")
    ip = Path.home()/".local/share/heartstone-37.2"
    sys.path.insert(0, str(ip / ".venv/Lib/site-packages"))
    from optimize_recorded_boards import RecordedSeats
    training_path = ip / "firestone-258741/train.json"
    frozen = json.loads((ROOT/"results/diagnosis-37.2/opponents/firestone-258741/release.json").read_bytes())
    if hashlib.sha256(training_path.read_bytes()).hexdigest() != frozen["roles"]["train"]["sha256"]:
        raise ValueError("Wrong training release")
    bank_rows["firestone_training"] = json.loads(training_path.read_bytes())["rows"]
    return dict(
        verification="Independent archive_local_boards native extraction joined on original lobby and turn; strict pretrigger checks and native readback live in the intake.",
        strict_rows=len(expected), exact_legacy_matches=len(expected & recovered),
        differences=[dict(source=s,turn=t,legacy_source_turn_found=st,legacy_board_except_tier_matches=b)
                     for s,t,st,b in diff],
        structural_draw="256 synthetic lobby starts per turn, seven keyed draws with production RecordedSeats.draw. No policies, placements, or battle outcomes. Counts refer to distinct original games, not latent distinct players or coherent trajectories across turns.",
        seven_seat_diagnostic={role:sampler_audit(rows,RecordedSeats.draw) for role,rows in bank_rows.items()},
        candidate_games=0)


if __name__ == "__main__":
    result = verify()
    save(REPORT / "verification.json", result)
    print(result["strict_rows"], result["exact_legacy_matches"], "legacy exact matches")
