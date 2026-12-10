"""Index local native/HSAR signatures for overlap checks, including non-bank captures."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from build_firestone_season15_bank import save
from build_stage5_native_reserve import read_session, source_id
from decode_firestone_dec05 import LOCAL, file_sha
from read_netease_hsar import OpponentBoards, fields
from season15_hsar import visible_board
from snapshot_stage5_client_inputs import LOCAL as NATIVE, REPORT, verify


def visual_sha(row):
    data = json.dumps(visible_board(row), separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def original(task):
    session, hashes = task
    if verify(NATIVE / "originals" / (session + ".zip"), None) != hashes:
        raise ValueError("Native archive changed")
    entries = defaultdict(set)
    for i, seg in enumerate(read_session(session, True)):
        if (seg.meta.get("BuildNumber"), seg.meta.get("GameType"), seg.meta.get("ScenarioID")) != (
                "258741", "GT_BATTLEGROUNDS", "3459"):
            continue
        source = "native-" + source_id(seg.seed) if seg.seed else "fragment-" + hashlib.sha256(
            f"{session}/{i}".encode()).hexdigest()[:24]
        for candidates in seg.d.rounds.values():
            for row, _ in candidates:
                if row:
                    entries[source].add(visual_sha(row))
    return entries


def main():
    receipt = NATIVE / "raw-receipt.json"
    release = json.loads((REPORT / "intake.json").read_bytes())
    if file_sha(receipt) != release["local_raw_receipt_sha256"]:
        raise ValueError("Unexpected frozen native December capture")
    signatures = defaultdict(set)
    with ProcessPoolExecutor(max_workers=3) as executors:
        for entries in executors.map(original, sorted(json.loads(receipt.read_bytes()).items())):
            for gid, keys in entries.items():
                signatures[gid].update(keys)
    native_counts = Counter({k:len(v) for k,v in signatures.items()})
    hsar = {}
    roots = [Path("E:/Battle.net/Hearthstone/HsReplay"), Path.home() / "OneDrive/Documents/HSAng/replays",
             Path.home() / ".local/share/heartstone-stage-a/real-board-downloads/local/hsar/raw"]
    for directory in roots:
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            with path.open("rb") as stream:
                if stream.read(4) != b"HSAR":
                    continue
                head = {k:v for k,v in fields(stream.read()) if k in (2,3,23)}
            if head.get(2) != b"37.2.0.0" or head.get(3) != 23 or 23 not in head:
                continue
            gid = "hsar-" + hashlib.sha256(head[23]).hexdigest()
            if gid in hsar:
                continue
            keys = {visual_sha(r) for r in OpponentBoards().read(head[23]) if r["tier"] and r["minions"]}
            hsar[gid] = len(keys)
            signatures[gid].update(keys)
    summary = dict(native_fresh_and_excluded_sources_with_strict_rows=len(native_counts),
                   excluded_registered_native_groups_with_strict_rows=sum(
                       gid in release["source_exclusions"] for gid in native_counts),
                   unique_version_solo_hsar_streams=len(hsar), hsar_nonempty_streams=sum(bool(n) for n in hsar.values()),
                   source_signatures={k:sorted(v) for k,v in sorted(signatures.items())})
    save(LOCAL / "native-overlap-index.json", summary)
    print({k:v for k,v in summary.items() if k != "source_signatures"})


if __name__ == "__main__":
    main()
