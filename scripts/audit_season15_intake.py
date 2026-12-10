"""Inventory player-provided 37.2 replay files against the frozen source ledger."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from hearthstone.enums import GameType

from archive_local_boards import native_boards
from prepare_season15_curriculum import EXAM, OUTPUT, board, digest, native_key
from read_netease_hsar import OpponentBoards, fields
from season15_hsar import visible_board
from train_stage_a import write_json


def candidate_paths(root):
    if root.is_file():
        yield root
    elif root.is_dir():
        yield from sorted(p for p in root.rglob("*") if p.is_file())
    else:
        raise FileNotFoundError(root)


def audit(native_roots, archive_roots):
    ledger = json.loads((OUTPUT / "provenance.json").read_bytes())
    allocations = ledger["sources"]
    released = defaultdict(set)
    for role, path in (("train", OUTPUT / "train.json"), ("validation", OUTPUT / "validation.json"),
                       ("frozen", EXAM)):
        payload = path.read_bytes()
        if digest(payload) != ledger[role + "_sha256"]:
            raise ValueError(f"{role} release differs from its ledger")
        for row in json.loads(payload)["rows"]:
            released[role].add(native_key(row))

    groups = defaultdict(dict)
    native_by_digest = set()
    named_sessions = set()
    for root in native_roots:
        for path in candidate_paths(root):
            if not (path.name.lower().startswith("power") and path.suffix.lower() == ".log"):
                continue
            with path.open("rb") as stream:
                file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if file_hash in native_by_digest:
                continue
            native_by_digest.add(file_hash)
            # Preserve existing native session IDs. Use file identity for loose donor files.
            session = path.parent.name
            key = session if session.startswith("Hearthstone_") else file_hash
            if key in named_sessions:
                raise ValueError("Distinct native files in the same session need explicit segment stitching")
            named_sessions.add(key)
            prefix = digest(("heartstone/s15/source/" + key).encode())[:20]
            for row in native_boards(path, prefix):
                if row["mode"] == "solo" and row["client_build"] == 258741 and row["minions"] and row["tier"]:
                    groups[row["game"]][native_key(row)] = board(row)

    members = defaultdict(set)
    native_by_signature = defaultdict(set)
    native_report = []
    recovered = defaultdict(set)
    for group, rows in sorted(groups.items()):
        info = allocations.get(group, {})
        role = info.get("role", "requires_source_review")
        for key, row in rows.items():
            signature = (visible_board(row), row["tier"])
            members[signature].add(group)
            native_by_signature[group].add(signature)
            if key in released[role]:
                recovered[role].add(key)
        native_report.append(dict(source_group=group, ledger_role=role, eligible_boards=len(rows),
                                  turns=sorted({r["turn"] for r in rows.values()})))
    for role in ("train", "validation", "frozen"):
        if recovered[role] != released[role]:
            raise ValueError(f"Missing locked {role} source data; include the original client logs")

    archives = []
    file_counts = []
    seen_payloads = set()
    for root in archive_roots:
        counts = Counter()
        for path in candidate_paths(root):
            with path.open("rb") as stream:
                if stream.read(4) != b"HSAR":
                    continue
                counts["hsar_files"] += 1
                header = {key: val for key, val in fields(stream.read()) if key in (2, 3, 23)}
            if header.get(2) != b"37.2.0.0" or header.get(3) != GameType.GT_BATTLEGROUNDS:
                continue
            counts["version_and_solo_files"] += 1
            payload = header[23]
            payload_hash = digest(payload)
            if payload_hash in seen_payloads:
                continue
            seen_payloads.add(payload_hash)
            rows = [r for r in OpponentBoards().read(payload) if r["minions"] and r["tier"]]
            signature = {(visible_board(r), r["tier"]) for r in rows}
            overlaps = Counter(g for s in signature for g in members[s])
            exact = sorted(g for g in overlaps if native_by_signature[g] == signature)
            archives.append(dict(stream_sha256=payload_hash, eligible_boards=len(rows),
                                 matches_native_entire_visible_history_and_tier=exact,
                                 shared_turn_setups_by_native_group=dict(sorted(overlaps.items())),
                                 eligible_setups_matching_frozen_exam=sum(native_key(r) in released["frozen"] for r in rows)))
        file_counts.append(dict(input_number=len(file_counts) + 1, **counts))
    return dict(build=258741, mode="solo", sampling="end_of_first_visible_combat_setup_block",
                hsar_version="37.2.0.0", exact_build_evidence="native BuildNumber",
                comparison="turn, hero, ordered card ID, attack, HP, golden and tavern tier",
                unobserved=["opposing original hand", "hidden counters", "server-only hotfix revision"],
                split_hashes={r: ledger[r + "_sha256"] for r in ("train", "validation", "frozen")},
                unique_native_files=len(native_by_digest), native_groups=native_report,
                reproduced_release_counts={r: len(recovered[r]) for r in ("train", "validation", "frozen")},
                archive_inputs=file_counts, unique_version_solo_streams=len(archives), streams=archives)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, nargs="+", required=True, help="Original client log folder plus optional additional logs")
    parser.add_argument("--archives", type=Path, nargs="+", required=True, help="Consented HSAR files or replay directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.native, args.archives)
    if args.out.exists() and json.loads(args.out.read_bytes()) != result:
        raise ValueError("Choose a new receipt path when the inventory changes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print({k: result[k] for k in ("unique_native_files", "reproduced_release_counts", "unique_version_solo_streams")})
