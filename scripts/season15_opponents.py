"""Extract and deduplicate anonymous 37.2 pre-combat boards for a separate transfer exam."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from archive_local_boards import native_boards
from train_stage_a import write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,default=ROOT/"results/patch-37.2/transfer")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    signatures, rows = set(), []
    reasons = Counter()
    for path in args.logs:
        with path.open("rb") as f:
            fingerprint = hashlib.file_digest(f,"sha256").hexdigest()[:16]
        for row in native_boards(path, fingerprint):
            if str(row["client_build"])!="258741" or row["mode"]!="solo":
                reasons["other_build_or_mode"] += 1
                continue
            if not row["tier"] or not row["minions"]:
                reasons["missing_tier_or_empty"] += 1
                continue
            # Reconnects can re-emit a setup in a different CREATE_GAME segment.
            # Identical setups across logs are counted once, conservatively.
            record = {k:row[k] for k in ("turn","hero","tier","minions")}
            key = json.dumps(record, sort_keys=True)
            if key in signatures:
                reasons["duplicate_setup"] += 1
                continue
            signatures.add(key)
            rows.append(record)
    if not rows:
        raise ValueError("No eligible release-build boards")
    write_json(args.out/"exam-boards.json", {"build":258741,"timing":"end of first visible combat setup block",
        "rows":rows,"counts_by_turn":dict(sorted(Counter(r["turn"] for r in rows).items())),
        "rejected":dict(reasons),"role":"transfer test only; no training or checkpoint selection"})
    print(len(rows), dict(reasons), flush=True)


if __name__=="__main__":
    main()
