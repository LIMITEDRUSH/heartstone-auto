"""Measure which post-reset experiences the four reverse curricula actually generated."""
import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/policy-research/reverse-recruit-v1"
MILESTONES = (16, 64, 128, 192, 256, 320, 384, 448)


def read(path):
    return json.loads(path.read_bytes())


def load_rows(receipt):
    ref = receipt["trajectory"]
    path = Path(ref["path"])
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ref["sha256"]:
        raise ValueError(f"Changed training trajectory {path}")
    rows = json.loads(gzip.decompress(blob))
    if len(rows) != 32:
        raise ValueError(f"Incomplete terminal batch {path}")
    return rows


def origin(row):
    start = row["start"]
    return (row["native_seed"], start["origin"], start["turn"], start.get("pair"), start.get("future"))


def summarize(seed, first, last):
    counts = defaultdict(Counter)
    visited = defaultdict(lambda: defaultdict(Counter))
    updates = defaultdict(Counter)
    hashes = {}
    for i in range(first, last + 1):
        paired = {}
        for arm in ("winner", "sibling"):
            path = ROOT / str(seed) / arm / f"update-{i:03}.json"
            receipt = read(path)
            if (receipt["i"], receipt["seed"], receipt["role"]) != (i, seed, arm):
                raise ValueError(f"Incorrect checkpoint identity {path}")
            hashes[f"{arm}/{i}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows = paired[arm] = load_rows(receipt)
            for key in ("elective", "draws", "unique", "selected_paid", "selected_high_tier"):
                updates[arm][key] += receipt["metrics"][key]
            for row in rows:
                start = row["start"]
                rank = row["placement"]
                paid = any(a["price"] > 0 for a in row["upgrades"])
                stat = counts[f"{arm}/{start['origin']}"]
                stat["games"] += 1
                stat["rank_sum"] += rank
                stat["first"] += rank == 1
                stat["top4"] += rank <= 4
                stat["eighth"] += rank == 8
                stat["paid_after_start"] += paid
                stat["first_and_paid_after_start"] += rank == 1 and paid
                stat["had_paid_on_inherited_path"] += bool(start.get("paid_before"))
                if start["origin"] == "reset":
                    pair = visited[arm][start["pair"]]
                    pair["games"] += 1
                    pair["first"] += rank == 1
                    pair["paid_first"] += rank == 1 and paid
        if list(map(origin, paired["winner"])) != list(map(origin, paired["sibling"])):
            raise ValueError(f"Unmatched start or renewed future at {seed}/{i}")
    return dict(
        by_origin={k: dict(v, mean_rank=v["rank_sum"] / v["games"]) for k, v in counts.items()},
        reset_origins={arm: dict(distinct_pairs=len(pairs), ever_first=sum(v["first"] > 0 for v in pairs.values()),
                                 ever_paid_after_start_and_first=sum(v["paid_first"] > 0 for v in pairs.values()),
                                 at_least_two_firsts=sum(v["first"] >= 2 for v in pairs.values()),
                                 counts_by_pair=dict(pairs)) for arm, pairs in visited.items()},
        optimizer=dict(updates), receipts=hashes,
    )


def report(last):
    # First 16 is a nested engineering reading of the first T11 phase. Later windows never overlap.
    first = max(1, last - 63)
    result = dict(first_update=first, last_update=last,
                  training_protocol=hashlib.sha256((ROOT / "training-protocol.json").read_bytes()).hexdigest(),
                  scope="Stochastic training paths under changing weights. Paid after start excludes every "
                        "inherited tier and payment; the distinct reset pair denominator is shared and reused. "
                        "First-place paths need not contribute a paid decision to a sampled minibatch. "
                        "Normal evaluation and promotion use separate locked protocols.")
    result["seeds"] = {str(s): summarize(s, first, last) for s in (19001, 29003)}
    dest = ROOT / "coverage" / f"updates-{first:03}-{last:03}.json"
    if dest.exists():
        if read(dest) != json.loads(json.dumps(result)):
            raise ValueError(f"Previously reported evidence changed {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("last", type=int, choices=MILESTONES)
    report(parser.parse_args().last)
