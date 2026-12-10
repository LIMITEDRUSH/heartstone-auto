"""Independently check Stage 5 exam receipts and recompute paired placement intervals on CPU."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from build_firestone_season15_bank import save
from decode_firestone_dec05 import file_sha


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/curriculum-37.2/stage5-pilot"
RUNS = Path.home() / ".local/share/heartstone-37.2/runs"


def read(path):
    return json.loads(path.read_bytes())


def check_weights(plan):
    paths = {"script": "native bot"}
    for seed in plan["seeds"]:
        parent = RUNS / f"stage2-cold-budget-3m-v1/seed-{seed}"
        original = read(REPORT / "pilot-inputs.json")["parents"][str(seed)]
        if file_sha(parent / "policy-3000000.pt") != original:
            raise ValueError("Parent checksum mismatch")
        paths[f"{seed}-parent"] = original
        for arm in ("A", "B", "C"):
            folder = RUNS / f"stage5-firestone-pilot-v1/{arm}/seed-{seed}"
            sha = file_sha(folder / "policy-300000.pt")
            if sha != read(folder / "final.json")["policy_sha256"]:
                raise ValueError("Child checksum mismatch")
            paths[f"{seed}-{arm}"] = sha
    return paths


def rows_for(field, label, plan, sha, published):
    rows = []
    spec = plan["fields"][field]
    n, block = plan["games_per_field_per_policy"], plan["lobbies_per_block"]
    for i in range(0, n, block):
        directory = REPORT / "evaluation-games" / field / label / str(i)
        raw, receipt = directory / "games.json.gz", read(directory / "receipt.json")
        identity = receipt["identity"]
        expected = dict(field=field, label=label, bank=spec.get("bank_sha256"),
                        seed=spec["first_seed"] + i, games=min(block, n-i), policy_sha256=sha,
                        native=plan["native"], protocol_sha256=published["protocol_sha256"],
                        implementation_sha256=published["implementation_sha256"])
        if (file_sha(raw) != receipt["raw_sha256"] or
                any(identity[k] != v for k,v in expected.items())):
            raise ValueError(f"Receipt mismatch in {directory}")
        with gzip.open(raw) as stream:
            part = json.load(stream)
        if len(part) != expected["games"]:
            raise ValueError("Incomplete evaluation block")
        rows.extend(part)
    if [r["game"] for r in rows] != list(range(n)):
        raise ValueError("Nonunique or unordered lobby IDs")
    for row in rows:
        if row["actions"] <= 0 or row["outside_mask"] or row["rejected"] or not 1 <= row["placement"] <= 8:
            raise ValueError("Invalid recorded action or terminal placement")
        if row["recruits_reached"] != sorted(set(row["recruits_reached"])):
            raise ValueError("Ambiguous recruitment reach")
    return rows


def middle_and_rank(rows, published):
    ranks = np.array([r["placement"] for r in rows])
    expected = dict(mean=ranks.mean(), first=sum(ranks == 1), top4=sum(ranks <= 4), eighth=sum(ranks == 8))
    if any(published[k] != v for k,v in expected.items()):
        raise ValueError("Placement distribution mismatch")
    for turn in (7,8,9):
        key = str(turn)
        valid = [r["end_recruit"][key] for r in rows if key in r["end_recruit"]]
        reached = sum(turn in r["recruits_reached"] for r in rows)
        actual = published["middle"][key]
        if actual["reached"] != reached or actual["snapshot_count"] != len(valid):
            raise ValueError("Midgame coverage mismatch")
        for metric in ("tier", "board_size", "total_atk_hp"):
            if valid and np.median([r[metric] for r in valid]) != actual["median"][metric]:
                raise ValueError("Conditional median mismatch")
    return ranks


def verify():
    plan = read(REPORT / "evaluation-protocol.json")
    results_path = REPORT / "evaluation-results.json"
    pub = read(results_path)
    files = read(REPORT / "evaluator-implementation.json")
    if (file_sha(REPORT / "evaluation-protocol.json") != pub["protocol_sha256"] or
            file_sha(REPORT / "evaluator-implementation.json") != pub["implementation_sha256"] or
            any(file_sha(ROOT / "scripts" / f) != sha for f,sha in files.items())):
        raise ValueError("Evaluator code or protocol mismatch")
    weights = check_weights(plan)
    if pub["policy_sha256"] != weights or set(weights) != set(plan["labels"]):
        raise ValueError("Unexpected policies")
    primary, matched = {}, {}
    for field, summary in pub["fields"].items():
        ranks, paired_ids = {}, []
        for label in plan["labels"]:
            rows = rows_for(field, label, plan, weights[label], pub)
            ids = [r["initial_sha256"] for r in rows]
            if len(set(ids)) != len(rows) or (paired_ids and ids != paired_ids):
                raise ValueError("Paired lobbies differ")
            paired_ids = ids
            ranks[label] = middle_and_rank(rows, summary["policies"][label])
        digest = hashlib.sha256("".join(paired_ids).encode()).hexdigest()
        if summary["pairs_sha256"] != digest:
            raise ValueError("Lobby batch digest mismatch")
        matched[field] = digest
        n = len(paired_ids)
        sample = np.random.Generator(np.random.PCG64(179)).integers(0,n,(10_000,n))
        for key, comparison in summary["paired"].items():
            a,b = key.split("_minus_")
            diff = ranks[a] - ranks[b]
            mean = float(diff.mean())
            ci = np.quantile(diff[sample].mean(axis=1), [.025,.975]).tolist()
            if mean != comparison["mean_placement_difference"] or not np.allclose(ci, comparison["ci95"], atol=1e-12, rtol=0):
                raise ValueError(f"Paired result inconsistent for {field}: {key}")
            for name, event in (("first",lambda x:x==1),("top4",lambda x:x<=4),("eighth",lambda x:x==8)):
                d = event(ranks[a]).astype(int) - event(ranks[b]).astype(int)
                reported = comparison["rate_differences"][name]
                if (d.mean() != reported["estimate"] or
                        not np.allclose(np.quantile(d[sample].mean(axis=1), [.025,.975]), reported["ci95"])):
                    raise ValueError(f"Paired {name} rate mismatch")
            if field == "validation" and a.endswith("-C") and b.endswith(("-A","-B")):
                primary[key] = dict(mean=mean, ci95=ci)
    if set(matched) != set(plan["fields"]) or len(set(matched.values())) != len(matched) or len(primary) != 4:
        raise ValueError("Missing primary contrasts or expected fields")
    return dict(results_sha256=file_sha(results_path), fields=matched, primary=primary,
                scored_games=len(matched)*len(weights)*plan["games_per_field_per_policy"],
                scope="Independent CPU recomputation from hashed finished-lobby records. Intervals are conditional on the fixed validation library or script field.")


if __name__ == "__main__":
    result = verify()
    save(REPORT / "paired-verification.json", result)
    print(json.dumps(result))
