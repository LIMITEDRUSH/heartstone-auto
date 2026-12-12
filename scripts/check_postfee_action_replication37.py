"""Estimate whether the first divergent recruit choice has repeatable credit on existing training paths."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse

import numpy as np
from describe_reverse_warbands37 import ROOT, archive, digest, frozen, read
from report_postpayment_credit37 import BOUNDARIES


TRAIN = ROOT / "postpayment-ppo-v1"
OUT = TRAIN / "action-replication"
SEEDS = (19001, 29003)
UPDATES = range(1, 65)


def register():
    frozen(OUT / "protocol.json", {
        "code": digest(Path(__file__)), "trainer": digest(TRAIN / "protocol.json"),
        "fit_only": "Previously observed training totals. Use ordinary public-baseline arm, all first 64 updates and both "
                    "seeds. No endpoint, sibling arm, evaluation data, new simulations or optimization. Each new opening "
                    "has four action-independent RNG streams on common native and source streams. Do not treat these as "
                    "independent new environment futures.",
        "question": "Does selecting between two different native action families using one sampled sequel predict "
                    "better rank in other policy-noise sequels of exactly the same realized opening? The existing "
                    "variance reduction of a whole suffix gradient does not establish useful local action ordering.",
        "assignment": "After the shared elective gold debit find the very first different native action in the four paths. "
                      "Keep a single branch point per root. Require exactly two distinct action IDs chosen twice each. "
                      "Primary subset requires different recorded families. Same-family and all balanced roots reported "
                      "separately. Log all other roots including no fee, identical paths and unbalanced choices. No ranking "
                      "or terminal state used for branching. Identical native action slots do not imply cross-game identity.",
        "score": "Use one of the two observed raw placements under each action to choose the lower-rank action. Score "
                 "the chosen option vs an even mixture on the OTHER placement of each action. Tied decision draws "
                 "abstain with zero gain. Average over all four disjoint train/score orientations per opening. "
                 "Also estimate squared conditional action-value difference by the corresponding independent products. "
                 "Both summaries conditional on natural split, current learner, source bank and shared environmental RNG.",
        "uncertainty": "Resample the 64 update blocks within each seed, 20000 times, preserving all roots within each. "
                       "97.5% percentile intervals for the two primary seed-specific rank gains. Counts and other "
                       "contrasts exploratory. Fresh-policy-noise conditional signal cannot prove alternative RNG or "
                       "cross-state ranking. Only consider a fresh-futures credit learner when each seed has at least "
                       "64 primary roots, point gain >=.10 vs even mixing, and a strictly positive lower limit.",
        "seed_keys": {s: [digest(TRAIN / str(s) / "public" / f"update-{i:03}.json") for i in UPDATES] for s in SEEDS},
    })


def measure(rows):
    first = rows[0]
    fee = first["first_fee"]
    if any(row["native_seed"] != first["native_seed"] or row["first_fee"] != fee or
           row["prefix_hash"] != first["prefix_hash"] for row in rows):
        raise ValueError("Mismatched native root or pre-payment decisions")
    ranks = [row["placement"] for row in rows]
    actions = [row["actions"] for row in rows]
    if len(rows) != 4 or any(rank not in range(1, 9) for rank in ranks):
        raise ValueError("Expected four complete sibling paths")
    if fee is None:
        if len(set(ranks)) != 1 or any(a != actions[0] for a in actions[1:]):
            raise ValueError("Unpaid control path changed")
        return {"status": "unpaid"}
    begin = fee["at"] + 1
    if fee["fee"] <= 0 or fee["gold_debited"] != fee["fee"] or any(a[:begin] != actions[0][:begin] for a in actions):
        raise ValueError("Invalid common paid prefix")
    for index in range(begin, min(map(len, actions))):
        choices = [a[index] for a in actions]
        counts = Counter(choices)
        if len(counts) > 1:
            break
    else:
        if len(set(map(len, actions))) != 1 or len(set(ranks)) != 1:
            return {"status": "no_aligned_action_difference", "ranks": ranks}
        return {"status": "identical"}
    record = {"status": "unbalanced", "decision": index, "actions": choices, "ranks": ranks}
    if sorted(counts.values()) != [2, 2]:
        return record
    options = sorted(counts)
    a, b = [[r for r, action in zip(ranks, choices) if action == option] for option in options]
    gains, squared = [], []
    for i, j in product(range(2), repeat=2):
        selection, other = b[j] - a[i], b[1-j] - a[1-i]
        gains.append(float(np.sign(selection)) * other / 2)
        squared.append(selection * other)
    families = np.searchsorted(BOUNDARIES, options, side="right").tolist()
    record.update(status="between_families" if families[0] != families[1] else "within_family",
                  gain=float(np.mean(gains)), squared_difference=float(np.mean(squared)))
    return record


def summarize(blocks, statuses, seed):
    selected = [[r for r in block if r["status"] in statuses] for block in blocks]
    counts = np.array([len(block) for block in selected])
    if not counts.sum():
        return {"roots": 0, "gain": None, "ci": None}
    terms = np.array([sum(r["gain"] for r in block) for block in selected])
    index = np.random.default_rng([seed, 71039]).integers(len(blocks), size=(20000, len(blocks)))
    den = counts[index].sum(axis=1)
    boot = terms[index].sum(axis=1)[den > 0] / den[den > 0]
    return {"roots": int(counts.sum()), "blocks": int((counts > 0).sum()), "gain": float(terms.sum() / counts.sum()),
            "ci": np.quantile(boot, [.0125, .9875]).tolist(),
            "squared_difference": float(np.mean([r["squared_difference"] for block in selected for r in block]))}


def run():
    design = read(OUT / "protocol.json")
    if design["code"] != digest(Path(__file__)):
        raise ValueError("Registered action-credit analysis changed")
    results = {}
    all_origins = set()
    for seed in SEEDS:
        blocks = []
        for i in UPDATES:
            path = TRAIN / str(seed) / "public" / f"update-{i:03}.json"
            if digest(path) != design["seed_keys"][str(seed)][i-1]:
                raise ValueError("Frozen training receipt changed")
            ref = read(path)["trajectory"]
            copies = archive(Path(ref["path"]), ref["sha256"])
            if len(copies) != 4 or any(len(copy) != 32 for copy in copies):
                raise ValueError("Incomplete rollout block")
            block = []
            for rows in zip(*copies, strict=True):
                root = rows[0]["native_seed"]
                if root in all_origins:
                    raise ValueError("Duplicate training opening")
                all_origins.add(root)
                block.append(dict(root=root, update=i, **measure(rows)))
            blocks.append(block)
        rows = sum(blocks, [])
        frozen(OUT / f"roots-{seed}.json", rows)
        between = summarize(blocks, {"between_families"}, seed)
        results[seed] = dict(denominators=Counter(r["status"] for r in rows), primary=between,
                             within=summarize(blocks, {"within_family"}, seed),
                             balanced=summarize(blocks, {"within_family", "between_families"}, seed),
                             eligible=between["roots"] >= 64 and between["gain"] >= .10 and between["ci"][0] > 0)
    frozen(OUT / "results.json", dict(by_seed=results, qualifies=all(x["eligible"] for x in results.values()),
                                      new_simulations=0, updates=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("register", "run"))
    if cli.parse_args().mode == "register":
        register()
    else:
        run()
