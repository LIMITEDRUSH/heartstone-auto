"""Fit conditional operation frequencies from the original offline training partition."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze


SOURCE = BASE.parent / "partial-behavior-offline-2026-12-11"
OUT = BASE / "recorded-operation-prior-v1"
OPS = ("buy_minion", "buy_spell", "play_minion", "cast_spell", "sell", "refresh")
PSEUDOCOUNT = 12


def load_training():
    prepared = json.loads((SOURCE / "prepared.json").read_bytes())
    files = {name: SOURCE / "prepared" / name for name in ("train-rows.json", "train-tensors.npz")}
    if {k:digest(v) for k,v in files.items()} != prepared["partition_hashes"]["train"]:
        raise ValueError("Offline training partition has changed")
    for name in ("config.json", "split-manifest.json"):
        if digest(SOURCE / name) != prepared["metadata_hashes"][name]:
            raise ValueError("Offline manifest or family definitions changed")
    manifest = json.loads((SOURCE / "split-manifest.json").read_bytes())
    groups = {x["source_game"]:x["grouping_component"] for x in manifest["sources"] if x["partition"]=="train"}
    rows = json.loads(files["train-rows.json"].read_bytes())
    by_id = {x["decision_id"]:x for x in rows}
    names = json.loads((SOURCE / "config.json").read_bytes())["families"]
    if len(by_id) != len(rows) or set(groups) != {x["source_game"] for x in rows} or len(groups)!=129:
        raise ValueError("Repeated decisions or unexpected training sources")
    examples = []
    with np.load(files["train-tensors.npz"], allow_pickle=False) as data:
        ids, targets = data["step_ids"][1:], data["family_y"]
        for row, (turn,tier,_,_), label in zip(rows, ids, targets, strict=True):
            if turn!=row["turn"] or names[label]!=row["family"] or row["history"][-1]!=row["decision_id"]:
                raise ValueError("Decision timing or label alignment changed")
            if not 2<=tier<=6 or len(row["history"])<2 or row["family"] not in OPS:
                continue
            prev = by_id[row["history"][-2]]
            source = row["source_game"]
            if prev["source_game"]!=source or prev["family"]!=row["previous_family"]:
                raise ValueError("Invalid certified predecessor")
            if prev["turn"]==turn and prev["family"] in OPS:
                examples.append((source, groups[source], int(turn), int(tier),
                                 OPS.index(prev["family"]), OPS.index(row["family"])))
    return examples


def fit(examples):
    pooled = np.zeros((11,7,len(OPS)), dtype=np.int64)
    paired = np.zeros((11,7,len(OPS),len(OPS)), dtype=np.int64)
    for _,_,turn,tier,previous,action in examples:
        pooled[turn,tier,action] += 1
        paired[turn,tier,previous,action] += 1
    counts = pooled.sum(axis=(0,1)) + 1
    marginal = counts / counts.sum()
    simple = (pooled + PSEUDOCOUNT*marginal) / (pooled.sum(-1, keepdims=True)+PSEUDOCOUNT)
    conditional = (paired + PSEUDOCOUNT*simple[:,:,None,:]) / (paired.sum(-1,keepdims=True)+PSEUDOCOUNT)
    if not np.allclose(simple.sum(-1),1) or not np.allclose(conditional.sum(-1),1):
        raise ValueError("Invalid fitted operation probabilities")
    return simple, conditional


def fold(group):
    return hashlib.sha256(("native-operation-37-2/" + group).encode()).digest()[0] % 2


def assess(examples):
    summaries, cluster = {}, defaultdict(list)
    for side in (0,1):
        simple, conditional = fit([row for row in examples if fold(row[1])!=side])
        held = [row for row in examples if fold(row[1])==side]
        per_source = defaultdict(list)
        for source,group,turn,tier,previous,target in held:
            p, q = simple[turn,tier], conditional[turn,tier,previous]
            per_source[source,group].append([-np.log(p[target]), -np.log(q[target]),
                                            float(p.argmax()==target), float(q.argmax()==target)])
        means = []
        for (_,group), values in per_source.items():
            avg = np.mean(values, axis=0)
            means.append(avg)
            cluster[side,group].append(avg[0]-avg[1])
        measures = np.mean(means, axis=0)
        summaries[side] = dict(sources=len(means), groups=len({x[1] for x in per_source}), decisions=len(held),
                               simple_nll=measures[0], previous_nll=measures[1], nll_gain=measures[0]-measures[1],
                               simple_accuracy=measures[2], previous_accuracy=measures[3])
    rng = np.random.default_rng(372129)
    totals, sizes = np.zeros(6000), np.zeros(6000)
    for side in (0,1):
        groups = [v for (k,_),v in cluster.items() if k==side]
        indices = rng.integers(0,len(groups),(len(totals),len(groups)))
        totals += np.asarray([sum(g) for g in groups])[indices].sum(1)
        sizes += np.asarray([len(g) for g in groups])[indices].sum(1)
    interval = np.quantile(totals/sizes,[.025,.975]).tolist()
    qualifies = all(v["sources"]>=32 and v["decisions"]>=512 and v["nll_gain"]>=.05
                    for v in summaries.values()) and interval[0]>0
    return dict(folds=summaries, component_interval=interval, qualifies=bool(qualifies))


def main():
    OUT.mkdir(exist_ok=True)
    freeze(OUT / "protocol.json", dict(driver=digest(Path(__file__)), families=OPS,
        preparation=digest(SOURCE / "prepared.json"), inputs=["prepared/train-rows.json","prepared/train-tensors.npz"],
        selection="Original 129 training sources only. Tier 2..6, turns 1..10, certified immediate predecessor "
        "in the same turn. Current and previous actions both belong to the six specified operating families. "
        "Estimate the distribution conditional on this support. No upgrade, end, slot, unknown gold, rating "
        "or outcome is a training target. Frozen offline test and development examples remain unused.",
        estimator="Compare turn-by-tier counts shrunk toward global counts with prior mass 12 to conditional "
        "counts with immediate previous family, shrunk toward the turn-by-tier model with the same mass. "
        "Two reciprocal folds by SHA-256 of the existing deduplication/recorder component. Source-equal NLL "
        "and accuracy, bootstrap whole components within fold (6000 draws).",
        qualification="Each held fold >=32 sources, >=512 decisions and >=.05 nats source-equal NLL gain; "
        "combined cluster 95% lower bound positive. A pass admits a native training comparison of conditional "
        "and marginal operation guidance only. Both eventual deployment policies must act autonomously."
    ))
    rows = load_training()
    result = assess(rows)
    freeze(OUT / "source-evidence.json", result)
    if result["qualifies"]:
        simple, conditional = fit(rows)
        freeze(OUT / "priors.json", dict(operation_order=OPS, n=len(rows), sources=len({x[0] for x in rows}),
                                        simple=simple.tolist(), conditional=conditional.tolist()))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
