"""Repeat a frozen PPO policy versus A1 on fresh seeds and a second board source."""
import argparse
from collections import defaultdict
import json

import torch

from optimize_recorded_boards import PARENT, ROOT, compare, evaluate_games, load_model, load_recordings, sha, write_json
from train_library_ppo import stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=["D1", "F1"], default="D1")
    name = parser.parse_args().candidate
    torch.set_num_threads(2)
    stage = ROOT / "results" / ("stage-" + name[0].lower())
    selected = json.loads((stage / "selection.json").read_bytes())
    if sha(stage / "policy.pt") != selected["sha256"]:
        raise ValueError("Candidate has changed since selection")
    heldout = json.loads((ROOT / "results/stage-b/protocol.json").read_bytes())["splits"]["test"]["game_ids"]
    results = {}
    baseline_path = ROOT / "results/stage-d/confirmation.json"
    baseline = json.loads(baseline_path.read_bytes()) if name != "D1" and baseline_path.is_file() else None
    for source, seed in (("netease-hsar", 102_000_000), ("client-log", 103_000_000)):
        groups, _ = load_recordings(source)
        keys = heldout if source == "netease-hsar" else sorted(groups)
        bank = defaultdict(list)
        for key in keys:
            for entry in groups[key]:
                bank[entry["turn"]].append(entry)
        if baseline:
            previous = baseline["results"][source]
            if (baseline["A1_sha256"], previous["seed"], previous["games_per_policy"], previous["source_boards"]) != (sha(PARENT), seed, 384, sum(map(len, bank.values()))):
                raise ValueError("Cannot reuse A1 placements for a different exam")
            old = previous["placements"]["A1"]
        else:
            old = evaluate_games(load_model(PARENT), bank, seed, 384)
        placements = {"A1":old, name:evaluate_games(load_model(stage/"policy.pt"), bank, seed, 384)}
        results[source] = dict(seed=seed, games_per_policy=384, source_groups=len(keys),
                               source_boards=sum(map(len, bank.values())), placements=placements,
                               summary={n:stats(v) for n,v in placements.items()},
                               paired_difference=compare(placements[name], placements["A1"]))
        print(source, results[source]["paired_difference"], flush=True)
    write_json(stage / "confirmation.json", dict(
        question=f"Does {name}'s initial improvement recur on new seeds and on an additional client-log bank?",
        role="follow-up, specified after the first holdout result", A1_sha256=sha(PARENT),
        results=results, **{f"{name}_sha256":selected["sha256"]}))


if __name__ == "__main__":
    main()
