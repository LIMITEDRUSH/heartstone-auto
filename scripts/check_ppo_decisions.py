"""Evaluate frozen PPO policies on generated openings and Discover choices from Stage C."""
import json

import numpy as np
import torch

from generate_long_term_decisions import CACHE, KINDS
from optimize_recorded_boards import ROOT, load_model, sha, write_json
from train_long_term import measure, read_split


def main():
    torch.set_num_threads(2)
    data, info = read_split(CACHE, "test")
    reference = json.loads((ROOT / "results/stage-c/synthetic-test.json").read_bytes())
    if info["sha256_concatenated_shard_digests"] != reference["sha256_concatenated_shard_digests"]:
        raise ValueError("The continuation labels differ from the original held-out set")
    groups, inverse = np.unique(data["seed"].cpu().numpy(), return_inverse=True)
    kinds = data["kind"].cpu().numpy()
    draws = np.random.default_rng(20261201).integers(len(groups), size=(5000, len(groups)))
    models, hashes = {}, {}
    for name in ("A1", "C1", "D1", "E1", "F1"):
        folder = ROOT / "results" / ("stage-" + name[0].lower())
        checkpoint = folder / "policy.pt"
        hashes[name] = sha(checkpoint)
        score, regret = measure(load_model(checkpoint), data)
        if name == "A1":
            baseline = regret
        by_game = np.full((len(groups), len(KINDS)), np.nan)
        by_game[inverse, kinds] = regret - baseline
        boot = np.nanmean(by_game[draws], axis=1)
        if name in ("A1", "C1") and abs(score["mean_regret"] - reference["results"][name]["mean_regret"]) > 1e-6:
            raise ValueError("The previous continuation evaluation did not reproduce")
        models[name] = {**score, "macro_difference_vs_A1_ci95": np.quantile(boot.mean(1), [0.025, 0.975]).tolist()}
    write_json(ROOT / "results/stage-e/synthetic-test.json", dict(**info, models=models, policy_sha256=hashes))


if __name__ == "__main__":
    main()
