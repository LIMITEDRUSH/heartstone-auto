"""Exercise the pilot's actual restore path on CPU using a protected rolling generation."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

import train_stage5_pilot as pilot


def main():
    torch.set_num_threads(2)
    arm, seed = "A", 19001
    folder = pilot.ROOT / arm / f"seed-{seed}"
    receipts = sorted(folder.glob("gen-*.json"), reverse=True)
    if len(receipts) < 2:
        raise ValueError("The training worker needs to commit two generations first")
    newest, fallback = receipts[:2]
    previous = pilot.old.get_json(fallback)
    current = pilot.old.get_json(newest)
    protocol = pilot.old.get_json(pilot.ROOT / "protocol.json")
    loader = pilot.old.load_policy
    report_path = pilot.REPORT / "fallback-check.json"
    if report_path.exists():
        raise ValueError("Recovery test already published")
    # Only the prior archive is hard-linked. All deliberately damaged files are newly created.
    with tempfile.TemporaryDirectory(dir=pilot.ROOT) as temp:
        branch = Path(temp)/arm/f"seed-{seed}"
        branch.mkdir(parents=True)
        (branch/fallback.name).write_bytes(fallback.read_bytes())
        os.link(fallback.with_suffix(".pt"), (branch/fallback.name).with_suffix(".pt"))
        cut = (branch/newest.name).with_suffix(".pt.partial")
        cut.write_bytes(b"incomplete isolated temporary archive")
        results = {}
        with patch.object(pilot, "ROOT", Path(temp)), patch.object(pilot, "REPORT", Path(temp)/"public"), \
                patch.object(pilot.old, "load_policy", side_effect=lambda path, _:loader(path,"cpu")):
            for case in ("incomplete_newer_partial", "corrupt_newer_generation"):
                if case == "corrupt_newer_generation":
                    (branch/newest.name).write_bytes(newest.read_bytes())
                    (branch/newest.name).with_suffix(".pt").write_bytes(b"damaged isolated archive")
                restored = pilot.Arm(arm,seed,protocol,(None,None))
                s = restored.status
                if (not restored.restored or s["ppo_decisions"] != previous["ppo_decisions"] or
                        s["next_rollout_seed"] != pilot.SEEDS[seed]+10_000*s["iteration"]):
                    raise ValueError("Did not select the verified earlier generation")
                results[case] = dict(ppo_decisions=s["ppo_decisions"],next_rollout_seed=s["next_rollout_seed"],
                                      adamw_step=s["optimizer_steps"],tensor_device=str(restored.model.card.projection.device))
                del restored
    evidence = dict(seed=seed,arm=arm,valid_archive_sha256=previous["sha256"],
                    damaged_copy_expected_sha256=current["sha256"],cases=results,
                    scope="CPU-only process used the real branch loader. Only copies in a separate temporary directory were damaged; the GPU worker's checkpoints were never changed.")
    pilot.prior.freeze(report_path,evidence)
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
