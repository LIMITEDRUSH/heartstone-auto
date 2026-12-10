"""Verify Stage 3 CPU pairings, result summaries, replay source and disjoint native lobby seeds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import verify_curriculum37_stage1_verdict as audit


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path.home() / ".local/share/heartstone-37.2/runs"
SEEDS = (19001, 29003)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/curriculum-37.2/stage3")
    args = parser.parse_args()
    out = args.directory
    plan = audit.read(out / "protocol.json")
    result = audit.read(out / "paired.json")
    raw = audit.read(out / "replay-fields.json")
    if (audit.sha(out / "protocol.json") != result["plan_sha256"] or plan["native"] != "6c2afe6701810e7c"
            or audit.sha(ROOT / "scripts/check_stage3_replay_view.py") != raw["analysis_sha256"]
            or audit.sha(ROOT / "scripts/check_stage3_common_view.py") != plan["sources"]["check_stage3_common_view.py"]):
        raise ValueError("Experiment identity mismatch")
    ranks, reference = {}, None
    actions = 0
    for label in plan["arms"]:
        path = out / f"{label}.json"
        data = audit.read(path)
        rows = data["games"]
        if (audit.sha(path) != result["arms"][label]["sha256"] or len(rows) != plan["lobbies"]
                or any(r["rejected"] or r["outside_mask"] for r in rows)):
            raise ValueError("Unexpected evaluation record")
        lobbies = [r["lobby_sha256"] for r in rows]
        if reference is not None and lobbies != reference or len(set(lobbies)) != len(rows):
            raise ValueError("Invalid pairing")
        reference = lobbies
        values = np.asarray([r["placement"] for r in rows])
        if (np.min(values) < 1 or np.max(values)>8 or np.mean(values) != result["arms"][label]["mean"]
                or result["arms"][label]["top4"] != int((values<=4).sum())
                or result["arms"][label]["eighth"] != int((values==8).sum())):
            raise ValueError("Placement results changed")
        ranks[label] = values
        actions += sum(r["actions"] for r in rows)
    for seed in SEEDS:
        for label,target in (("reduced_minus_baseline",f"{seed}-baseline"),("reduced_minus_bot","script")):
            check = audit.paired(ranks[f"{seed}-reduced"], ranks[target])
            if check != result["paired"][str(seed)][label]:
                raise ValueError("Paired statistics mismatch")
    tested = audit.episode_seeds(plan["seed"], plan["lobbies"], 32)
    others = {}
    for seed in SEEDS:
        for stage, directories in ((1, ("curriculum-stage1-2seed-v1",)),
                                   (2, ("curriculum-stage2-cold-v1","stage2-cold-budget-3m-v1"))):
            folder = f"seed-{seed}"
            protocol = audit.read(RUNS / directories[0] / folder / "protocol.json")
            training = set()
            used = 0
            for directory in directories:
                for p in sorted((RUNS / directory / folder / "updates").glob("*.json")):
                    batch = audit.read(p)
                    training.update(audit.episode_seeds(batch["seed"], batch["games"], protocol["config"]["n_games"]))
                    used += batch["used"]
            if used != 3_000_000 or training & tested:
                raise ValueError("Incomplete training or shared simulator lobby")
            others[f"stage{stage}-{seed}"] = len(training)
    for start in (958_000_000,959_000_000):
        if tested & audit.episode_seeds(start,256,32):
            raise ValueError("Overlap with Stage 2 budget exam")
    verdict = dict(verified=True, jointly_initialized_lobbies=len(tested),
                   policies_and_view_conditions=len(ranks), completed_games=len(tested)*len(ranks),
                   focal_actions=actions, distinct_from_training_lobbies=others,
                   distinct_from_both_prior_256_lobby_fields=True, replay_training_sources=raw["training_sources"],
                   replay_training_boards=raw["eligible_source_turns"], client_UI_parity="unverified",
                   files={f:audit.sha(out/f) for f in ("protocol.json","paired.json","replay-fields.json")},
                   source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target = out/"verification.json"
    if target.exists() and audit.read(target)!=verdict:
        raise ValueError("Existing verification differs")
    target.write_text(json.dumps(verdict,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(verdict),flush=True)


if __name__=="__main__":
    main()
