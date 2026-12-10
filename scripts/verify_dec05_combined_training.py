"""Combine two frozen Firestone training releases and measure opponents faced by frozen policies."""
from collections import Counter
import json

import torch

import scale_stage2_cold as run
from build_firestone_season15_bank import save
from curriculum37_model import load_policy
import diagnose_recorded_games as diag
from measure_stage4_encounters import COUNT, SEED, measure
from optimize_recorded_boards import RecordedSeats
from verify_stage5_native_reserve import sampler_audit


LOCAL = run.old.stage1.S15
REPORT = run.old.ROOT / "results/curriculum-37.2/firestone-dec05"
SOURCES = (
    ("original", LOCAL / "firestone-258741/train.json",
     run.old.ROOT / "results/diagnosis-37.2/opponents/firestone-258741/release.json"),
    ("dec05", LOCAL / "firestone-dec05/banks/train.json", REPORT / "banks/release.json"),
)


def merge():
    games, rows, manifests = set(), [], {}
    for name, path, receipt in SOURCES:
        checksum = run.old.get_json(receipt)["roles"]["train"]["sha256"]
        run.old.expect_sha(path, checksum)
        bank = run.old.get_json(path)
        members = set(bank["source_games"])
        if (bank["role"] != "train" or bank["build"] != 258741 or members & games or
                len(members) != len(bank["source_games"]) or
                members != {r["game"] for r in bank["rows"]} or
                any(r["split"] != "train" or r["source_game"] != r["game"] for r in bank["rows"])):
            raise ValueError(f"Invalid training membership in {name}")
        games.update(members)
        rows.extend(bank["rows"])
        manifests[name] = dict(bank_sha256=checksum, games=len(members), boards=len(bank["rows"]))
    data = dict(build=258741, role="train", source_games=sorted(games),
                counts_by_turn=dict(sorted(Counter(r["turn"] for r in rows).items())), rows=rows)
    path = LOCAL / "firestone-dec05/combined-training/train.json"
    checksum = save(path, data)
    return path, checksum, data, manifests


def main():
    path, checksum, data, manifests = merge()
    engine = run.exam.full_environment()
    if engine.game_version() != "37.2.0.258741" or engine.build_info()["source_hash"] != "6c2afe6701810e7c":
        raise ValueError("Unexpected simulator build")
    bank, info = diag.load_exam(path, json.loads(engine.catalog_json()))
    if info["rejected"] or info["unique_boards"] != len(data["rows"]):
        raise ValueError("Native loader lost admitted rows")
    previous = run.old.get_json(REPORT.parent / "stage4/encounters.json")
    if (previous["lobby_seed"] != SEED or previous["lobbies_per_policy"] != COUNT or
            previous["bank_sha256"] != manifests["original"]["bank_sha256"]):
        raise ValueError("Previous encounter study used a different design")
    collection = sampler_audit(data["rows"], RecordedSeats.draw)
    policies = {}
    for seed in run.SEEDS:
        folder = run.ROOT / f"seed-{seed}"
        policy = folder / f"policy-{run.TARGET}.pt"
        sha = run.old.get_json(folder / "final.json")["policy_sha256"]
        run.old.expect_sha(policy, sha)
        if previous["by_policy"][str(seed)]["checkpoint_sha256"] != sha:
            raise ValueError("Previous encounter policy changed")
        with torch.inference_mode():
            policies[str(seed)] = dict(checkpoint_sha256=sha, **measure(engine, load_policy(policy, "cuda"), bank))
    report = dict(build=engine.game_version(), native=engine.build_info()["source_hash"],
                  inputs=manifests, bank_sha256=checksum, source_games=len(data["source_games"]),
                  boards=info["unique_boards"], counts_by_turn=data["counts_by_turn"],
                  lobby_seed=SEED, lobbies_per_policy=COUNT, by_policy=policies,
                  seven_seat_diversity=collection, effective_ppo_decisions_added=0,
                  scope="Two frozen Stage 2 policies play matched lobbies on the combined training source bank. Actual turn-stamped native scout and combat records include ghosts. Board strength is summed attack plus health. Seven-seat source diversity uses a separate 256 keyed draws per turn. Neither study uses validation or holdout games.")
    save(REPORT / "combined-training.json", report)
    print(json.dumps({k: report[k] for k in ("source_games", "boards", "bank_sha256", "lobbies_per_policy")}))


if __name__ == "__main__":
    main()
