"""Run the prespecified fixed-budget mixed-opponent contrast on the expanded release."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from statistics import mean

import torch

import evaluate_mixed_opponents as ev
import train_mixed_opponents as tr


BANK = tr.DATA / "v2"
OUTPUT = BANK / "experiment"
HISTORICAL = tr.S15 / "runs/cold-matched-v1"
RUN = tr.S15 / "runs/cold-intake-v2-1m"
BUDGET = 1_000_000
SEED = 176_000_000


def locked_json(path, value):
    if path.exists() and tr.read(path) != json.loads(json.dumps(value)):
        raise ValueError(f"Existing record has different inputs: {path}")
    if not path.exists():
        tr.write_json(path, value)


def references():
    index = tr.read(tr.DATA.parent / "cold-start/training/checkpoint-index.json")
    if index["protocol_sha256"] != tr.digest(HISTORICAL / "protocol.json"):
        raise ValueError("Historical control protocol mismatch")
    control = ev.resolve_artifact(HISTORICAL, index["arms"]["mixed"][str(BUDGET)])
    champion = ev.resolve_artifact(HISTORICAL, index["arms"]["script"]["3000000"])
    return control, champion


def train():
    # Rerun the live release check with the unmodified, archived training code,
    # then require the equivalent two-build proof for the replacement bank.
    code = tr.read(tr.DATA.parent / "cold-start/training-code.json")
    for name, sha in code["files"].items():
        if tr.digest(tr.ROOT / name) != sha:
            raise ValueError(f"Historical dependency changed: {name}")
    repo = ["git", "-C", str(tr.DEFAULT_TRAINER)]
    if subprocess.check_output(repo + ["rev-parse", "HEAD"], text=True).strip() != tr.UPSTREAM:
        raise ValueError("Historical PPO checkout differs")
    subprocess.run(repo + ["diff", "--quiet", "HEAD", "--", "bgagent"], check=True)
    gate = tr.require_release(True, tr.DATA)
    original = tr.read(tr.DATA.parent / "cold-start/parity.json")
    proof = tr.read(BANK / "parity.json")
    for key in ("status", "restriction", "rules", "native_hash", "alternative_native_hash",
                "table_sha256", "realized_rules_sha256", "full_training_gate", "positive_control"):
        if proof[key] != original[key]:
            raise ValueError(f"Expanded bank parity mismatch: {key}")
    if proof["train_bank_sha256"] != tr.digest(BANK / "train.json"):
        raise ValueError("Parity was verified against different data")
    for name, sha in proof["code_sha256"].items():
        if tr.digest(tr.ROOT / "scripts" / name) != sha:
            raise ValueError(f"Parity implementation changed: {name}")
    for arm, seats in tr.ARMS.items():
        check = proof["arms"][arm]
        if (check["replay_seats"] != list(seats) or check["games"] != 32
                or len(check["per_game_trajectory_sha256"]) != check["games"]
                or not check["observed_timewarp_seat_turns"]):
            raise ValueError(f"Incomplete twin-build check for {arm}")
    sizes = tr.check_banks(BANK)
    if (sizes["train"]["games"] <= 2 or tr.digest(BANK / "validation.json") != tr.digest(tr.DATA / "validation.json")):
        raise ValueError("Expected new training sources and identical validation")
    control, champion = references()
    parent, raw, inputs = tr.init_data(False, BANK, RUN, gate)
    from optimize_recorded_boards import load_model
    old = tr.read(HISTORICAL / "protocol.json")
    config = asdict(tr.configure(parent, "mixed"))
    config["init_from"] = "frozen-A1"
    if (json.loads(json.dumps(config)) != old["configs"]["mixed"] or
            tr.weights_hash(load_model(parent)) != old["initial_weights_sha256"]):
        raise ValueError("Initial model or training configuration differs from control")
    bank = tr.middle_boards(raw)
    spec = dict(simulator=gate["native_hash"], code=tr.digest(Path(__file__)),
                data=inputs, parity=tr.digest(BANK / "parity.json"),
                source_identity=tr.digest(BANK / "source-identity.json"),
                rules=proof["rules"], sizes=sizes, reference_protocol=tr.digest(HISTORICAL / "protocol.json"),
                historical_control=tr.digest(control), reference_champion=tr.digest(champion),
                intake_protocol=tr.digest(tr.DATA / "intake-experiment.md"),
                raw_and_sampled_by_turn={k: [len(raw[k]), len(v)] for k, v in bank.items()},
                initial=old["initial_weights_sha256"], train_seed=tr.SEED, decisions=BUDGET,
                validation_seed=ev.VAL_SEED, paired_seed=SEED, paired_games=384)
    locked_json(RUN / "protocol.json", spec)
    locked_json(OUTPUT / "protocol.json", spec)
    rows = tr.train_arm(RUN, parent, "mixed", bank, BUDGET // tr.QUOTA, False, True)
    if (len(rows) != BUDGET // tr.QUOTA or sum(r["admitted"] for r in rows) != BUDGET
            or any(r["dropped"] or r["rejected"] or r["skipped"] for r in rows)):
        raise ValueError("Sampling or optimization failed the fixed-budget checks")
    locked_json(OUTPUT / "updates.json", rows)
    summary = dict(checkpoints={n: tr.digest(RUN / "mixed" / f"policy-{n}.pt") for n in (100_000, BUDGET)},
                   completed_games=sum(r["completed_episodes"] for r in rows),
                   decisions=BUDGET, mean_kl=mean(r["kl"] for r in rows),
                   mean_clip_fraction=mean(r["clipfrac"] for r in rows))
    locked_json(OUTPUT / "training.json", summary)


def evaluate():
    from diagnose_recorded_games import load_exam
    control, champion = references()
    spec = tr.read(OUTPUT / "protocol.json")
    trained = tr.read(OUTPUT / "training.json")
    _, catalog, mapping, native = ev.environment()
    from optimize_recorded_boards import compare
    if (spec != tr.read(RUN / "protocol.json") or spec["simulator"] != native or
            spec["data"]["train"] != tr.digest(BANK / "train.json") or
            spec["historical_control"] != tr.digest(control) or spec["reference_champion"] != tr.digest(champion)):
        raise ValueError("Locked training or reference inputs changed")
    validation = BANK / "validation.json"
    old_index = tr.read(tr.DATA.parent / "cold-start/training/checkpoint-index.json")
    for phase, name, path, seed, games, budget in (
        ("validation-100k", "one-recorded", validation, ev.VAL_SEED, 128, 100_000),
        ("validation-1m", "one-recorded", validation, ev.VAL_SEED, 128, BUDGET),
        ("paired-1m", "recorded", tr.FROZEN, SEED, 384, BUDGET),
    ):
        out = OUTPUT / phase
        out.mkdir(exist_ok=True)
        checkpoint = RUN / "mixed" / f"policy-{budget}.pt"
        if tr.digest(checkpoint) != trained["checkpoints"][str(budget)]:
            raise ValueError("Locked candidate checkpoint changed")
        bank, info = load_exam(path, catalog)
        if info["rejected"]:
            raise ValueError("Evaluation encountered unsupported cards")
        paths = {"previous-mixed": ev.resolve_artifact(HISTORICAL, old_index["arms"]["mixed"][str(budget)]),
                 "expanded-mixed": checkpoint}
        if phase == "paired-1m":
            paths.update({"script": None, "promoted-3m": champion})
        results = {label: ev.score(label, model, name, bank, tr.digest(path), seed, games, out, mapping, native, None)
                   for label, model in paths.items()}
        primary = results["expanded-mixed"]["placements"]
        locked_json(out / "contrasts.json", {k: compare(primary, v["placements"]) for k, v in results.items()
                                             if k != "expanded-mixed"})
        print(phase, {k: ev.mean(v) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4 if args.stage == "train" else 2)
    with tr.run_lock(RUN):
        if args.stage == "train":
            train()
        else:
            evaluate()
