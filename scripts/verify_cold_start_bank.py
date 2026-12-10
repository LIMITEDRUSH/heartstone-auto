"""Repeat the locked CPU cold-start contrast with a different training bank."""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import verify_cold_start as reference


def sampler_sha256(path):
    source = path.read_text(encoding="utf-8")
    sampler = next(node for node in ast.parse(source).body
                   if isinstance(node, ast.FunctionDef) and node.name == "middle_boards")
    return hashlib.sha256(ast.get_source_segment(source, sampler).encode("utf-8")).hexdigest()


def compare(counterfactual, bank):
    old_path = reference.OUT / "parity.json"
    previous = json.loads(old_path.read_bytes())
    locked = json.loads((reference.OUT / "training-code.json").read_bytes())["files"]
    scripts = Path(__file__).resolve().parent
    converter = scripts / "evaluate_season15_transfer.py"
    for path in (old_path, reference.BANK, converter):
        if reference.digest(path) != locked[path.relative_to(reference.ROOT).as_posix()]:
            raise ValueError(f"Locked input changed: {path}")
    for name, expected in previous["code_sha256"].items():
        if reference.digest(scripts / name) != expected:
            raise ValueError(f"Locked parity source changed: {name}")
    trainer = scripts / "train_mixed_opponents.py"
    locked_sampler = "c09e70aa4881e0f1944799e6386a14f4b33a73b1ceef0141663cb58761fe8129"
    if sampler_sha256(trainer) != locked_sampler:
        raise ValueError("The within-turn replay strength sampler changed")

    bank_sha = reference.digest(bank)
    if bank_sha == previous["train_bank_sha256"]:
        raise ValueError("Training bank is identical to the locked bank")
    data = json.loads(bank.read_bytes())
    source_games = set(data["source_games"])
    if (data["role"] != "train" or data["build"] != 258741 or not source_games
            or source_games != {row["game"] for row in data["rows"]}):
        raise ValueError("Expected a 37.2 training bank grouped by original source game")
    builds = {
        "on": (reference.RUNTIME / ".venv/Lib/site-packages", reference.RUNTIME / "alternative"),
        "off": (counterfactual / "site", counterfactual / "source"),
    }
    outputs = {}
    with tempfile.TemporaryDirectory() as temp:
        for key, (site, source) in builds.items():
            out = Path(temp) / f"{key}.json"
            subprocess.run([sys.executable, __file__, str(counterfactual), str(bank),
                            "--worker", str(site), str(source), str(out)], check=True)
            outputs[key] = json.loads(out.read_bytes())

    if reference.digest(bank) != bank_sha or sampler_sha256(trainer) != locked_sampler:
        raise ValueError("The training bank or strength sampler changed during verification")
    enabled, disabled = outputs["on"], outputs["off"]
    if (enabled["native"], disabled["native"]) != (
        previous["native_hash"], previous["alternative_native_hash"]
    ):
        raise ValueError("The workers did not exercise the locked build pair")
    for key, worker in outputs.items():
        if (worker["table_sha256"] != previous["table_sha256"][key]
                or worker["config_sha256"] != previous["realized_rules_sha256"]
                or worker["positive"] != previous["positive_control"][key]):
            raise ValueError(f"Rules, card data or positive control changed for build {key}")
    if enabled["arms"] != disabled["arms"] or enabled["arms"]["mixed"]["injections"] <= 0:
        raise ValueError("Fresh trajectories diverged or replay injection was not exercised")
    if enabled["arms"]["script"] != previous["arms"]["script"]:
        raise ValueError("Training bank unexpectedly changed the script-only control")

    previous_mixed = previous["arms"]["mixed"]["per_game_trajectory_sha256"]
    expanded_mixed = enabled["arms"]["mixed"]["per_game_trajectory_sha256"]
    previous.update(
        train_bank_sha256=bank_sha,
        train_bank_source_games=len(source_games),
        train_bank_boards=len(data["rows"]),
        arms=enabled["arms"],
        reference_parity_sha256=reference.digest(old_path),
        middle_boards_sha256=locked_sampler,
        mixed_games_with_changed_trace_vs_reference=sum(
            a != b for a, b in zip(previous_mixed, expanded_mixed, strict=True)
        ),
        reproduction="Use the Stage A Python to run scripts/verify_cold_start_bank.py "
        "COUNTERFACTUAL_ROOT TRAIN_BANK; obtain COUNTERFACTUAL_ROOT from "
        "scripts/build_cold_start_control.py.",
    )
    previous["code_sha256"][Path(__file__).name] = reference.digest(Path(__file__))
    previous["code_sha256"][converter.name] = reference.digest(converter)
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counterfactual_root", type=Path)
    parser.add_argument("train_bank", type=Path)
    parser.add_argument("--worker", nargs=3, type=Path, metavar=("SITE", "SOURCE", "OUTPUT"))
    args = parser.parse_args()
    bank = args.train_bank.resolve()
    if args.worker:
        reference.BANK = bank
        reference.worker(*args.worker)
        return

    out = bank.with_name("parity.json")
    if out.exists():
        raise FileExistsError(out)
    report = compare(args.counterfactual_root.resolve(), bank)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(out)


if __name__ == "__main__":
    main()
