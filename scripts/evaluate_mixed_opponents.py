"""Validate matched PPO checkpoints and compare locked candidates on unseen simulation seeds."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import orjson
import torch

import diagnose_recorded_games as diag
import evaluate_season15_transfer as tr
from train_mixed_opponents import A1, A1_SHA, DATA, FROZEN, MILESTONES, check_banks, digest, read
from train_stage_a import run_lock, write_json


ROOT = tr.ROOT
OUT = ROOT / "results/diagnosis-37.2/matched-v2"
G1 = ROOT / "results/stage-g/policy.pt"
VAL_SEED, TEST_SEED = 131_000_000, 132_000_000
VAL_GAMES, TEST_GAMES = 128, 384
SCRIPT_MARGIN = 0.20
BASE = ("script", "A1", "G1")
HISTORICAL = ("A1", "C1", "D1", "E1", "F1", "G1")
DIAGNOSTIC_SHA = digest(Path(diag.__file__))
PROTOCOL_SHA = digest(Path(__file__))


def interval(values):
    rng = np.random.default_rng(179)
    values = np.asarray(values)
    means = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def verify_manifest(run, native, directory):
    spec = read(run / "checkpoints.json")
    protocol = read(run / "protocol.json")
    if (spec["native_hash"] != native or spec["source_a1_sha256"] != A1_SHA
            or spec["patch"] != "37.2.0.258741" or spec["scope"] != "37.2-cold-start-only"
            or spec["protocol_sha256"] != digest(run / "protocol.json")
            or protocol["native_rule_overrides"] != tr.season15_rules()
            or any(protocol["inputs"][k] != digest(directory / f"{k}.json") for k in ("train", "validation", "provenance"))
            or (protocol["validation_seed"], protocol["final_seed"], protocol["validation_games"], protocol["sealed_games"])
               != (VAL_SEED, TEST_SEED, VAL_GAMES, TEST_GAMES)):
        raise ValueError("Checkpoints and evaluation engine or A1 parent do not match")
    return spec


def resolve_artifact(run, entry):
    path = (run / entry["path"]).resolve()
    if not path.is_relative_to(run.resolve()) or digest(path) != entry["sha256"]:
        raise ValueError("Checkpoint path or fingerprint changed")
    return path


def environment():
    old = json.loads(subprocess.check_output([sys.executable, "-X", "utf8", "-c",
        "import taverngym as t; assert t.game_version() == '36.6.3.253932'; print(t.catalog_json())"]))
    sys.path.insert(0, str(tr.S15 / ".venv/Lib/site-packages"))
    import taverngym
    if taverngym.game_version() != "37.2.0.258741" or not taverngym.build_is_current(tr.S15 / "alternative"):
        raise ValueError("Expected current 37.2 build")
    catalog = json.loads(taverngym.catalog_json())
    mapping, _ = tr.card_mapping(old, catalog)
    return old, catalog, mapping, taverngym.build_info()["source_hash"]


def score(label, path, opponent, bank, bank_hash, seed, games, out, mapping, native, vectors):
    from optimize_recorded_boards import load_model
    replay = (4,) if opponent == "one-recorded" else tuple(range(1, 8)) if bank is not None else ()
    identity = dict(policy=label, source=digest(path) if path else "native-bot_action", native=native,
                    opponent=opponent, bank=bank_hash, seed=seed, games=games,
                    recorded_seats=list(replay), rules=tr.season15_rules(), evaluator=DIAGNOSTIC_SHA, protocol=PROTOCOL_SHA)
    prefix = out / f"{opponent}-{label}"
    target = prefix.with_suffix(".json")
    raw = prefix.with_suffix(".games.jsonl.gz")
    if target.exists():
        saved = read(target)
        if saved["identity"] != identity or digest(raw) != saved["raw_sha256"]:
            raise ValueError(f"Existing evaluation has different inputs: {target}")
        return saved
    model = None
    if label in HISTORICAL:
        model = tr.transfer(path, mapping, vectors if label == "F1" else None).cuda()
    elif path:
        model = load_model(path)
    records = diag.evaluate_policy(model, bank, seed, games, kind="script" if model is None else "policy",
                                   timewarp_enabled=True, recorded_seats=replay)
    summary = diag.summarize(records)
    if digest(Path(diag.__file__)) != DIAGNOSTIC_SHA or digest(Path(__file__)) != PROTOCOL_SHA:
        raise ValueError("Evaluation code changed during this run")
    payload = b"".join(orjson.dumps(dict(game=i, **r), option=orjson.OPT_NON_STR_KEYS) + b"\n"
                       for i, r in enumerate(records))
    temp = raw.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(payload, mtime=0))
    temp.replace(raw)
    summary.update(identity=identity, raw_sha256=digest(raw), mean_ci95=interval(summary["placements"]))
    write_json(target, summary)
    return summary


def mean(report):
    return report["placement_summary"]["mean"]


def choose(reports, budgets):
    candidates = [f"{arm}-{budget}" for budget in budgets for arm in ("script", "mixed")]
    eligible = [k for k in candidates if mean(reports["native"][k]) <= mean(reports["native"]["A1"]) + SCRIPT_MARGIN]
    def key(k):
        return (mean(reports["one-recorded"][k]), -reports["one-recorded"][k]["placement_summary"]["top4"],
                int(k.split("-")[1]), k)
    return min(eligible or candidates, key=key), bool(eligible)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("baselines", "curve", "select", "sealed"))
    ap.add_argument("--run", type=Path, default=tr.S15 / "runs/cold-matched-v1")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--banks", type=Path, default=DATA)
    ap.add_argument("--budget", type=int, choices=(100000, *MILESTONES), default=1000000)
    args = ap.parse_args()
    check_banks(args.banks)
    if digest(A1) != A1_SHA or digest(G1) != read(ROOT / "results/stage-g/selection.json")["sha256"]:
        raise ValueError("Reference weight has changed")
    torch.set_num_threads(2)
    old, catalog, mapping, native = environment()
    sealed = args.phase == "sealed"
    base_only = args.phase == "baselines"
    seed, games = (TEST_SEED, TEST_GAMES) if sealed else (VAL_SEED, VAL_GAMES)
    selection_file = args.out / "locked-selection.json"
    if sealed:
        locked = read(selection_file)
        if not locked.get("candidate") or not locked.get("validation_guard_passed"):
            raise ValueError("Validation did not qualify a candidate. The sealed seeds remain unused.")
    bank_file = FROZEN if sealed else args.banks / "validation.json"
    bank, info = diag.load_exam(bank_file, catalog)
    if info["rejected"]:
        raise ValueError("Evaluation bank contains unsupported boards")
    out = args.out / ("sealed" if sealed else "validation")
    out.mkdir(parents=True, exist_ok=True)
    paths = {"script": None, "A1": A1, "G1": G1}
    historical = read(ROOT / "results/diagnosis-37.2/transfer-timewarp/recorded/summary.json")
    if (historical["native_hash"] != native or historical["rules"] != tr.season15_rules()
            or set(historical["summary"]) != set(HISTORICAL)):
        raise ValueError("Missing corrected six-policy comparison")
    leader = min(HISTORICAL, key=lambda k: (historical["summary"][k]["mean"],
                                            -historical["summary"][k]["top4"], k))
    leader_dir = ROOT / f"results/stage-{leader[0].lower()}"
    paths[leader] = leader_dir / "policy.pt"
    references = tuple(dict.fromkeys((*BASE, leader)))
    vectors = tr.checkpoint_text_vectors(leader_dir / "card-features.pt", old, catalog) if leader == "F1" else None
    budgets = [args.budget] if args.phase == "curve" else list(MILESTONES)
    with run_lock(args.out):
        if not base_only:
            manifest = verify_manifest(args.run, native, args.banks)
            if sealed:
                locked = read(selection_file)
                if (locked["manifest"] != digest(args.run / "checkpoints.json")
                    or locked["validation_bank"] != digest(args.banks / "validation.json")
                    or locked["selection_code"] != digest(Path(__file__))):
                    raise ValueError("Selection no longer matches candidates, evaluator or bank")
                budgets = [int(locked["candidate"].split("-")[1])]
            for budget in budgets:
                for arm in ("script", "mixed"):
                    record = manifest["arms"][arm][str(budget)]
                    if record["decisions"] != budget:
                        raise ValueError("Unequal PPO decision budgets")
                    paths[f"{arm}-{budget}"] = resolve_artifact(args.run, record)
        reports = {}
        from optimize_recorded_boards import compare
        # Validation has one source per turn; seven copies create correlated mirror fights.
        # The original 11-source examiner still draws each of the seven seats independently.
        primary = "recorded" if sealed else "one-recorded"
        for name, opponents, fingerprint in ((primary, bank, digest(bank_file)), ("native", None, None)):
            reports[name] = {}
            for label, path in paths.items():
                reports[name][label] = score(label, path, name, opponents, fingerprint, seed, games, out, mapping, native, vectors)
            ranked = reports[name]
            contrasts = {x: {ref: compare(r["placements"], ranked[ref]["placements"]) for ref in references if x != ref}
                         for x, r in ranked.items()}
            for budget in budgets:
                a, b = f"mixed-{budget}", f"script-{budget}"
                if a in ranked and b in ranked:
                    contrasts[a][b] = compare(ranked[a]["placements"], ranked[b]["placements"])
            stage = f"curve-{args.budget}" if args.phase == "curve" else args.phase
            write_json(out / f"contrasts-{name}-{stage}.json", contrasts)
        if args.phase == "select":
            candidate, passed = choose(reports, budgets)
            lock = dict(candidate=candidate if passed else None, best_diagnostic=candidate,
                        validation_guard_passed=passed, selection_code=digest(Path(__file__)), native=native,
                        manifest=digest(args.run / "checkpoints.json"),
                        validation_bank=digest(bank_file), seed=seed, games=games,
                        protocol="lowest single-recorded-seat validation mean among candidates within +0.20 of A1 against bots;"
                                 " ties: top4, lower budget, label")
            if selection_file.exists() and read(selection_file) != lock:
                raise ValueError("A different validation selection has already been frozen")
            write_json(selection_file, lock)
        if sealed:
            candidate = locked["candidate"]
            comparisons = read(out / "contrasts-recorded-sealed.json")[candidate]
            native_diff = read(out / "contrasts-native-sealed.json")[candidate]["A1"]
            promoted = (locked["validation_guard_passed"]
                        and all(comparisons[k]["paired_seed_ci95"][1] < 0 for k in references)
                        and native_diff["paired_seed_ci95"][1] <= SCRIPT_MARGIN)
            write_json(out / "verdict.json", dict(candidate=candidate, promoted=promoted,
                comparisons=comparisons, native_vs_A1=native_diff, existing_leader=leader, games=games, seed=seed,
                scope="first-lobby simulator, conditional on known held-out source bank; new random seeds"))
        print({side: {k: round(mean(v), 4) for k, v in by_policy.items()} for side, by_policy in reports.items()})


if __name__ == "__main__":
    main()
