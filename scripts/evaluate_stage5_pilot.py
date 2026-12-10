"""Evaluate six Stage 5 pilot policies on the predeclared recorded validation and script fields."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import scale_stage2_cold as run
import scale_stage2_exam as exam
import verify_curriculum37_stage1_verdict as audit
from build_firestone_season15_bank import group_hash
from curriculum37_model import load_policy
from train_stage_a import run_lock
from verify_scale_stage2_exam import deltas, middle


LOCAL = run.old.stage1.S15
REPORT = run.REPORT.parent / "stage5-pilot"
PILOT = LOCAL / "runs/stage5-firestone-pilot-v1"
PROTOCOL = REPORT / "evaluation-protocol.json"
DATA = LOCAL / "firestone-dec05"
RELEASE = run.REPORT.parent / "firestone-dec05/banks/release.json"
DRIVERS = ("evaluate_stage5_pilot.py", "scale_stage2_exam.py", "diagnose_recorded_games.py",
           "curriculum37_model.py", "optimize_recorded_boards.py", "verify_scale_stage2_exam.py",
           "verify_curriculum37_stage1_verdict.py")


def sources():
    return {name: run.FINGERPRINT(Path(__file__).with_name(name)) for name in DRIVERS}


def validation_bank(engine, protocol):
    plan = protocol["fields"]["validation"]
    release = audit.read(RELEASE)
    path = DATA / "banks/validation.json"
    run.old.expect_sha(path, plan["bank_sha256"])
    data = audit.read(path)
    sources = set(data["source_games"])
    if (data["role"] != "validation" or data["build"] != 258741 or
            len(sources) != plan["ordinary_source_games"] or group_hash(sources) != plan["source_set_sha256"]
            or release["roles"]["validation"]["sha256"] != plan["bank_sha256"]):
        raise ValueError("Wrong validation release")
    roles_path = DATA / "roles.json"
    run.old.expect_sha(roles_path, release["roles_sha256"])
    role_entries = audit.read(roles_path)["files"]
    recorders = {x["recorder_group"] for x in role_entries if x["source_game"] in sources}
    if (len(recorders) != plan["recorder_groups"] or any(x["role"] != "validation" and
            (x["source_game"] in sources or x["recorder_group"] in recorders) for x in role_entries) or
            any(r["game"] not in sources or r["split"] != "validation" for r in data["rows"])):
        raise ValueError("Validation recorder or source overlap")
    train = audit.read(DATA / "combined-training/train.json")
    receipt = audit.read(run.REPORT.parent / "firestone-dec05/combined-training.json")
    run.old.expect_sha(DATA / "combined-training/train.json", receipt["bank_sha256"])
    if sources.intersection(train["source_games"]):
        raise ValueError("Validation source in training bank")
    bank, info = exam.diag.load_exam(path, json.loads(engine.catalog_json()))
    if info["unique_boards"] != plan["boards"] or info["rejected"]:
        raise ValueError("Validation board load failure")
    return bank


def weights(plan):
    lineage = audit.read(run.REPORT / "lineage-audit.json")
    paths = {"script": (None, "native bot")}
    for s in plan["seeds"]:
        for arm in ("parent", "A", "B", "C"):
            if arm == "parent":
                folder = run.ROOT / f"seed-{s}"
                amount = 3_000_000
                sha = lineage["seeds"][str(s)]["final"]["policy_sha256"]
            else:
                folder = PILOT / arm / f"seed-{s}"
                amount = 300_000
                receipt = audit.read(folder / "final.json")
                if (receipt["seed"], receipt["arm"], receipt["budget"], receipt["parent_policy_sha256"]) != (
                        s, arm, amount, lineage["seeds"][str(s)]["final"]["policy_sha256"]):
                    raise ValueError(f"Checkpoint lineage mismatch for {arm}/{s}")
                sha = receipt["policy_sha256"]
            path = folder / f"policy-{amount}.pt"
            run.old.expect_sha(path, sha)
            paths[f"{s}-{arm}"] = (path, sha)
    if list(paths) != plan["labels"] or len({p[1] for p in paths.values()}) != len(paths):
        raise ValueError("Expected all distinct pilot checkpoint labels")
    return paths


def summarize(rows):
    ranks, stats = audit.rows_summary(rows)
    stats["first"] = stats["rank_counts"]["1"]
    stats["rates"] = {key: stats[key] / len(rows) for key in ("first", "top4", "eighth")}
    stats["middle"] = middle(rows)
    for values in stats["middle"].values():
        values["reached_rate"] = values["reached"] / len(rows)
    return ranks, stats


def compare(rows, refs, ranks, baseline):
    comparison, rates = deltas(rows, refs, ranks, baseline)
    return dict(**comparison, rate_differences=rates)


def verify_rows(rows, n, expected):
    if ([r["game"] for r in rows] != list(range(n)) or len({r["initial_sha256"] for r in rows}) != n
            or any(r["rejected"] or r["outside_mask"] or r["actions"] <= 0 for r in rows)):
        raise ValueError("Game identity or action check failed")
    if expected is not None and [r["initial_sha256"] for r in rows] != expected:
        raise ValueError("Reference lobby pairing changed")


def check_exam_seeds(plan):
    """Compare actual native first-episode IDs across the training lineage and paired exam fields."""
    seeds = set()
    historical = {}
    for field in plan["fields"].values():
        group = audit.episode_seeds(field["first_seed"], plan["games_per_field_per_policy"], plan["lobbies_per_block"])
        if len(group) != plan["games_per_field_per_policy"] or group & seeds:
            raise ValueError("Repeated native exam seed")
        seeds.update(group)
    for s in plan["seeds"]:
        roots = {"stage1": [audit.RUN / f"seed-{s}"],
                 "stage2": [run.PARENT / f"seed-{s}", run.ROOT / f"seed-{s}"],
                 **{arm:[PILOT / arm / f"seed-{s}"] for arm in ("A","B","C")}}
        for name, folders in roots.items():
            width = audit.read(audit.RUN / f"seed-{s}/protocol.json")["config"]["n_games"]
            if name in ("A","B","C"):
                width = audit.read(REPORT / "training-protocol.json")["configs"][name][str(s)]["n_games"]
            elif name == "stage2":
                width = audit.read(folders[0] / "protocol.json")["config"]["n_games"]
            ids, used = set(), 0
            for folder in folders:
                for file in sorted((folder / "updates").glob("*.json")):
                    update = audit.read(file)
                    raw = audit.episode_seeds(update["seed"], update["games"], width)
                    if raw & ids or not seeds.isdisjoint(raw):
                        raise ValueError(f"Repeated native seed for {name}/{s}")
                    ids.update(raw)
                    used += update["used"]
            if used != (300_000 if name in ("A","B","C") else 3_000_000):
                raise ValueError(f"Incomplete decision ledger for {name}/{s}")
            historical[f"{name}/{s}"] = len(ids)
    previous = dict(stage1_discovery=([*run.exam.prior.VALIDATION_SEEDS.values()], 128),
                    stage1_confirmation=([x for v in run.exam.prior.CONFIRMATION_SEEDS.values() for x in v.values()],256),
                    stage2_discovery=([x for v in run.exam.DISCOVERY.values() for x in v.values()],128),
                    stage2_confirmation=([x for v in run.exam.CONFIRMATION.values() for x in v.values()],256),
                    stage2_budget_exam=(list(run.TESTS.values()),256))
    for name,(starts,n) in previous.items():
        ids = set().union(*(audit.episode_seeds(start,n,32) for start in starts))
        if seeds & ids:
            raise ValueError(f"Previously scored native seeds in {name}")
        historical[name] = len(ids)
    run.freeze(REPORT / "evaluation-seeds.json", dict(exam_episodes=len(seeds), training_and_past_exam_native_ids=historical,
               overlaps_with_exam=0, native_episode_zero_ids_sha256=hashlib.sha256(
                   b"".join(seed.to_bytes(8,"little") for seed in sorted(seeds))).hexdigest()))


def smoke():
    plan = audit.read(PROTOCOL)
    engine = run.exam.full_environment()
    training = DATA / "banks/train.json"
    release = audit.read(RELEASE)
    run.old.expect_sha(training, release["roles"]["train"]["sha256"])
    bank, info = exam.diag.load_exam(training, json.loads(engine.catalog_json()))
    if info["rejected"] or info["unique_boards"] != release["roles"]["train"]["boards"]:
        raise ValueError("Smoke training bank rejected")
    details = {}
    for i, (field, boardset) in enumerate((("script", None), ("training", bank))):
        seed = 1_706_000_000 + i*1000
        left = exam.score_block(engine, None, boardset, seed, 2, 0)
        right = exam.score_block(engine, None, boardset, seed, 2, 0)
        verify_rows(left, 2, None)
        verify_rows(right, 2, [r["initial_sha256"] for r in left])
        if left != right:
            raise ValueError("CPU duplicate run produced different outcomes")
        ranks, stats = summarize(left)
        diff = compare(left, right, ranks, ranks)
        if diff["ci95"] != [0.,0.]:
            raise ValueError("Paired bootstrap changed identical samples")
        details[field] = dict(action_count=stats["actions"], paired_lobbies=len(left),
                              init_sha256=[r["initial_sha256"] for r in left], zero_delta_ci95=diff["ci95"])
    from bgagent import evaluation
    parent_path = run.ROOT / "seed-19001/policy-3000000.pt"
    parent_hash = audit.read(run.REPORT / "lineage-audit.json")["seeds"]["19001"]["final"]["policy_sha256"]
    run.old.expect_sha(parent_path, parent_hash)
    model = load_policy(parent_path, "cpu")
    choose = evaluation._choose
    def cpu_choose(net, features, cards, mask, sample, device, amp, rng):
        return choose(net, features, cards, mask, sample, torch.device("cpu"), False, rng)
    with patch.object(evaluation, "_choose", side_effect=cpu_choose):
        rows = exam.score_block(engine, model, bank, 1_706_002_000, 2, 0)
    verify_rows(rows, 2, None)
    _, parent_stats = summarize(rows)
    details["parent_policy_cpu"] = dict(policy_sha256=parent_hash, games=2, actions=parent_stats["actions"],
                                        outside_mask=parent_stats["outside_mask"], rejected=parent_stats["rejected"])
    run.freeze(REPORT / "evaluator-smoke.json", dict(native=plan["native"], protocol=run.FINGERPRINT(PROTOCOL),
               device="CPU; script repeats in both fields and an FP32 parent inference smoke on training boards",
               fields=details))


def evaluate():
    plan = audit.read(PROTOCOL)
    if audit.read(PILOT / "state.json")["state"] != "complete" or (PILOT / "pause.requested").exists():
        raise ValueError("All pilot branches must be complete and active before evaluation")
    engine = run.exam.full_environment()
    script_hashes = sources()
    run.freeze(REPORT / "evaluator-implementation.json", script_hashes)
    identity_summary = dict(native=engine.build_info()["source_hash"], protocol_sha256=run.FINGERPRINT(PROTOCOL),
                            implementation_sha256=run.FINGERPRINT(REPORT / "evaluator-implementation.json"))
    if identity_summary["native"] != plan["native"]:
        raise ValueError("Unexpected engine")
    final = weights(plan)
    check_exam_seeds(plan)
    n = plan["games_per_field_per_policy"]
    batch = plan["lobbies_per_block"]
    bank = validation_bank(engine, plan)
    initial_by_field = {}
    all_fields = {}
    for field, spec in plan["fields"].items():
        per_label, stats, ranks, paired = {}, {}, {}, {}
        expected = None
        for label, (path, fingerprint) in final.items():
            model = load_policy(path, "cuda") if path else None
            rows = []
            for first in range(0, n, batch):
                seed = spec["first_seed"] + first
                count = min(batch, n-first)
                identity = dict(**identity_summary, field=field, label=label, policy_sha256=fingerprint,
                                bank=spec.get("bank_sha256"), seed=seed, games=count,
                                inference="greedy CUDA BF16" if path else "native bot_action(0)")
                folder = REPORT / "evaluation-games" / field / label / str(first)
                rows += exam.cached_block(folder, identity, lambda: exam.score_block(
                    engine, model, bank if field == "validation" else None, seed, count, first))
            verify_rows(rows, n, expected)
            if expected is None:
                expected = [r["initial_sha256"] for r in rows]
                if set(expected).intersection(initial_by_field):
                    raise ValueError("Duplicate initialization across fields")
                initial_by_field.update(dict.fromkeys(expected, field))
            per_label[label] = rows
            ranks[label], stats[label] = summarize(rows)
            del model
            torch.cuda.empty_cache()
            print(f"{field} {label}: {n} raw lobbies verified", flush=True)
        for s in plan["seeds"]:
            for arm, ref in (("C", "A"), ("C", "B"), ("A", "parent"), ("B", "parent"), ("C", "parent"),
                             ("parent", "script"), ("A", "script"), ("B", "script"), ("C", "script")):
                label = f"{s}-{arm}"
                base = "script" if ref == "script" else f"{s}-{ref}"
                paired[f"{label}_minus_{base}"] = compare(per_label[label], per_label[base], ranks[label], ranks[base])
        report = dict(paired_lobbies=n, policies=stats, paired=paired, pairs_sha256=
                      hashlib.sha256("".join(expected).encode()).hexdigest())
        run.freeze(REPORT / f"evaluation-{field}.json", report)
        all_fields[field] = report
    run.freeze(REPORT / "evaluation-results.json", dict(**identity_summary, fields=all_fields,
               policy_sha256={k:v[1] for k,v in final.items()}, source_games=40, boards=336,
               scope=plan["intervals"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("smoke","run"))
    action = cli.parse_args().action
    torch.set_num_threads(2)
    if action == "smoke":
        smoke()
    else:
        # Use the trainer's OS lock to keep training and terminal evaluation off the same GPU.
        with run_lock(PILOT):
            evaluate()
