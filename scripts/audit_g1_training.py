"""Rebuild the G1 training lineage and paired diagnostics from original run artifacts."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1] / "results"
RUNS = Path.home() / ".local/share/heartstone-stage-a/runs"


def read(path):
    return json.loads((ROOT / path).read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tally(updates):
    return dict(iterations=len(updates), decisions=sum(r["decisions"] for r in updates),
                mean_logged_kl=mean(r["kl"] for r in updates),
                max_logged_clipfrac=max(r["clipfrac"] for r in updates))


def main():
    stages = {}
    policies = {k: sha(ROOT / f"stage-{k}/policy.pt") for k in "adefg"}
    expansion = read("stage-e/expansion.json")
    if (read("stage-d/protocol.json")["parent_sha256"] != policies["a"]
            or expansion["source_sha256"] != policies["d"]
            or read("stage-e/protocol.json")["parent_sha256"] != expansion["result_sha256"]
            or read("stage-f/protocol.json")["parent_sha256"] != policies["e"]
            or read("stage-g/protocol.json")["parent_sha256"] != policies["d"]):
        raise ValueError("Checkpoint provenance disagrees with the D1 fork")
    for k, name in (("d", "seven-library-ppo-v1"), ("e", "seven-library-full-v1"),
                    ("f", "seven-library-text-v1")):
        metrics = RUNS / name / "metrics.jsonl"
        raw = rows(metrics)
        sel = read(f"stage-{k}/selection.json")
        if sel["sha256"] != policies[k] or [r["iteration"] for r in raw] != list(range(1, len(raw) + 1)):
            raise ValueError(f"Unexpected checkpoint or missing original updates for {k}")
        stages[k.upper() + "1"] = dict(all=tally(raw), selected=tally(raw[:sel["selected"]]),
                                      logged_metrics_sha256=sha(metrics))
    decisions = sum(v["all"]["decisions"] for v in stages.values())
    g = read("stage-g/protocol.json")
    select = read("stage-g/selection.json")
    games = read("stage-g/full-games.json")
    exam = read("patch-37.2/transfer/recorded/G1.json")
    if sha(ROOT / "patch-37.2/transfer/exam-boards.json") != exam["exam"]["index_sha256"]:
        raise ValueError("G1 exam does not match the frozen bank")
    with (ROOT / "stage-g/tavernbench/strategy.csv").open(encoding="utf8") as f:
        items = list(csv.DictReader(f))
    correct = {}
    for name in ("A1", "D1", "G1", "paper"):
        matched = Counter()
        for r in items:
            kind = r["offered_kind"] if r["best"] == "buy" else r["best"]
            matched[kind] += int(r[name] == r["best"])
        correct[name] = dict(matched)
    splits = read("stage-b/protocol.json")["splits"]
    info = dict(
        old_build="36.6.3.253932", transfer_build="37.2.0.258741",
        lineage=dict(G1="A1 -> D1 at update 8 -> supervised G1", F1="A1 -> D1 -> widened E1 -> F1"),
        weights_sha256=policies, A1_ppo=tally(rows(ROOT / "stage-a/training/metrics.jsonl")),
        subsequent_ppo=stages, D_E_F_all_updates=decisions, paper_late_stage_decisions_approx=310000000,
        G1_inherited_ppo_after_A1=stages["D1"]["selected"]["decisions"],
        paper_source="https://arxiv.org/html/2610.33845v1#S6",
        G1_supervision=dict(training_games=g["train"]["games"], continuations_per_action=g["train"]["repeats_per_action"],
            retained=g["retained"], targets=g["targets"], selected_epoch=select["selected"],
            all_failed_game_guard=all(not x["guard"] for x in select["validation"].values()),
            parent_validation=select["D1_validation_games"], chosen_validation=select["validation"][str(select["selected"])]["games"]),
        strategy_correct_by_required_action=correct, recorded_old_splits={
            k: {"games": v["games"], "rows": v["rows"]} for k, v in splits.items()},
        old_holdout=dict(n=len(games["placements"]["recorded"]), **games["summary"]["recorded"]),
        transfer_recorded=dict(gradients=0, n=exam["games"], **exam["summary"]),
        earlier_level_curve=read("stage-b/leveling-probe.json")["guided_minus_unassisted"])
    out = ROOT / "diagnosis-37.2/training-audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
