"""Publish the effective configuration, committed checkpoints, training logs and paired learning curve."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from train_stage_a import write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path.home() / ".local/share/heartstone-37.2/runs/cold-matched-v1"
OUT = ROOT / "results/diagnosis-37.2"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy_stats(path):
    data = read(path)
    stats = dict(data["placement_summary"])
    p = data["placements"]
    stats.update(seventh=p.count(7), eighth=p.count(8), n=len(p), mean_ci95=data["mean_ci95"])
    for t in (7, 8, 9):
        row = data["turns"].get(str(t))
        if row:
            stats[f"turn_{t}"] = dict(reached=row["reached_recruit"], alive_next=row["reached_next_recruit"],
                medians_among_end_actions=row["end_action_medians"], n_end_actions=row["end_action_n"])
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    run = args.run
    manifest = read(run / "checkpoints.json")
    if manifest["protocol_sha256"] != sha(run / "protocol.json"):
        raise ValueError("Training protocol fingerprint changed")
    published = args.out / "cold-start/training"
    published.mkdir(parents=True, exist_ok=True)
    write_json(published / "protocol.json", read(run / "protocol.json"))
    write_json(published / "checkpoint-index.json", dict(local_run=run.name, **manifest))
    summary = {}
    for arm, checkpoints in manifest["arms"].items():
        max_decisions = max(map(int, checkpoints))
        logs = [read(run / arm / f"update-{i:03}.json") for i in range(1, max_decisions // 10000 + 1)]
        if any(row["iteration"] != i or row["admitted"] != 10000 for i, row in enumerate(logs, start=1)):
            raise ValueError("Unexpected optimizer budget or missing update")
        if any(sha(run / v["path"]) != v["sha256"] for v in checkpoints.values()):
            raise ValueError("Durable checkpoint does not match the published fingerprint")
        payload = "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in logs)
        target = published / f"{arm}-updates.jsonl"
        temp = target.with_suffix(".tmp")
        temp.write_bytes(payload.encode())
        temp.replace(target)
        curve = {}
        for mark in (20000, 100000, 1000000, 3000000):
            if str(mark) not in checkpoints:
                continue
            sample = logs[:mark // 10000]
            curve[mark] = dict(ppo_decisions=mark, seconds=sum(r["elapsed_s"] for r in sample),
                completed_games=sum(r["completed_episodes"] for r in sample), minibatch_steps=sum(r["updates"] for r in sample),
                mean_kl=mean(r["kl"] for r in sample), mean_clip_fraction=mean(r["clipfrac"] for r in sample),
                rejected=sum(r["rejected"] for r in sample), dropped=sum(r["dropped"] for r in sample),
                minor_shops=sum(r["learner_minor_games"] for r in sample), major_shops=sum(r["learner_major_games"] for r in sample))
        summary[arm] = curve
    evaluation = {}
    for phase in ("validation", "sealed"):
        evaluation[phase] = {}
        for p in sorted((args.out / "matched-v2" / phase).glob("*.json")):
            if p.name.startswith(("recorded-", "one-recorded-", "native-")):
                evaluation[phase][p.stem] = policy_stats(p)
    write_json(published / "summary.json", dict(native=manifest["native_hash"], scope=manifest["scope"],
        runs=summary, exams=evaluation, units="one paired training seed schedule; intervals conditional on opponent bank"))
    print({k: max(map(int, v)) for k, v in manifest["arms"].items()})


if __name__ == "__main__":
    main()
