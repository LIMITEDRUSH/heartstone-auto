"""Read committed rollout updates and public validation games; no simulator, model, or GPU."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


RUN = Path.home() / ".local/share/heartstone-37.2/runs/curriculum-stage1-2seed-v1"
STAGE = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/stage1"
SEEDS = (19001, 29003)
WINDOWS = ((0, 300_000), (300_000, 1_000_000), (1_000_000, 3_000_000))
POLICY = re.compile(r"policy-seed-(19001|29003)-(0|300000|1000000|3000000)")


def read(path):
    return json.loads(path.read_bytes())


def fraction(a, b):
    return a / b if b else None


def ranks(counts):
    n = sum(counts)
    if not n:
        return dict(rank_counts_1_to_8=counts, terminal_games=0, non_eighth=0, non_eighth_rate=None,
                    mean_placement=None, mean_terminal_reward=None, terminal_reward_population_sd=None,
                    placement_entropy_bits=None, top_four_rate=None)
    probs = [x/n for x in counts]
    rewards = [1-2*i/7 for i in range(8)]
    mean_reward = sum(x*r for x,r in zip(probs,rewards))
    return dict(rank_counts_1_to_8=counts, terminal_games=n, non_eighth=n-counts[-1],
                non_eighth_rate=(n-counts[-1])/n, top_four_rate=sum(counts[:4])/n,
                mean_placement=sum((i+1)*v for i,v in enumerate(probs)),
                mean_terminal_reward=mean_reward, terminal_reward_population_sd=math.sqrt(sum(
                    p*(v-mean_reward)**2 for p,v in zip(probs,rewards))),
                placement_entropy_bits=-sum(v*math.log2(v) for v in probs if v))


def snapshot(root, seed):
    folder = root / f"seed-{seed}"
    if not (folder/"progress.json").exists():
        return [], None
    # publish() commits the numbered update first and atomically publishes progress last.
    # Reading the latter first defines an immutable prefix even if the next update arrives.
    progress = read(folder/"progress.json")
    cfg = read(folder/"protocol.json")
    if cfg["config"]["seed"] != seed or cfg["config"]["epochs"] != 1:
        raise ValueError("Unexpected training seed or optimization convention")
    rows = []
    for i in range(1, progress["iteration"]+1):
        row = read(folder/"updates"/f"{i:05d}.json")
        if (row["seed"] != cfg["seed_base"]+(i-1)*10_000 or len(row["rank_counts"]) != 8 or
                sum(row["rank_counts"]) != row["games"] or not 0 < row["used"] <= row["collected"] or
                not 0 < row["sample_seconds"] <= row["total_seconds"] or row["ppo"]["updates"] <= 0):
            raise ValueError(f"Inconsistent training update {seed}/{i}")
        rows.append(row)
    if (sum(r["used"] for r in rows) != progress["ppo_decisions"]
            or sum(r["collected"] for r in rows) != progress["collected_decisions"]
            or sum(r["games"] for r in rows) != progress["games"]
            or sum(r["ppo"]["updates"] for r in rows) != progress["optimizer_steps"]
            or not math.isclose(sum(r["total_seconds"] for r in rows), progress["active_seconds"])):
        raise ValueError("Progress record disagrees with immutable update prefix")
    return rows, dict(committed_iterations=len(rows), actual_ppo_decisions=progress["ppo_decisions"],
                      configuration_sha256=progress["configuration_sha256"], clip_threshold=cfg["config"]["clip"],
                      target_kl=cfg["config"]["target_kl"], minibatch_size=cfg["config"]["minibatch"])


def summarize(rows):
    count = len(rows)
    decisions = sum(r["used"] for r in rows)
    collected = sum(r["collected"] for r in rows)
    sample_s = sum(r["sample_seconds"] for r in rows)
    active_s = sum(r["total_seconds"] for r in rows)
    steps = sum(r["ppo"]["updates"] for r in rows)
    distribution = ranks([sum(r["rank_counts"][p] for r in rows) for p in range(8)])
    return dict(collect_update_cycles=count, rollout_decisions=collected, actual_ppo_decisions=decisions,
                collected_without_optimizer_exposure=collected-decisions, optimizer_exposure_fraction=fraction(decisions,collected),
                completed_training_episodes=distribution, terminal_steps_per_collected_decision=fraction(distribution["terminal_games"],collected),
                optimizer_steps=steps, skipped_minibatches=sum(r["ppo"]["skipped"] for r in rows),
                early_stopped_cycles=sum(int(r["ppo"]["early_stop"]) for r in rows),
                early_stopped_cycle_fraction=fraction(sum(int(r["ppo"]["early_stop"]) for r in rows),count),
                kl_mean_over_optimizer_steps=fraction(sum(r["ppo"]["kl"]*r["ppo"]["updates"] for r in rows), steps),
                clip_fraction_mean_over_optimizer_steps=fraction(sum(r["ppo"]["clipfrac"]*r["ppo"]["updates"] for r in rows), steps),
                maximum_cycle_mean_kl=max((r["ppo"]["kl"] for r in rows),default=None),
                rejected_actions=sum(r["rejected"] for r in rows), forced_actions=sum(r["forced"] for r in rows),
                rollout_and_batch_preparation_seconds=sample_s, training_active_seconds=active_s,
                collected_decisions_per_sampling_second=fraction(collected,sample_s),
                ppo_decisions_per_active_second=fraction(decisions,active_s),
                ppo_decisions_per_optimization_second=fraction(decisions,active_s-sample_s))


def validation(stage):
    # Validation has disjoint directories for model selection and possible extension.
    # Enumerate only these known locations; never discover other phases recursively.
    output = {}
    for folder in ("initial","extension"):
        directory = stage/"validation"/folder
        results, samples = {}, {}
        for path in sorted(directory.glob("*.json")):
            key = path.stem
            if key not in ("script","uniform") and not POLICY.fullmatch(key):
                continue
            meta = read(path)
            ident = meta["identity"]
            if ident["seed"] != {"initial":872_000_000,"extension":873_000_000}[folder] or ident["games"] != 128:
                raise ValueError("Unexpected validation protocol")
            raw = path.with_suffix(".games.jsonl.gz").read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta["raw_sha256"]:
                raise ValueError("Validation raw game record has changed")
            games = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
            if [r["game"] for r in games] != list(range(ident["games"])):
                raise ValueError("Validation game ids are not paired")
            places = [r["placement"] for r in games]
            counts = [places.count(k) for k in range(1,9)]
            if sum(counts) != len(games) or counts != [meta["summary"]["rank_counts"][str(k)] for k in range(1,9)]:
                raise ValueError("Validation ranks differ from the published summary")
            signals = ranks(counts)
            actions = sum(r["actions"] for r in games)
            signals.update(kind=ident["kind"], action_decisions=actions,
                           terminal_steps_per_decision=fraction(len(games),actions), raw_sha256=meta["raw_sha256"],
                           rejected=sum(r["rejected"] for r in games), outside_mask=sum(r["outside_mask"] for r in games))
            if POLICY.fullmatch(key):
                signals["training_budget"] = ident["budget"]
                signals["policy_sha256"] = ident["policy_sha256"]
            results[key], samples[key] = signals, places
        for key, values in samples.items():
            if POLICY.fullmatch(key):
                results[key]["paired_mean_place_minus_reference"] = {
                    ref: sum(a-b for a,b in zip(values,samples[ref],strict=True))/len(values)
                    for ref in ("script","uniform") if ref in samples}
        if results:
            output[folder] = results
    return output


def build(run, stage):
    aggregated = [[] for _ in WINDOWS]
    seeds = {}
    for seed in SEEDS:
        rows, progress = snapshot(run, seed)
        windows = [[] for _ in WINDOWS]
        start = 0
        for row in rows:
            stop = start + row["used"]
            i = next((i for i,(lo,hi) in enumerate(WINDOWS) if lo <= start < stop <= hi),None)
            if i is None:
                raise ValueError("Update spans a fixed budget boundary; do not apportion its complete games")
            windows[i].append(row)
            aggregated[i].append(row)
            start = stop
        seeds[seed] = dict(committed=progress, intervals=[
            dict(from_ppo_decisions=lo,through_ppo_decisions=hi,
                 status="complete" if start>=hi else "partial" if start>lo else "no_updates", **summarize(group))
            for (lo,hi),group in zip(WINDOWS,windows,strict=True)])
    return dict(scope="Stage 1 CPU-only read-only summary through each seed's last committed update",
                definitions=[
                    "Training rank counts cover ALL completed collected episodes, including actions subsequently omitted from PPO.",
                    "Rollout selection is stochastic under the current policy. Uniform validation samples uniformly among legal actions; random-weight policy validation is greedy. These are separate measurements.",
                    "Every completed game gets a terminal reward. Non-eighth rate, reward SD and entropy describe variation in that reward; terminal steps per decision describes its timing.",
                    "KL and clipping are means across executed optimizer minibatches, weighted by logged optimizer step counts. Maximum cycle mean KL is not the peak minibatch KL used by the early-stop rule.",
                    "Collected minus used combines sampler overshoot/thinning and any minibatches missed due to an early stop. Logged totals do not identify a separate per-episode PPO rank histogram.",
                    "Throughput uses summed active sampling/optimization time, excluding idle periods, checkpoint I/O after the timed update, and validation. Pooled throughput uses summed per-seed active time.",
                ], seeds=seeds, pooled_descriptive_intervals=[
                    dict(from_ppo_decisions_per_seed=lo,through_ppo_decisions_per_seed=hi,**summarize(group))
                    for (lo,hi),group in zip(WINDOWS,aggregated,strict=True)], public_validation=validation(stage))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--stage",type=Path,default=STAGE)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    path = args.out or args.stage/"learning-curve.json"
    report = build(args.run,args.stage)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    os.replace(f.name,path)
    print(json.dumps({s:v["committed"] for s,v in report["seeds"].items()}))
