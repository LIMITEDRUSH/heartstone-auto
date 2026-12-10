"""Run frozen policies on the official TavernBench paper split and compare released answers."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import torch
import taverngym
from bgagent import tavernbench as tb


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path.home() / ".local/share/heartstone-stage-a"
ENGINE = "fb61201a557ddd36a411cf44aac51ce4d9b606ce"
TRAINER = "e7a747f3b997ca88fa02670a591339ff91904f9d"
POLICIES = {"A1": "stage-a/policy.pt", "recorded": "stage-b/policy.pt", "control": "stage-b/control.pt"}
TRIALS = 256
SALT = 20261201  # independent of the label-generating stream, shared across options and policies
OUTCOMES = ("win", "tie", "loss")


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dump_rows(path, data):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")


def short_options(scorer, rec):
    if "perms" in rec:
        opts = scorer.from_perms(rec["state"], rec["perms"], rec["answers"])
        expected = len(rec["perms"])
    else:
        opts = scorer.from_ops(rec["state"], rec["options"])
        expected = len(rec["options"])
    if len(opts) != expected or not opts:
        raise ValueError(f"{rec['id']}: {len(opts)} of {expected} offered options executable")
    return opts


def learned_pick(scorer, rec):
    if "states" in rec:  # hero offers are represented by separate starting states
        values = [scorer.net(s, 0)[1] for s in rec["states"]]
        return rec["answers"][max(range(len(values)), key=values.__getitem__)]
    lp, _ = scorer.net(rec["state"], rec.get("seat", 0))
    actions = rec["map"]
    if lp is None or any(not math.isfinite(lp[int(a)]) for a in actions):
        raise ValueError(f"{rec['id']}: policy interface lacks an offered action")
    return actions[max(actions, key=lambda a: lp[int(a)])]


def combat_fact(engine, sc, rec):
    if sc == "B1":
        # Native combat.rs::first_attacker compares board size, then tavern tier.
        players = json.loads(rec["state"])["players"]
        a, b = [(len(p["board"]), p["tier"]) for p in players[:2]]
        return {"answer": "you" if a > b else "opponent" if b > a else "random"}
    game = engine.reseeded(engine.from_state(rec["state"]), SALT)
    if sc == "B5":
        res = engine.dbg(game, cmd="combat_preview", a=0, b=1, n=TRIALS, details=True)
        trials = res["trials"]
        if len(trials) != TRIALS or any(t["truncated"] for t in trials):
            raise ValueError(f"{rec['id']}: incomplete lethal-risk simulation")
        return {"answer": sum(min(t["damage_taken"], rec["cap"]) >= rec["health"] for t in trials) / TRIALS}
    res = engine.preview(game, n=TRIALS)
    if sc in ("B3", "B6"):
        return {k: res[k] for k in OUTCOMES}
    if sc == "B4":
        return {"answer": res["dmg_taken"]}
    if sc in ("B2", "R2"):
        return {"answer": max(OUTCOMES, key=res.__getitem__)}
    raise ValueError(sc)


def run_policy(engine, name, checkpoint, prompts, states, out, *, network_ablation=True):
    scorer = tb.Scorer(checkpoint, engine, "cpu")
    # Warm the inference path without reading any answer. Time the actual question adapter
    # and solver, excluding model loading, ablations, file I/O and grading.
    warm = next(r["state"] for r in states.values() if "state" in r)
    scorer.net(warm, 0)
    primary, plain = [], []
    def record(target, tid, response, seconds):
        target.append({"id": tid, "model": name, "response": json.dumps(response),
                       "error": None, "latency_s": seconds})
    for tid, p in prompts.items():
        if tid not in states:
            continue
        rec, sc = states[tid], p["scenario"]
        start = time.perf_counter()
        if sc in tb.LONG_TERM:
            answer = {"answer": learned_pick(scorer, rec)}
        elif sc in tb.NEXT_COMBAT:
            opts = short_options(scorer, rec)
            wins = [engine.preview(engine.reseeded(engine.from_state(o.states[-1]), SALT), n=TRIALS)["win"]
                    for o in opts]
            answer = {"answer": opts[max(range(len(wins)), key=wins.__getitem__)].answer}
        else:
            answer = combat_fact(engine, sc, rec)
        seconds = time.perf_counter() - start
        record(primary, tid, answer, seconds)
        if sc in tb.LONG_TERM:
            record(plain, tid, answer, seconds)
        elif network_ablation and name == "A1" and sc in tb.NEXT_COMBAT:
            start = time.perf_counter()
            opts = scorer.options(rec)
            pick = scorer.by_policy(opts)
            if pick is None:
                raise RuntimeError(tid)
            record(plain, tid, {"answer": pick}, time.perf_counter() - start)
    dump_rows(out / f"answers-{name}.jsonl", primary)
    if network_ablation and name == "A1":
        dump_rows(out / "answers-A1-network.jsonl", plain)
    print(f"{name}: {len(primary)} play questions completed", flush=True)


def make_report(bench, out, prompts, states, report):
    from tavernbench.score import load_answers, parse, score_answer
    labels, _ = report.load(bench / "data/eval")
    official = bench / "results/eval/tavernagent/answers.jsonl"
    systems = {"paper": official, **{n: out / f"answers-{n}.jsonl" for n in (*POLICIES, "A1-network")}}
    answers = {n: load_answers(p) for n, p in systems.items()}
    metrics, sc_acc = {}, {}
    play = set(prompts) - {k for k, p in prompts.items() if p["scenario"] in report.RULE}
    decisions = {k for k,p in prompts.items() if p["scenario"] in tb.DECISION_SCENARIOS}
    assert len(prompts) == 368 and len(play) == 288 and len(decisions) == 232
    for name, path in systems.items():
        assert set(answers[name]) & play == (decisions if name == "A1-network" else play)
        acc, cost = report.evaluate(labels, prompts, path)
        sc_acc[name] = acc
        metrics[name] = {"decision_23": sum(acc[s] for s in tb.DECISION_SCENARIOS) / 23,
                         "long_term_5": sum(acc[s] for s in tb.LONG_TERM) / 5,
                         "short_term_18": sum(acc[s] for s in tb.NEXT_COMBAT) / 18}
        if name != "A1-network":
            agg = report.summarize(acc)
            agg.pop("rule_score")
            agg["one_on_one_R2"] = agg.pop("rules")
            metrics[name].update(agg, real_time_play=cost["real_time_play"], median_seconds=cost["latency_median_s"])
    dump(out / "summary.json", metrics)
    details, counts = [], defaultdict(Counter)
    strategy = []
    for tid, p in prompts.items():
        sc = p["scenario"]
        kind = ("rules_excluded" if sc in report.RULE else "learned" if sc in tb.LONG_TERM
                else "lookahead" if sc in tb.NEXT_COMBAT else "combat_fact")
        item = {"id":tid, "scenario":sc, "method":kind}
        for name, aa in answers.items():
            if tid in aa and kind != "rules_excluded":
                got, _ = score_answer(labels[tid], aa[tid])
                item[name] = {"answer":parse(aa[tid]["response"]), "correct":got}
                counts[sc][name] += got
        if sc in tb.LONG_TERM:
            item["label"] = labels[tid]["answer"]
        if sc in ("N1", "N2"):
            rec, meta = states[tid], labels[tid]["meta"]
            action_types = {0: "end", 1: "refresh", 3: "upgrade"}
            lookup = {letter: ("buy" if 8 <= int(a) < 16 else action_types[int(a)])
                      for a, letter in rec["map"].items()}
            means = {rec["map"][str(a)]: v for a, v in zip(meta["actions"], meta["mean_place"], strict=True)}
            assert min(means, key=means.get) == item["label"]
            strategy.append({"id": tid, "turn":meta["turn"], "best":lookup[item["label"]],
                             **{n:lookup[item[n]["answer"]["answer"]] for n in ("paper", *POLICIES)},
                             "label_best_mean_place":means[item["label"]],
                             "label_A1_choice_mean_place":means[item["A1"]["answer"]["answer"]]})
        details.append(item)
    dump_rows(out / "items.jsonl", details)
    with (out / "strategy.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=strategy[0])
        writer.writeheader()
        writer.writerows(strategy)
    with (out / "scenarios.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario","category","items","method",*systems,"A1_minus_paper_pp"])
        for sc in sorted({p["scenario"] for p in prompts.values()}):
            subset = [r for r in details if r["scenario"] == sc]
            writer.writerow([sc, report.CATS[sc[0]], len(subset), subset[0]["method"],
                             *[counts[sc][n] if n in subset[0] else "" for n in systems],
                             round(100*(sc_acc["A1"][sc]-sc_acc["paper"][sc]),3) if sc not in report.RULE else ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--out", type=Path, default=ROOT / "results/tavernbench")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bench = args.stage / "AutoTavern/tavernbench"
    for repo, expected in ((bench.parent, ENGINE), (args.stage / "bg-tavern-agent", TRAINER)):
        if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip() != expected:
            raise RuntimeError(f"Source revision mismatch: {repo}")
    if taverngym.game_version() != "36.6.3.253932" or not taverngym.build_is_current(str(bench.parent)):
        raise RuntimeError("TavernGym binary does not match the pinned source")
    engine, report = tb.import_bench(bench)
    src = bench / "data/eval"
    prompts = {p["id"]:p for p in rows(src / "prompts.jsonl")}
    with gzip.open(src / "states.jsonl.gz","rb") as f:
        states = {r["id"]:r for r in map(json.loads, f)}
    assert set(states) == {k for k,p in prompts.items() if p["scenario"] not in report.RULE}
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    hashes = json.loads((ROOT/"results/stage-b/summary.json").read_bytes())["policy_checksums"]
    for name, path in POLICIES.items():
        checkpoint = ROOT / "results" / path
        if digest(checkpoint) != hashes[name]:
            raise RuntimeError(f"Checkpoint checksum mismatch: {name}")
        run_policy(engine, name, checkpoint, prompts, states, out)
    make_report(bench, out, prompts, states, report)
    dump(out / "protocol.json", {"engine_commit":ENGINE, "trainer_commit":TRAINER, "patch":taverngym.game_version(),
         "checkpoints":hashes, "data_sha256":{p.name:digest(p) for p in src.iterdir() if p.is_file()},
         "paper_answers_sha256":digest(bench/"results/eval/tavernagent/answers.jsonl"), "combats":TRIALS,
         "salt":SALT,"device":"cpu","torch_threads":1,"torch":str(torch.__version__),"platform":platform.platform()})
    print("Official scoring completed", flush=True)


if __name__ == "__main__":
    main()
