"""Compare the frozen C1, its A1 parent and released TavernAgent answers on the paper split."""

import argparse
import csv
import gzip
import json
import subprocess
from collections import Counter

import torch
import taverngym
from bgagent import tavernbench as tb
import evaluate_tavernbench as prior


def csv_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def write_choice_details(out, labels, details, names):
    choices = []
    for row in details:
        if row["scenario"] != "D4":
            continue
        meta = labels[row["id"]]["meta"]
        means = meta["mean_place"]
        best = row["label"]
        rec = {"id":row["id"], "turn":meta["turn"], "kind":meta["pending"],
               "best_option":best, "best_mean_place":means[best]}
        for name in names:
            option = row[name]["answer"]["answer"]
            rec[name] = option
            rec[name+"_mean_place"] = means[option]
        choices.append(rec)
    csv_rows(out/"long-term-choices.csv",choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-ppo", action="store_true", help="compare frozen D1, E1 and F1 to C1, A1 and the released agent")
    parser.add_argument("--specialist", action="store_true", help="compare G1 against the completed paper-patch PPO evaluation")
    args = parser.parse_args()
    args.library_ppo |= args.specialist
    torch.set_num_threads(1)
    base = prior.ROOT / "results"
    out = base / ("stage-e/tavernbench" if args.library_ppo else "stage-c/tavernbench")
    if args.specialist:
        out = base / "stage-g/tavernbench"
    out.mkdir(parents=True, exist_ok=True)
    bench = prior.STAGE / "AutoTavern/tavernbench"
    for repo, commit in ((bench.parent, prior.ENGINE), (prior.STAGE/"bg-tavern-agent", prior.TRAINER)):
        if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip() != commit:
            raise ValueError("Upstream revision mismatch")
    if not taverngym.build_is_current(str(bench.parent)):
        raise ValueError("Native build mismatch")
    protocol = json.loads((base/"tavernbench/protocol.json").read_bytes())
    frozen = json.loads((base/"stage-c/training.json").read_bytes())
    src = bench / "data/eval"
    paper = bench / "results/eval/tavernagent/answers.jsonl"
    if ({k:prior.digest(src/k) for k in protocol["data_sha256"]} != protocol["data_sha256"]
            or prior.digest(paper) != protocol["paper_answers_sha256"]):
        raise ValueError("Official dataset or released paper answers changed")
    engine, report = tb.import_bench(bench)
    prompts = {r["id"]:r for r in prior.rows(src/"prompts.jsonl")}
    with gzip.open(src/"states.jsonl.gz","rb") as stream:
        states = {r["id"]:r for r in map(json.loads,stream)}
    if len(prompts) != 368 or len(states) != 288:
        raise ValueError("Paper split mismatch")
    models = [("C1",base/"stage-c/policy.pt",frozen["frozen_sha256"]),
              ("A1",base/"stage-a/policy.pt",frozen["parent_sha256"])]
    if args.library_ppo:
        for name, folder in (("D1", "stage-d"), ("E1", "stage-e"), ("F1","stage-f")):
            checksum = json.loads((base/folder/"selection.json").read_bytes())["sha256"]
            models.append((name, base/folder/"policy.pt", checksum))
    previous = base / "stage-e/tavernbench"
    previous_hashes = json.loads((previous/"protocol.json").read_bytes())["policy_sha256"] if args.specialist else {}
    if args.specialist:
        specialist = base / "stage-g"
        models.append(("G1", specialist/"policy.pt", json.loads((specialist/"selection.json").read_bytes())["sha256"]))
    paths = {}
    for name, path, checksum in models:
        if prior.digest(path) != checksum:
            raise ValueError(name + " checksum mismatch")
        if args.specialist and name != "G1":
            if previous_hashes[name] != checksum:
                raise ValueError("Baseline weights differ from the completed evaluation")
            paths[name] = previous/f"answers-{name}.jsonl"
            continue
        prior.run_policy(engine, name, path, prompts, states, out, network_ablation=False)
        paths[name] = out/f"answers-{name}.jsonl"

    from tavernbench.score import load_answers, parse, score_answer
    labels, _ = report.load(src)
    paths["paper"] = paper
    answers = {k:load_answers(p) for k,p in paths.items()}
    old = load_answers(base/"tavernbench/answers-A1.jsonl")
    if any(parse(old[i]["response"]) != parse(answers["A1"][i]["response"]) for i in states):
        raise ValueError("Frozen A1 no longer reproduces the preceding run")
    summary = {}
    for name,path in paths.items():
        if not states.keys() <= answers[name].keys():
            raise ValueError("Missing play answers")
        acc,cost = report.evaluate(labels,prompts,path)
        agg = report.summarize(acc)
        del agg["rule_score"]
        agg["one_on_one_R2"] = agg.pop("rules")
        summary[name] = {**agg, "real_time_play":cost["real_time_play"],
                         "long_term_5":sum(acc[s] for s in tb.LONG_TERM)/5,
                         "targeted_3":sum(acc[s] for s in ("D4","N1","N2"))/3,
                         "by_scenario":{s:v for s,v in acc.items() if s not in report.RULE}}
    details, strategies = [], []
    cards = {c["cid"]:c for c in json.loads(taverngym.catalog_json())}
    for tid,prompt in prompts.items():
        sc = prompt["scenario"]
        row = {"id":tid,"scenario":sc,"included":sc not in report.RULE}
        details.append(row)
        if not row["included"]:
            continue
        row["label"] = labels[tid]["answer"]
        for n,aa in answers.items():
            row[n] = {"answer":parse(aa[tid]["response"]), "correct":int(score_answer(labels[tid],aa[tid])[0])}
        if sc not in tb.LONG_TERM and any(row[name]["answer"] != row["A1"]["answer"] for name,_,_ in models):
            raise ValueError("Identical combat adapter gave different answers")
        if sc in ("N1","N2"):
            mapping = states[tid]["map"]
            meta = labels[tid]["meta"]
            kinds = {v:("buy" if 8<=int(a)<16 else {0:"end",1:"refresh",3:"upgrade"}[int(a)])
                     for a,v in mapping.items()}
            means = {mapping[str(a)]:val for a,val in zip(meta["actions"],meta["mean_place"],strict=True)}
            best = row["label"]
            strategy = {"id":tid,"turn":meta["turn"],"best":kinds[best],"best_mean_place":means[best]}
            buy_action, = [int(a) for a in mapping if 8 <= int(a) < 16]
            state = json.loads(states[tid]["state"])
            offer = state["players"][states[tid]["seat"]]["shop"][buy_action - 8]["item"]
            card_kind, instance = next(iter(offer.items()))
            card = cards[instance["card"]]
            strategy.update(offered_card_id=card["id"], offered_card=card["name"], offered_kind=card_kind)
            for n in paths:
                picked = row[n]["answer"]["answer"]
                strategy[n] = kinds[picked]
                strategy[n+"_mean_place"] = means[picked]
            strategies.append(strategy)
    scenario_counts = []
    for sc in sorted({p["scenario"] for p in prompts.values()}):
        group = [r for r in details if r["scenario"] == sc]
        scores = {n:sum(r[n]["correct"] for r in group) if sc not in report.RULE else "" for n in paths}
        row = {"scenario":sc,"questions":len(group),"included":sc not in report.RULE, **scores}
        candidate = "G1" if args.specialist else "F1" if args.library_ppo else "C1"
        for n in ("A1","paper"):
            row[f"{candidate}_gained_over_{n}"] = sum(r[candidate]["correct"] > r[n]["correct"] for r in group) if row["included"] else ""
            row[f"{candidate}_lost_to_{n}"] = sum(r[candidate]["correct"] < r[n]["correct"] for r in group) if row["included"] else ""
        scenario_counts.append(row)
    for n in paths:
        summary[n]["correct_play"] = sum(r[n]["correct"] for r in details if r["included"])
        summary[n]["strategy_choices"] = dict(Counter(r[n] for r in strategies))
        summary[n]["strategy_correct_by_best"] = dict(Counter(r["best"] for r in strategies if r[n]==r["best"]))
        summary[n]["correct_best_buys_by_card_type"] = dict(Counter(r["offered_kind"] for r in strategies if r["best"] == r[n] == "buy"))
        summary[n]["strategy_mean_regret"] = sum(r[n+"_mean_place"]-r["best_mean_place"] for r in strategies)/len(strategies)
    prior.dump(out/"summary.json", summary)
    prior.dump_rows(out/"items.jsonl",details)
    csv_rows(out/"scenarios.csv",scenario_counts)
    csv_rows(out/"strategy.csv",strategies)
    write_choice_details(out, labels, details, paths)
    prior.dump(out/"protocol.json",{"engine":prior.ENGINE,"trainer":prior.TRAINER,"patch":taverngym.game_version(),
               "data_sha256":protocol["data_sha256"],"paper_answers_sha256":prior.digest(paper),
               "policy_sha256":{name:checksum for name,_,checksum in models},
               "combats":prior.TRIALS,"salt":prior.SALT,"device":"cpu","torch_threads":1})
    print({n:(v["correct_play"],v["play"]) for n,v in summary.items()},flush=True)


if __name__ == "__main__":
    main()
