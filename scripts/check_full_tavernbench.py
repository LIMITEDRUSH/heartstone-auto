"""Extend the pinned paper split to all 960 official items; share only identical simulator answers."""
import argparse
import gzip
import json
import subprocess

import torch
import taverngym
from bgagent import tavernbench as tb
import evaluate_tavernbench as ev


def load(data):
    prompts = {r["id"]:r for r in ev.rows(data/"prompts.jsonl")}
    with gzip.open(data/"states.jsonl.gz","rb") as stream:
        states = {r["id"]:r for r in map(json.loads, stream)}
    return prompts, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="simulate the additional model-independent questions")
    parser.add_argument("--specialist", action="store_true", help="grade the separate frozen G1 specialist")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bench = ev.STAGE/"AutoTavern/tavernbench"
    for repo, expected in ((bench.parent,ev.ENGINE),(ev.STAGE/"bg-tavern-agent",ev.TRAINER)):
        if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()!=expected:
            raise ValueError("Benchmark or trainer revision changed")
    if not taverngym.build_is_current(bench.parent):
        raise ValueError("The full-set grader requires the paper-version native engine")
    cache = ev.STAGE/"runs/tavernbench-full-ppo"
    cache.mkdir(exist_ok=True)
    stage = ev.ROOT / "results" / ("stage-g" if args.specialist else "stage-e")
    parts = stage/"tavernbench"
    out = stage/"full-tavernbench"
    ref, ref_states = load(bench/"data/eval")
    prompts, states = load(bench/"data/full")
    assert len(prompts)==960 and len(states)==720
    assert all(prompts[i]==row for i,row in ref.items()) and all(states[i]==row for i,row in ref_states.items())
    new = {i:prompts[i] for i in states if i not in ref_states}
    extra_policy = {i:p for i,p in new.items() if p["scenario"] in tb.LONG_TERM}
    shared = {i:p for i,p in new.items() if i not in extra_policy}
    assert len(shared)==400 and len(extra_policy)==32
    engine, report = tb.import_bench(bench)
    a1 = ev.ROOT/"results/stage-a/policy.pt"
    if args.prepare or not (cache/"answers-shared.jsonl").is_file():
        ev.run_policy(engine,"shared",a1,shared,{i:states[i] for i in shared},cache,network_ablation=False)
    if args.prepare:
        return
    out.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((parts/"protocol.json").read_bytes())["policy_sha256"]
    summary, all_preds = {}, {}
    policies = (("G1","stage-g"),) if args.specialist else (("A1","stage-a"),("C1","stage-c"),("D1","stage-d"),("E1","stage-e"),("F1","stage-f"))
    for name,folder in policies:
        path = ev.ROOT/"results"/folder/"policy.pt"
        if ev.digest(path)!=hashes[name]:
            raise ValueError("Policy changed since the main evaluation")
        ev.run_policy(engine,name,path,extra_policy,{i:states[i] for i in extra_policy},cache,network_ablation=False)
        merged = ev.rows(parts/f"answers-{name}.jsonl") + ev.rows(cache/"answers-shared.jsonl") + ev.rows(cache/f"answers-{name}.jsonl")
        assert len(merged)==len(states) and {r["id"] for r in merged}==states.keys()
        all_preds[name] = out/f"answers-{name}.jsonl"
        ev.dump_rows(all_preds[name], [dict(r,model=name) for r in merged])
    labels,_ = report.load(bench/"data/full")
    for name,path in all_preds.items():
        acc,_ = report.evaluate(labels,prompts,path)
        summary[name] = {"play":report.summarize(acc)["play"],
                         "by_scenario":{k:v for k,v in acc.items() if k not in report.RULE}}
    ev.dump(out/"summary.json",dict(full_prompts=960,graded_play=720,full_set_paper_play_rounded_percent=92,
            identical_primary_states=288,new_policy_items=32,shared_extra_simulator_items=400,
            data_sha256={p.name:ev.digest(p) for p in (bench/"data/full").iterdir() if p.is_file()},
            models=summary))


if __name__=="__main__":
    main()
