"""Audit common source draws and actual operating changes in the fixed fresh-start evaluation."""
import gzip
import json
from collections import Counter
from pathlib import Path

import learn_sequential_recruit37 as study


def main():
    folder=study.OUT/"normal";result=study.read(folder/"results.json")
    roles=("parent","economic","stochastic","terminal","sequential")
    seen=set();source_count=0;manifest={};stats={};paired={}
    for key in study.FRESH:
        hashes={};arms={};sources={};expected=None
        for s in study.SEEDS:
            for role in roles:
                label=f"{s}-{role}";path=folder/label/f"{key}.json.gz"
                games=json.loads(gzip.decompress(path.read_bytes()))
                roots=[g["native_seed"] for g in games]
                if len(set(roots))!=32 or (expected is not None and expected!=roots):
                    raise ValueError("Missing or repeated common opening")
                expected=roots;hashes[label]=study.digest(path);arms[label]=games
                counters=stats.setdefault(label,Counter())
                for g in games:
                    if not g["sources"] or g["placement"] not in range(1,9):raise ValueError("Missing sourced terminal")
                    for turn,seat,src in g["sources"]:
                        marker=(g["native_seed"],turn,seat)
                        if sources.setdefault(marker,src)!=src:raise ValueError("Compared different roster streams")
                        source_count+=1
                    turns=[u["turn"] for u in g["upgrades"] if u["price"]>0]
                    if turns:counters["two_rounds_after_payment"]+=any(e["turn"]>=turns[0]+2 for e in g["end_turn"])
                    logs=g.get("recruit_choices",[])
                    counters["opportunities"]+=len(logs);counters["exposed_games"]+=bool(logs)
                    counters["paid_at_opportunity"]+=sum(z["paid"] for z in logs)
                    counters["abs_probability_shift"]+=sum(abs(z["shift"]) for z in logs)
                    counters["changed_here"]+=sum(z["actual"]!=z["original"] for z in logs)
                    counters["actually_changed_games"]+=any(z["actual"]!=z["original"] for z in logs)
                    counters["changed_after_payment"]+=sum(z["actual"]!=z["original"] and z["paid"] for z in logs)
                    if any(g["actions"][z["step"]]!=z["actual"] for z in logs):
                        raise ValueError("Intervention not present in accepted actions")
                if result["absolute"][label]["games"]!=256:raise ValueError("Incomplete role")
        if seen.intersection(expected):raise ValueError("Repeated evaluation opening")
        seen.update(expected);manifest[key]=hashes
        for s in study.SEEDS:
            for ref in ("stochastic","terminal"):
                label=f"{s}-sequential_vs_{ref}";x=paired.setdefault(label,Counter())
                for g,h in zip(arms[f"{s}-sequential"],arms[f"{s}-{ref}"],strict=True):
                    if g["actions"]==h["actions"]:
                        if g["placement"]!=h["placement"] or g["sources"]!=h["sources"]:
                            raise ValueError("Identical actions and future produced inconsistent outcome")
                        x["identical_games"]+=1
                    else:x["different_games"]+=1
                    x["different_placement"]+=g["placement"]!=h["placement"]
    study.record(folder/"execution.json",dict(driver=study.digest(Path(__file__)),result=study.digest(folder/"results.json"),
        tapes=manifest,unique_origins=len(seen),verified_source_rows=source_count,
        total_full_games=len(seen)*len(roles)*len(study.SEEDS),by_role=stats,comparisons=paired))


if __name__=="__main__":main()
