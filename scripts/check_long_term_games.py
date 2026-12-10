"""Run the two frozen policies from game start on paired, unseen seeds."""

from collections import defaultdict
import json
import numpy as np
import torch

from optimize_recorded_boards import (PARENT, ROOT, INDEX, evaluate_games, load_model, load_recordings,
                                     sha, write_json)


def main():
    torch.set_num_threads(1)
    out = ROOT/"results/stage-c"
    frozen = json.loads((out/"training.json").read_bytes())
    if sha(PARENT) != frozen["parent_sha256"] or sha(out/"policy.pt") != frozen["frozen_sha256"]:
        raise ValueError("Policy digest mismatch")
    protocol = json.loads((ROOT/"results/stage-b/protocol.json").read_bytes())
    if sha(INDEX) != protocol["index_sha256"]:
        raise ValueError("Opponent index changed")
    groups, _ = load_recordings("netease-hsar")
    heldout = protocol["splits"]["test"]
    bank = defaultdict(list)
    for game in heldout["game_ids"]:
        for entry in groups[game]:
            bank[entry["turn"]].append(entry)
    if sum(map(len,bank.values())) != heldout["rows"]:
        raise ValueError("Held-out board count mismatch")
    stats = {"seed":84_000_000,"games_per_condition_per_policy":256, "recordings":heldout["games"],
             "recorded_boards":heldout["rows"], "index_sha256":sha(INDEX), "conditions":{}}
    records = []
    for name,opponents in (("script",None),("recorded",bank)):
        placements = {}
        for label,path in (("A1",PARENT),("C1",out/"policy.pt")):
            result = evaluate_games(load_model(path), opponents, stats["seed"], 256)
            placements[label] = np.array(result)
            print(f"{name} {label} {np.mean(result):.3f}", flush=True)
        delta = placements["C1"] - placements["A1"]
        rng = np.random.default_rng(20261201)
        ix = rng.integers(len(delta), size=(10000,len(delta)))
        stats["conditions"][name] = {
            **{k:{"mean":float(v.mean()), "top4":float((v<=4).mean()), "first":float((v==1).mean())}
               for k,v in placements.items()},
            "C1_minus_A1":float(delta.mean()),
            "paired_ci95":np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
        for i,(a,c) in enumerate(zip(placements["A1"],placements["C1"],strict=True)):
            records.append({"condition":name,"batch_seed":stats["seed"]+(i//32)*32,
                            "index_in_batch":i%32,"A1":int(a),"C1":int(c)})
    write_json(out/"full-games.json", stats)
    (out/"full-game-pairs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf-8")


if __name__ == "__main__":
    main()
