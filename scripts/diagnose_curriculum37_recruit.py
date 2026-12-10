"""Paired CPU observations of recruitment turns 1-8 on separate stage-1 diagnostic lobbies."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import orjson
import torch

from curriculum37_rules import simple_rules


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / ".local/share/heartstone-37.2"
RUN = RUNTIME / "runs/curriculum-stage1-2seed-v1"
OUT = ROOT / "results/curriculum-37.2/stage1/recruit-diagnostic"
SEED, N, HORIZON = 944_371_000, 16, 8
BUDGETS = (0, 300_000, 1_000_000)
SEEDS = (19001, 29003)
ACTIONS = ("buy_minion", "buy_spell", "play_minion", "play_spell", "magnetize", "refresh", "upgrade", "sell")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def item_kind(item):
    if "Minion" in item:
        return "minion"
    if "Spell" in item:
        return "spell"
    raise ValueError("Unknown hand/shop item variant")


def observe(record, g, mask, a):
    t, p = g["turn"], g["players"][0]
    q = record["turns"].setdefault(t, {"actions":Counter(), "end":None})
    if q["end"] is not None or not p["alive"]:
        raise ValueError("Unexpected choice after End Turn or death")
    counts = q["actions"]
    if a == 0:
        cap = g["cfg"]["turn_action_caps"][0]
        forced = not p["uncapped"] and p["actions_this_turn"] >= cap
        if p["pending"] or (forced and mask.sum() != 1):
            raise ValueError("Invalid end/cap attribution")
        q["end"] = dict(board_size=len(p["board"]), attack_health=sum(m["atk"]+m["hp"] for m in p["board"]),
                        tier=p["tier"], gold=p["gold"], hand_size=len(p["hand"]), cap_forced=forced,
                        first_action_end=sum(counts.values()) == 0, only_end_native=int(mask.sum()) == 1)
        name = "end"
    elif 8 <= a < 16:
        name = "buy_"+item_kind(p["shop"][a-8]["item"])
    elif 46 <= a < 126:
        name = "play_"+item_kind(p["hand"][p["hand_page"]*10+(a-46)//8]["item"])
    elif 126 <= a < 196:
        name = "magnetize"
    elif 16 <= a < 23:
        name = "sell"
    else:
        name = {1:"refresh",3:"upgrade",196:"page"}.get(a,"other")
    counts[name] += 1


@torch.inference_mode()
def simulate(t, label, model):
    from bgagent.evaluation import _choose
    from curriculum37_model import action_filter
    env = t.BatchEnv(N,seed=SEED,controlled=(0,),config=simple_rules(),threads=1)
    filters = action_filter(model,N) if model is not None else None
    rng = [np.random.default_rng(SEED+i) for i in range(N)]
    rows = []
    for i in range(N):
        st = orjson.loads(env.save(i))
        assert st["index"] == 0 and all(not p["previous_warband"] for p in st["game"]["players"])
        rows.append(dict(game=i, turns={}, initial_state_sha256=hashlib.sha256(orjson.dumps(st)).hexdigest(),
                         terminal_after_recruit_turn=None, terminal_place=None, survived_to_recruit_9=False))
    finished = np.zeros(N,dtype=bool)
    for _ in range(4000):
        ob = env.observe()
        idx = np.flatnonzero(ob["ready"] & ~finished)
        capture = {}
        for slot in idx:
            i = int(slot)
            snap = orjson.loads(env.save(i))
            assert snap["index"] == 0
            g = snap["game"]
            if g["phase"] == "Recruit" and g["turn"] > HORIZON:
                rows[i]["survived_to_recruit_9"] = True
                finished[i] = True
            else:
                capture[i] = g
        if finished.all():
            break
        idx = np.asarray(list(capture),dtype=np.int64)
        acts = np.zeros(N,dtype=np.int64)
        if len(idx):
            legal = ob["action_mask"][idx]
            if label == "script":
                choice = [env.game(int(i)).bot_action(0) for i in idx]
            elif label == "uniform":
                choice = [rng[i].choice(np.flatnonzero(m)) for i,m in zip(idx,legal,strict=True)]
            else:
                f = ob["features"][idx]
                mask = filters.apply(f,legal,idx)
                choice = _choose(model,f,ob["cards"][idx],mask,False,torch.device("cpu"),False,None)
                filters.record(idx,choice)
            assert legal[np.arange(len(idx)),choice].all()
            acts[idx] = choice
            for i,a in zip(idx,choice,strict=True):
                g = capture[int(i)]
                if g["phase"] == "Recruit":
                    observe(rows[i],g,ob["action_mask"][i],int(a))
        _,done,info = env.step(acts)
        if info["rejected"][~finished].any():
            raise ValueError("Diagnostic action was rejected")
        for slot in np.flatnonzero(done & ~finished):
            r = rows[slot]
            r["terminal_after_recruit_turn"] = max(r["turns"],default=0)
            r["terminal_place"] = int(info["placement"][slot])
            assert 1 <= r["terminal_place"] <= 8
            finished[slot] = True
    assert finished.all()
    return rows


def summarize(rows):
    turns = {}
    for t in range(1,HORIZON+1):
        reached = [r["turns"][t] for r in rows if t in r["turns"]]
        ends = [v["end"] for v in reached if v["end"] is not None]
        count = Counter()
        for obs in reached:
            count.update(obs["actions"])
        turns[t] = dict(initial_games=N, reached_recruit=len(reached), recorded_end_recruit=len(ends),
                        reached_without_end=len(reached)-len(ends), not_reached=N-len(reached),
                        terminal_after_this_recruit=sum(r["terminal_after_recruit_turn"]==t for r in rows),
                        first_action_end=sum(e["first_action_end"] for e in ends),
                        forced_end_by_native_action_cap=sum(e["cap_forced"] for e in ends),
                        empty_end_boards=sum(e["board_size"]==0 for e in ends),
                        action_counts={k:count[k] for k in ACTIONS},
                        seats_that_acted={k:sum(v["actions"].get(k,0)>0 for v in reached) for k in ACTIONS},
                        per_end={k:dict(median=statistics.median(e[k] for e in ends),
                                        mean=statistics.mean(e[k] for e in ends)) if ends else None
                                 for k in ("board_size","attack_health","tier","gold","hand_size")})
    all_events = [sum((Counter(v["actions"]) for v in r["turns"].values()),Counter()) for r in rows]
    return dict(initial_games=N, ended_before_turn9=sum(r["terminal_place"] is not None for r in rows),
                survived_to_recruit9=sum(r["survived_to_recruit_9"] for r in rows),
                games_never_bought_minion=sum(e["buy_minion"]==0 for e in all_events),
                games_never_used_play_or_magnetize_on_minion=sum(e["play_minion"]+e["magnetize"]==0 for e in all_events),
                by_turn=turns)


def main():
    sys.path.insert(0,str(RUNTIME / ".venv/Lib/site-packages"))
    import taverngym as t
    from curriculum37_model import load_policy, require_engine
    require_engine()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    roles = {"script":None,"uniform":None}
    awaiting = []
    for budget in BUDGETS:
        for seed in SEEDS:
            label = f"seed-{seed}-{budget}"
            policy = RUN/f"seed-{seed}"/f"policy-{budget}.pt"
            if policy.is_file():
                roles[label]=policy
            else:
                awaiting.append(label)
    totals = {}
    paired = None
    for label, path in roles.items():
        identity = dict(diagnostic_seed=SEED, n_games=N, horizon=HORIZON,
                        weights_sha256=digest(path) if path else None,
                        driver_sha256=digest(Path(__file__)),
                        rules_sha256=digest(Path(__file__).parent/"curriculum37_rules.py"),
                        model_source_sha256=digest(Path(__file__).parent/"curriculum37_model.py"),
                        build=t.build_info()["source_hash"], inference="greedy_cpu_float32" if path else label)
        summary_path = OUT/(label+".json")
        raw_path = OUT/(label+".games.jsonl.gz")
        if summary_path.exists():
            report = json.loads(summary_path.read_bytes())
            if report["identity"] != identity or report["raw_sha256"] != digest(raw_path):
                raise ValueError("Frozen diagnostic inputs have changed")
            rows = [json.loads(l) for l in gzip.decompress(raw_path.read_bytes()).splitlines()]
        else:
            model = load_policy(path,"cpu") if path else None
            rows = simulate(t,label,model)
            raw = gzip.compress(b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in rows),mtime=0)
            raw_path.write_bytes(raw)
            report = dict(identity=identity,raw_sha256=digest(raw_path),summary=summarize(rows))
            summary_path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
        starts = [r["initial_state_sha256"] for r in rows]
        if paired is not None and paired != starts:
            raise ValueError("Initial states differ between paired arms")
        paired=starts
        totals[label]=report["summary"]
        print(label, "survived_to_9", totals[label]["survived_to_recruit9"],flush=True)
    report = dict(purpose="diagnostic only; no tuning, selection, promotion or sealed evaluation",
                  initial_state_hashes_match=True, seed=SEED, games=N, horizon=HORIZON, waiting_for_checkpoints=awaiting,
                  method="Seat 0 vs seven native scripted seats on the simplified cold rules. Stop at death or first observed recruitment on turn 9.",
                  denominator="Reached is a live recruit decision; per_end summaries use observed end snapshots only. Dead/uncaptured boards are missing, not zero.",
                  actions="Buy and Play count accepted button actions separated by item type. A targeted play can subsequently be canceled. Board size is the observed end state.",
                  precision="Greedy models use CPU float32. Published validation uses its declared device and precision; these separate seeds and outcomes are descriptive.",
                  arms=totals)
    tmp=OUT/"summary.json.tmp"
    tmp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    tmp.replace(OUT/"summary.json")


if __name__ == "__main__":
    main()
