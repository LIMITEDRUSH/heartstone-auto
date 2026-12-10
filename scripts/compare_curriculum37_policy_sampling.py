"""Compare greedy and categorical play of the same locked stage-1 weights on diagnostic seeds."""
import argparse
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
from diagnose_curriculum37_recruit import N, OUT, RUN, RUNTIME, SEED, SEEDS, digest, item_kind


SAMPLE_BASE = 945_371_000


def pick(logits, mask, rng, sample):
    legal = np.flatnonzero(mask)
    scores = logits[legal].astype(np.float64)
    if not np.isfinite(scores).all() or np.isfinite(logits[~mask]).any():
        raise ValueError("Policy logits do not match its legal filtered mask")
    scores -= scores.max()
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum()
    greedy = int(legal[scores.argmax()])
    action = rng.choice(legal,p=probabilities) if sample else greedy
    result = np.zeros(len(mask),dtype=np.float64)
    result[legal] = probabilities
    return int(action), greedy, result


def update_early(row, state, act, best, probabilities, mask):
    turn, p = state["turn"], state["players"][0]
    row["reached_early_turns"].add(turn)
    buy = [8+j for j,x in enumerate(p["shop"]) if item_kind(x["item"]) == "minion" and mask[8+j]]
    play = []
    for a in np.flatnonzero(mask[46:196]) + 46:
        h = (a-46)//8 if a < 126 else (a-126)//7
        if item_kind(p["hand"][10*p["hand_page"]+h]["item"]) == "minion":
            play.append(int(a))
    for k, indices in (("buy_minion",buy), ("play_or_magnetize_minion",play)):
        rec = row[k]
        if indices:
            rec["legal_opportunities"] += 1
            rec["probability_mass_sum"] += float(probabilities[indices].sum())
            rec["argmax_in_class"] += int(best in indices)
            rec["actions_taken"] += int(act in indices)
            if act in indices and rec["first_turn"] is None:
                rec["first_turn"] = turn
    if act == 0:
        row["end_board_by_early_turn"][turn] = len(p["board"])


@torch.inference_mode()
def games(t, model, sample):
    from curriculum37_model import action_filter
    env = t.BatchEnv(N, seed=SEED, controlled=(0,), config=simple_rules(), threads=1)
    filt = action_filter(model,N)
    rng = [np.random.default_rng(SAMPLE_BASE + i) for i in range(N)]
    completed = np.zeros(N,dtype=bool)
    rows = []
    for lane in range(N):
        raw = orjson.loads(env.save(lane))
        assert raw["index"]==0 and all(not p["previous_warband"] for p in raw["game"]["players"])
        new = dict(game=lane, initial_state_sha256=hashlib.sha256(orjson.dumps(raw)).hexdigest(),
                   categorical_rng_seed=SAMPLE_BASE+lane if sample else None, reached_early_turns=set(),
                   end_board_by_early_turn={}, placement=None, legal_actions=0)
        for k in ("buy_minion","play_or_magnetize_minion"):
            new[k] = dict(actions_taken=0, legal_opportunities=0, probability_mass_sum=0.,
                          argmax_in_class=0, first_turn=None)
        rows.append(new)
    for _ in range(4000):
        obs = env.observe()
        idx = np.flatnonzero(obs["ready"] & ~completed)
        acts = np.zeros(N,dtype=np.int64)
        if len(idx):
            feat = obs["features"][idx]
            mask = filt.apply(feat,obs["action_mask"][idx],idx)
            logits = model(torch.from_numpy(feat),torch.from_numpy(obs["cards"][idx]),torch.from_numpy(mask))[0].numpy()
            for j,i in enumerate(idx):
                act,best,probs = pick(logits[j],mask[j],rng[i],sample)
                if not obs["action_mask"][i,act]:
                    raise ValueError("Diagnostic chose a natively illegal action")
                acts[i]=act
                rows[i]["legal_actions"]+=1
                if feat[j,1] == 0 and int(round(20 * float(feat[j,0]))) <= 4:
                    g = orjson.loads(env.save(int(i)))["game"]
                    if g["phase"]=="Recruit" and 1<=g["turn"]<=4:
                        update_early(rows[i],g,act,best,probs,mask[j])
            filt.record(idx,acts[idx])
        _,done,info = env.step(acts)
        if info["rejected"][~completed].any():
            raise ValueError("Native rejection in policy sampling diagnostic")
        for i in np.flatnonzero(done & ~completed):
            place = int(info["placement"][i])
            assert 1 <= place <= 8
            rows[i]["placement"] = place
        completed |= done
        if completed.all():
            break
    assert completed.all()
    for row in rows:
        row["reached_early_turns"] = sorted(row["reached_early_turns"])
    return rows


def metrics(rows):
    rank = Counter(r["placement"] for r in rows)
    result = dict(games=len(rows),mean_placement=statistics.mean(r["placement"] for r in rows),
                  rank_counts_1_to_8=[rank[p] for p in range(1,9)],
                  reached_recruit_4=sum(4 in r["reached_early_turns"] for r in rows),rejected=0)
    for k in ("buy_minion","play_or_magnetize_minion"):
        sub=[r[k] for r in rows]
        opportunities=sum(s["legal_opportunities"] for s in sub)
        result[k] = dict(games_acting_at_least_once_by_turn4=sum(s["actions_taken"]>0 for s in sub),
                         actions_taken=sum(s["actions_taken"] for s in sub),
                         state_decisions_with_legal_action_in_class=opportunities,
                         mean_probability_mass_when_legal=sum(s["probability_mass_sum"] for s in sub)/opportunities if opportunities else None,
                         greedy_argmax_in_class_when_legal=sum(s["argmax_in_class"] for s in sub))
    return result


def main(budget):
    sys.path.insert(0,str(RUNTIME/".venv/Lib/site-packages"))
    import taverngym as t
    from curriculum37_model import load_policy,require_engine
    require_engine()
    torch.set_num_threads(2)
    paths={s:RUN/f"seed-{s}"/f"policy-{budget}.pt" for s in SEEDS}
    missing=[s for s,p in paths.items() if not p.exists()]
    if missing:
        raise SystemExit(f"Waiting for both {budget}-decision checkpoints; missing {missing}")
    directory=OUT/"policy-sampling"/str(budget)
    directory.mkdir(parents=True,exist_ok=True)
    policy_source=digest(Path(__file__).parent/"curriculum37_model.py")
    results,paired={},None
    for seed,path in paths.items():
        model=load_policy(path,"cpu")
        for name in ("greedy","categorical"):
            identity=dict(weight_sha256=digest(path),budget=budget,training_seed=seed,mode=name,
                          base_lobby_seed=SEED,paired_games=N,action_seed_base=SAMPLE_BASE,
                          build=t.build_info()["source_hash"],rules=simple_rules(),model_source_sha256=policy_source,
                          diagnostic_driver_sha256=digest(Path(__file__)),device="cpu",precision="float32_logits")
            role=f"seed-{seed}-{name}"
            meta=directory/(role+".json")
            raw=directory/(role+".games.jsonl.gz")
            if meta.exists():
                rec=json.loads(meta.read_bytes())
                if rec["identity"]!=identity or rec["raw_sha256"]!=digest(raw):
                    raise ValueError("Frozen diagnostic input changed")
                rows=[json.loads(x) for x in gzip.decompress(raw.read_bytes()).splitlines()]
            else:
                rows=games(t,model,name=="categorical")
                data=gzip.compress(b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in rows),mtime=0)
                raw.write_bytes(data)
                rec=dict(identity=identity,raw_sha256=digest(raw),summary=metrics(rows))
                meta.write_text(json.dumps(rec,indent=2)+"\n",encoding="utf8")
            starts=[r["initial_state_sha256"] for r in rows]
            assert paired is None or paired==starts
            paired=starts
            results[role]=rec["summary"]
            print(role,rec["summary"]["mean_placement"],flush=True)
    report=dict(budget=budget,purpose="descriptive only; independent lobbies; checkpoint selection and promotion unchanged",
                paired_initial_states_identical=True,arms=results,
                definitions=["Categorical sampling renormalizes exp(logit) over the same filtered native-legal actions as greedy.",
                             "A probability opportunity is a live seat-0 decision during recruitment in turns 1-4 with a legal action of the stated class.",
                             "A Play is a legal button press; a targeted Play may later be canceled. End-recruit board counts also appear in the game records.",
                             "Per-state probability means are conditional on states visited by each mode. Probabilities and placements are kept separate across modes.",
                             "Game placement uses the complete episode; it is not inferred from survival through turn 8."])
    target=directory/"summary.json"
    payload=(json.dumps(report,indent=2)+"\n").encode()
    if target.exists() and target.read_bytes()!=payload:
        raise ValueError("Frozen diagnostic result changed")
    if not target.exists():
        target.write_bytes(payload)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget",type=int,choices=(300_000,1_000_000),required=True)
    main(ap.parse_args().budget)
