"""Evaluate full-rule, all-cold Stage 2 policies against their own Stage 1 parents."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

import evaluate_curriculum37_stage1 as prior
from curriculum37_rules import full_rules
from train_stage_a import run_lock, write_json


ROOT = prior.ROOT
RUN = prior.S15 / "runs/curriculum-stage2-cold-v1"
OUTPUT = ROOT / "results/curriculum-37.2/stage2"
SEEDS = prior.TRAIN_SEEDS
BUDGETS = (300_000, 1_000_000, 3_000_000)
DISCOVERY = {"initial": {19001: 910_000_000, 29003: 910_100_000},
             "extension": {19001: 910_200_000, 29003: 910_300_000}}
CONFIRMATION = {1_000_000: {19001: 910_600_000, 29003: 910_700_000},
                3_000_000: {19001: 910_800_000, 29003: 910_900_000}}
GAMES = {"validation": 128, "confirmation": 256}
BATCH = 32


def freeze():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    prior.locked(OUTPUT / "evaluation-protocol.json", dict(
        stage=2, build="37.2.0.258741", native_hash="6c2afe6701810e7c", rules=full_rules(),
        rules_scope="full current 37.2 rules; explicit Timewarp, all eight seats start with empty previous warbands",
        training_seeds=SEEDS, budgets=BUDGETS, discovery_seeds=DISCOVERY, confirmation_seeds=CONFIRMATION,
        games=GAMES, seats="seat 0 evaluated, native scripts on seats 1–7",
        primary="candidate minus own direct-transfer parent mean rank; lower is better",
        secondary=["candidate versus native script", "top four and eighth", "T7–9 recruit survival and board development",
                   "learner rejected and outside-mask actions"],
        qualification="Each training seed's paired percentile 95% upper bound versus its own parent is below zero. "
                      "All evaluated policies have zero rejected and outside-mask actions.",
        selection="Observe 300k and evaluate the 1M gate. Nominate 1M only if both seeds pass. Extend to 3M "
                  "only if 1M does not qualify and both 1M point estimates improve from 300k on the same discovery seeds with zero "
                  "rejected and outside-mask actions. 3M uses a reserved discovery set. One nominated budget receives "
                  "its independent 256-game-per-training-seed confirmation. Do not reselect after confirmation.",
        parent="Only a Stage 1 budget with a nominated selection and both independent confirmations accepted. "
               "Each Stage 2 seed must carry the hash of its own Stage 1 policy.",
    ))


def validated_parents():
    accepted = [budget for budget in prior.CONFIRMATION_SEEDS
                if (prior.OUTPUT / f"acceptance-{budget}.json").is_file()
                and prior.read(prior.OUTPUT / f"acceptance-{budget}.json")["passed"] is True]
    if len(accepted) != 1:
        raise ValueError("Expected exactly one Stage 1 budget with independent acceptance of both seeds")
    budget, = accepted
    approval = prior.OUTPUT / f"acceptance-{budget}.json"
    verdict = prior.read(approval)
    selection = prior.selection(budget)
    choice = prior.read(selection)
    if (verdict["budget"], verdict["selection_sha256"], choice["outcome"]) != (
            budget, prior.digest(selection), "nominate"):
        raise ValueError("Stage 1 acceptance is inconsistent with the locked selection")
    parents = {}
    for seed in SEEDS:
        validation = prior.validation_report(seed, budget)
        confirmation = prior.confirmation_report(seed, budget)
        confirm = prior.read(confirmation)
        path = prior.RUN / f"seed-{seed}" / f"policy-{budget}.pt"
        filed = verdict["per_seed"][str(seed)]
        sha = prior.digest(path)
        if (not filed["passed"] or not confirm["qualifies"] or filed["report_sha256"] != prior.digest(confirmation)
                or confirm["policy_sha256"] != sha or choice["policy_sha256"][str(seed)] != sha
                or choice["validation_sha256"][str(seed)] != prior.digest(validation)
                or (confirm["phase"], confirm["train_seed"], confirm["budget"]) != ("confirmation", seed, budget)):
            raise ValueError("Stage 1 parent disagrees with independent confirmation")
        parents[seed] = dict(path=path, sha256=sha)
    return budget, prior.digest(approval), parents


def full_environment():
    sys.path.insert(0, str(prior.S15 / ".venv/Lib/site-packages"))
    import taverngym

    if (taverngym.game_version() != "37.2.0.258741" or taverngym.build_info()["source_hash"] != "6c2afe6701810e7c"
            or not taverngym.build_is_current(prior.S15 / "alternative")):
        raise ValueError("Stage 2 requires the verified 37.2 build")
    return taverngym


def checkpoint(seed, budget, parent_hash):
    folder = RUN / f"seed-{seed}"
    path = folder / f"policy-{budget}.pt"
    full = folder / f"state-{budget}.pt"
    protocol = prior.read(folder / "protocol.json")
    state = torch.load(full, map_location="cpu", mmap=True, weights_only=True)
    compact = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (protocol["parent_policy_sha256"], state["parent_policy_sha256"]) != (parent_hash, parent_hash):
        raise ValueError("Stage 2 checkpoint does not inherit its independently accepted Stage 1 seed")
    if protocol["rules"] != full_rules():
        raise ValueError("Stage 2 training is not configured with the prescribed full rules")
    if state["ppo_decisions"] != budget or compact["ppo_decisions"] != budget:
        raise ValueError("Stage 2 checkpoint files declare another decision budget")
    if compact["model"].keys() != state["model"].keys() or not all(
            torch.equal(t, state["model"][k]) for k, t in compact["model"].items()):
        raise ValueError("Stage 2 compact policy differs from its archived training state")
    return path, prior.digest(path), prior.digest(full)


def verify_cold(env, count):
    for lane in range(count):
        state = json.loads(env.save(lane))
        players = state["game"]["players"]
        if state["index"] != 0 or len(players) != 8 or any(p["previous_warband"] for p in players):
            raise ValueError("Evaluation was not initialized with all eight warbands empty")


@torch.inference_mode()
def simulate(engine, rules, seed, games, model=None):
    from bgagent import layout
    from bgagent.evaluation import _choose
    from curriculum37_model import action_filter

    result = []
    for first in range(0, games, BATCH):
        count = min(BATCH, games - first)
        env, _ = prior.trial_environment(engine, count, seed + first, rules)
        verify_cold(env, count)
        filters = action_filter(model, count) if model is not None else None
        device = next(model.parameters()).device if model is not None else None
        rows = [dict(game=first+i, placement=0, actions=0, rejected=0, outside_mask=0,
                     recruits_reached=[], end_recruit={}, timewarp_turns=[]) for i in range(count)]
        for _ in range(4000):
            active = np.array([not row["placement"] for row in rows])
            if any(env.episode_index(int(i)) != 0 for i in np.flatnonzero(active)):
                raise ValueError("An autorestarted game reached the first-lobby evaluation")
            obs = env.observe()
            slots = np.flatnonzero(active & obs["ready"])
            actions = np.zeros(count,dtype=np.int64)
            if len(slots):
                features, legal = obs["features"][slots], obs["action_mask"][slots]
                if model is None:
                    actions[slots] = [env.game(int(i)).bot_action(0) for i in slots]
                else:
                    mask = filters.apply(features, legal, slots)
                    actions[slots] = _choose(model, features, obs["cards"][slots], mask, False, device, device.type=="cuda", None)
                    filters.record(slots, actions[slots])
                for j, slot in enumerate(slots):
                    row = rows[slot]
                    act = actions[slot]
                    row["actions"] += 1
                    row["outside_mask"] += int(not legal[j,act])
                    if features[j,1] != 0:
                        continue
                    turn = round(float(features[j,0])*20)
                    if not row["recruits_reached"] or turn != row["recruits_reached"][-1]:
                        row["recruits_reached"].append(turn)
                    if features[j,layout.F["pending"][0]+8] == 1 and turn not in row["timewarp_turns"]:
                        row["timewarp_turns"].append(turn)
                    if 7 <= turn <= 9 and act == layout.A_END:
                        state = json.loads(env.save(int(slot)))["game"]
                        p = state["players"][0]
                        if state["turn"] != turn or p["pending"] or str(turn) in row["end_recruit"]:
                            raise ValueError("Invalid precombat recruitment snapshot")
                        row["end_recruit"][str(turn)] = dict(tier=p["tier"], board_size=len(p["board"]),
                                                             total_atk_hp=sum(m["atk"]+m["hp"] for m in p["board"]))
            _, done, info = env.step(actions)
            for slot in slots:
                rows[slot]["rejected"] += int(info["rejected"][slot])
            for slot in np.flatnonzero(active & done):
                place = int(info["placement"][slot])
                if not 1 <= place <= 8:
                    raise ValueError("Invalid final placement")
                rows[slot]["placement"] = place
            if all(r["placement"] for r in rows):
                break
        else:
            raise RuntimeError("Evaluation exceeded its first-lobby driver guard")
        result.extend(rows)
    return result


def load_raw(path):
    return list(map(json.loads, gzip.decompress(path.read_bytes()).splitlines()))


def score(folder, label, identity, engine, path=None):
    folder.mkdir(exist_ok=True, parents=True)
    raw = folder / f"{label}.games.jsonl.gz"
    lock = folder / f"{label}.json"
    if lock.exists():
        stored = prior.read(lock)
        if stored["identity"] != identity or prior.digest(raw) != stored["raw_sha256"]:
            raise ValueError("Cached Stage 2 evaluation changed")
        rows = load_raw(raw)
    else:
        model = None
        if path:
            from curriculum37_model import load_policy
            model = load_policy(path, "cuda")
        rows = simulate(engine, full_rules(), identity["seed"], identity["games"], model)
        if path and prior.digest(path) != identity["policy_sha256"]:
            raise ValueError("Stage 2 weights changed during evaluation")
        temp = raw.with_suffix(".tmp")
        temp.write_bytes(gzip.compress("".join(json.dumps(r)+"\n" for r in rows).encode(),mtime=0))
        temp.replace(raw)
        prior.locked(lock, dict(identity=identity, raw_sha256=prior.digest(raw)))
    if [r["game"] for r in rows] != list(range(identity["games"])):
        raise ValueError("Missing or reordered paired game indices")
    return rows, prior.digest(raw)


def middle(rows):
    turns = {}
    for turn in (7,8,9):
        boards = [r["end_recruit"][str(turn)] for r in rows if str(turn) in r["end_recruit"]]
        turns[str(turn)] = dict(reached=sum(turn in r["recruits_reached"] for r in rows),
                                reached_next=sum(turn+1 in r["recruits_reached"] for r in rows), snapshot_count=len(boards),
                                median={k:float(np.median([b[k] for b in boards])) for k in
                                        ("tier","board_size","total_atk_hp")} if boards else {})
    return turns


def comparison(candidate, reference):
    report = prior.paired(candidate, reference)
    x, y = prior.placements(candidate), prior.placements(reference)
    report["first_rate_difference"] = dict(estimate=float((x==1).mean()-(y==1).mean()),
                                           ci95=prior.interval((x==1).astype(int)-(y==1).astype(int)))
    report["middle"] = {}
    for turn in (7,8,9):
        delta = np.array([int(turn in a["recruits_reached"])-int(turn in b["recruits_reached"])
                          for a,b in zip(candidate,reference,strict=True)])
        k = str(turn)
        paired = [(a["end_recruit"][k],b["end_recruit"][k]) for a,b in zip(candidate,reference,strict=True)
                  if k in a["end_recruit"] and k in b["end_recruit"]]
        report["middle"][k] = dict(reached_rate_difference=float(delta.mean()),reached_rate_ci95=prior.interval(delta),
                                   both_snapshots=len(paired),
                                   conditional_median_delta={m:float(np.median([a[m]-b[m] for a,b in paired]))
                                       for m in ("tier","total_atk_hp")} if paired else {})
    return report


def report_path(phase, budget, seed):
    return OUTPUT / phase / f"seed-{seed}-budget-{budget}.json"


def selection_path(budget):
    return OUTPUT / ("selection-extension.json" if budget == 3_000_000 else "selection-initial.json")


def choose(budget, parent_proof):
    budgets = (300_000,1_000_000) if budget == 1_000_000 else (3_000_000,)
    if budget == 3_000_000 and prior.read(selection_path(1_000_000))["outcome"] != "extend_to_3m":
        raise ValueError("Stage 2 extension was not allowed by initial discovery")
    reports = {}
    hashes = {}
    for amount in budgets:
        reports[amount] = {}
        hashes[amount] = {}
        for seed in SEEDS:
            path = report_path("validation",amount,seed)
            r = prior.read(path)
            if (r["phase"],r["budget"],r["train_seed"],r["parent_acceptance_sha256"]) != (
                    "validation",amount,seed,parent_proof):
                raise ValueError("Invalid validation phase, budget, seed or parent")
            reports[amount][seed] = r
            hashes[amount][seed] = prior.digest(path)
    nominated = budget if all(reports[budget][s]["qualifies"] for s in SEEDS) else None
    trend = {}
    if nominated is None and budget == 1_000_000:
        for seed in SEEDS:
            early, late = reports[300_000][seed], reports[1_000_000][seed]
            if early["identity"] != late["identity"]:
                raise ValueError("Initial discovery checkpoints do not use the same paired game conditions")
            trend[seed] = late["vs"]["parent"]["mean_placement_difference"] - early["vs"]["parent"]["mean_placement_difference"]
    outcome = ("nominate" if nominated is not None else "extend_to_3m" if trend and all(v<0 for v in trend.values())
               and all(r["action_gate"] for rs in reports.values() for r in rs.values()) else "stop")
    proof = dict(outcome=outcome, nominated_budget=nominated, validation_sha256=hashes, trend=trend,
                 parent_acceptance_sha256=parent_proof, policy_sha256={} if nominated is None else
                 {seed:reports[nominated][seed]["policy_sha256"] for seed in SEEDS})
    prior.locked(selection_path(budget),proof)
    return proof


def evaluate(phase, budget, seed, engine, parents, parent_budget, parent_proof):
    parent = parents[seed]
    if phase == "confirmation":
        lock = prior.read(selection_path(budget))
        if (lock["outcome"], lock["nominated_budget"], lock["parent_acceptance_sha256"]) != ("nominate",budget,parent_proof):
            raise ValueError("Requested budget was not nominated on Stage 2 discovery")
        val = report_path("validation",budget,seed)
        if prior.digest(val) != lock["validation_sha256"][str(budget)][str(seed)]:
            raise ValueError("Locked Stage 2 discovery record changed")
        game_seed = CONFIRMATION[budget][seed]
    else:
        if budget == 3_000_000 and prior.read(selection_path(1_000_000))["outcome"] != "extend_to_3m":
            raise ValueError("Stage 2 extension was not allowed by initial discovery")
        game_seed = DISCOVERY["extension" if budget == 3_000_000 else "initial"][seed]
    path, sha, state_sha = checkpoint(seed,budget,parent["sha256"])
    if phase=="confirmation" and sha!=lock["policy_sha256"][str(seed)]:
        raise ValueError("Candidate hash differs from frozen discovery")
    _, effective = prior.trial_environment(engine,1,game_seed,full_rules())
    identity = dict(seed=game_seed,games=GAMES[phase],rules=effective,native=engine.build_info()["source_hash"],
                    evaluator_sha256=prior.digest(Path(__file__)),rule_source_sha256=prior.digest(ROOT/"scripts/curriculum37_rules.py"),
                    model_source_sha256=prior.digest(ROOT/"scripts/curriculum37_model.py"),parent_sha256=parent["sha256"])
    folder = OUTPUT/phase/f"seed-{seed}"/str(game_seed)
    all_rows, raw_hashes = {}, {}
    for label, model, hash_value in (("script",None,None),("parent",parent["path"],parent["sha256"]),
                                      (f"candidate-{budget}",path,sha)):
        key = "candidate" if label.startswith("candidate") else label
        all_rows[key],raw_hashes[key] = score(folder,label,dict(identity,role=key,policy_sha256=hash_value),engine,model)
    summaries = {k:dict(prior.summary(rows),middle=middle(rows)) for k,rows in all_rows.items()}
    vs = {k:comparison(all_rows["candidate"],all_rows[k]) for k in ("parent","script")}
    action_gate = not any(r["rejected"] or r["outside_mask"] for r in summaries.values())
    report = dict(phase=phase,budget=budget,train_seed=seed,parent_budget=parent_budget,parent_acceptance_sha256=parent_proof,
                  identity=identity,policy_sha256=sha,state_sha256=state_sha,raw_sha256=raw_hashes,summary=summaries,vs=vs,
                  action_gate=action_gate,qualifies=action_gate and vs["parent"]["ci95"][1]<0,
                  scope="Fixed simulator conditions. Recruitment medians condition on surviving to the snapshot.")
    prior.locked(report_path(phase,budget,seed),report)
    if phase=="confirmation" and all(report_path(phase,budget,s).is_file() for s in SEEDS):
        done = {s:prior.read(report_path(phase,budget,s)) for s in SEEDS}
        for s, r in done.items():
            expected = ("confirmation", budget, s, CONFIRMATION[budget][s], parent_proof, lock["policy_sha256"][str(s)])
            actual = (r["phase"], r["budget"], r["train_seed"], r["identity"]["seed"],
                      r["parent_acceptance_sha256"], r["policy_sha256"])
            if actual != expected:
                raise ValueError("Confirmation result differs from the frozen seed or selected policy")
        prior.locked(OUTPUT/f"acceptance-{budget}.json",dict(budget=budget,
            both_pass=all(r["qualifies"] for r in done.values()), selection_sha256=prior.digest(selection_path(budget)),
            results={s:prior.digest(report_path(phase,budget,s)) for s in SEEDS}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("validation","select","confirmation"),required=True)
    parser.add_argument("--budget",type=int,choices=BUDGETS,required=True)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args = parser.parse_args()
    if args.phase=="select" and (args.budget==300_000 or args.seed is not None):
        parser.error("Selection uses both training seeds and requires --budget 1000000 or 3000000")
    if args.phase=="confirmation" and args.budget not in CONFIRMATION:
        parser.error("Confirmation requires a nominated 1M or 3M checkpoint")
    freeze()
    parent_budget, approval, parents = validated_parents()
    lock = RUN/"evaluation"
    lock.mkdir(exist_ok=True,parents=True)
    with run_lock(lock):
        if args.phase=="select":
            print(json.dumps(choose(args.budget,approval)))
        else:
            torch.set_num_threads(2)
            engine = full_environment()
            for seed in ((args.seed,) if args.seed is not None else SEEDS):
                report = evaluate(args.phase,args.budget,seed,engine,parents,parent_budget,approval)
                print(json.dumps({k:report[k] for k in ("phase","train_seed","budget","qualifies","vs")}),flush=True)


if __name__=="__main__":
    main()
