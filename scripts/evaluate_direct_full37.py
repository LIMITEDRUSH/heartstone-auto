"""Paired full-rules exam of matched cumulative budgets, with observed voluntary upgrades."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import evaluate_stage5_pilot as pilot
import scale_stage2_exam as exam
from curriculum37_model import load_policy
from train_stage_a import run_lock


run = exam.run
audit = pilot.audit
ROOT = run.ROOT.parent / "direct-full-from-zero-v1"
REPORT = run.REPORT.parent / "direct-full-from-zero"
PROTOCOL = REPORT / "evaluation-protocol.json"
TURNS = (7, 8, 9)


class UpgradeLobbies(exam.CheckedLobbies):
    """Keep a per-turn ledger off the policy path. Only successful steps enter finished rows."""
    def __init__(self, env, n):
        super().__init__(env, n)
        self.recruits = [{} for _ in range(n)]
        self.upgrades = [[] for _ in range(n)]

    def step(self, actions):
        for lane in np.flatnonzero(self.live & self.obs["ready"][::self.width]):
            slot = int(lane) * self.width
            f = self.obs["features"][slot]
            if f[1]:  # Hero selection does not offer a recruit turn.
                continue
            turn = round(float(f[0]) * 20)
            tier = round(float(f[10]) * 6)
            tally = self.recruits[lane].setdefault(str(turn), dict(
                entry_tier=tier, entry_alive=round(float(f[3]) * 8), free_legal=0, free_taken=0))
            available = bool(self.obs["action_mask"][slot, 3])
            # obs.rs writes g.upgrade_price(p)/10 at global offset 11.
            free = available and f[11] == 0
            taken = actions[slot] == 3
            if taken and not available:
                raise ValueError("A voluntary upgrade must be native-legal")
            tally["free_legal"] += int(free)
            tally["free_taken"] += int(free and taken)
            if taken:
                self.upgrades[lane].append(dict(turn=turn, tier_before=tier, price=round(float(f[11]) * 10)))
        return super().step(actions)


def score(engine, model, bank, seed, count, offset):
    batches = []

    def instrument(env, n):
        batch = UpgradeLobbies(env, n)
        batches.append(batch)
        return batch

    with patch.object(exam, "CheckedLobbies", side_effect=instrument):
        rows = exam.score_block(engine, model, bank, seed, count, offset)
    batch, = batches
    for lane, row in enumerate(rows):
        turns, upgrades = batch.recruits[lane], batch.upgrades[lane]
        if list(map(int, turns)) != row["recruits_reached"]:
            raise ValueError("Separate recruitment counters disagree")
        if sum(t["free_taken"] for t in turns.values()) != sum(e["price"] == 0 for e in upgrades):
            raise ValueError("Free upgrade counts disagree")
        row.update(upgrade_turns=turns, upgrades=upgrades,
                   first_voluntary_upgrade_turn=upgrades[0]["turn"] if upgrades else None)
    return rows


def describe_free(turn_sets):
    counters = [t for turns in turn_sets for t in turns]
    data = {}
    levels = {"decision": (sum(t["free_legal"] for t in counters), sum(t["free_taken"] for t in counters)),
              "turn": (sum(t["free_legal"] > 0 for t in counters), sum(t["free_taken"] > 0 for t in counters)),
              "game": (sum(any(t["free_legal"] for t in turns) for turns in turn_sets),
                       sum(any(t["free_taken"] for t in turns) for turns in turn_sets))}
    for label, (opportunities, adoptions) in levels.items():
        data[label] = dict(opportunities=opportunities, adoptions=adoptions,
                           fraction=adoptions / opportunities if opportunities else None)
    return data


def summarize(rows):
    ranks, result = pilot.summarize(rows)
    firsts = [r["first_voluntary_upgrade_turn"] for r in rows]
    upgraded = [v for v in firsts if v is not None]
    result["upgrade"] = dict(
        ever=len(upgraded), by_t9=sum(v <= 9 for v in upgraded), all_lobbies=len(rows),
        first_turn_counts=dict(sorted(Counter(upgraded).items())), never_eliminated=sum(
            r["placement"] != 1 and t is None for r, t in zip(rows, firsts, strict=True)),
        never_won=sum(r["placement"] == 1 and t is None for r, t in zip(rows, firsts, strict=True)))
    result["free_upgrade"] = describe_free([list(r["upgrade_turns"].values()) for r in rows])
    result["free_by_turn"] = {}
    for key in sorted({k for r in rows for k in r["upgrade_turns"]}, key=int):
        turns = [r["upgrade_turns"][key] for r in rows if key in r["upgrade_turns"]]
        result["free_by_turn"][key] = dict(reached=len(turns), **describe_free([[t] for t in turns]))
    for t in TURNS:
        key = str(t)
        entry = [r["upgrade_turns"][key] for r in rows if key in r["upgrade_turns"]]
        ends = [r["end_recruit"][key] for r in rows if key in r["end_recruit"]]
        on_time = [r for r in rows if t in r["recruits_reached"] and r["first_voluntary_upgrade_turn"] is not None
                   and r["first_voluntary_upgrade_turn"] <= t]
        result["middle"][key].update(
            all_lobbies=len(rows), first_upgrade_by_turn_in_reached=len(on_time),
            entry_tier_counts=dict(sorted(Counter(b["entry_tier"] for b in entry).items())),
            entry_alive_counts=dict(sorted(Counter(b["entry_alive"] for b in entry).items())),
            end_tier_counts=dict(sorted(Counter(b["tier"] for b in ends).items())),
            end_board_size_counts=dict(sorted(Counter(b["board_size"] for b in ends).items())))
    return ranks, result


def paired_conditional(left, right):
    """Whole-lobby resampling, preserving each policy's own eligible population."""
    samples = audit.bootstrap(len(left))
    rates = []
    for values in (left, right):
        present = np.array([v is not None for v in values])
        events = np.array([bool(v) for v in values])
        if not present.any():
            return dict(estimate=None, ci95=None, valid_draws=0)
        numer = events[samples].sum(axis=1)
        denom = present[samples].sum(axis=1)
        rates.append((events.sum() / present.sum(), np.divide(numer, denom,
                      out=np.full(len(denom), np.nan), where=denom > 0)))
    delta = rates[0][1] - rates[1][1]
    finite = delta[np.isfinite(delta)]
    return dict(estimate=float(rates[0][0] - rates[1][0]),
                ci95=np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
                valid_draws=len(finite))


def paired(rows, refs, ranks, base):
    result = pilot.compare(rows, refs, ranks, base)
    def rate(rows, predicate):
        return [predicate(r) for r in rows]

    stats = {"voluntary_upgrade_ever": lambda r: bool(r["upgrades"]),
             "voluntary_upgrade_by_t9": lambda r: any(e["turn"] <= 9 for e in r["upgrades"]),
             "r9_tier1_among_reached": lambda r: (r["upgrade_turns"]["9"]["entry_tier"] == 1
                                                  if "9" in r["upgrade_turns"] else None),
             "r9_tier1_among_end_snapshots": lambda r: (r["end_recruit"]["9"]["tier"] == 1
                                                        if "9" in r["end_recruit"] else None)}
    result["upgrade_rate_differences"] = {
        k: paired_conditional(rate(rows, pred), rate(refs, pred)) for k, pred in stats.items()}
    return result


def get_weight(kind, seed, budget):
    if kind == "script":
        return None, "native bot"
    if kind == "direct":
        folder = ROOT / f"seed-{seed}"
        receipt = audit.read(folder / f"milestone-{budget}.json")
        if (receipt["seed"], receipt["ppo_decisions"]) != (seed, budget):
            raise ValueError("Direct milestone seed or count mismatch")
        expected = receipt["policy_sha256"]
        n = budget
    elif budget == 6_000_000:
        folder = run.ROOT / f"seed-{seed}"
        expected = audit.read(run.REPORT / "lineage-audit.json")["seeds"][str(seed)]["final"]["policy_sha256"]
        n = 3_000_000
    else:
        folder = audit.RUN / f"seed-{seed}"
        receipt = audit.read(audit.OUT / "milestones" / f"seed-{seed}-budget-{budget}.json")
        if (receipt["train_seed"], receipt["ppo_decisions"]) != (seed, budget):
            raise ValueError("Original milestone seed or count mismatch")
        expected = receipt["policy_sha256"]
        n = budget
    path = folder / f"policy-{n}.pt"
    run.old.expect_sha(path, expected)
    return path, expected


def seed_audit(plan, budget, direct):
    n, batch = plan["games_per_field_per_policy"], plan["lobbies_per_block"]
    fields = {f: audit.episode_seeds(spec["first_seed"], n, batch) for f, spec in plan["fields"].items()}
    exam_ids = set.union(*fields.values())
    if len(exam_ids) != n * len(fields):
        raise ValueError("Repeated exam episode")
    prior = audit.read(pilot.PROTOCOL)
    for spec in prior["fields"].values():
        if exam_ids & audit.episode_seeds(spec["first_seed"], prior["games_per_field_per_policy"], 32):
            raise ValueError("Previously seen pilot hall")
    records = {}
    for seed in plan["seeds"]:
        name = f"seed-{seed}"
        sources = {"original-simple": [audit.RUN / name], "original-full": [run.PARENT / name, run.ROOT / name]}
        if direct:
            sources["direct"] = [ROOT / name]
        for kind, paths in sources.items():
            seen, used = set(), 0
            limit = budget if kind == "direct" else 3_000_000
            for folder in paths:
                for path in sorted((folder / "updates").glob("*.json")):
                    if used >= limit:
                        break
                    u = audit.read(path)
                    if u["games"] % 64:
                        raise ValueError(f"Unexpected train block size at {path}")
                    ep = audit.episode_seeds(u["seed"], u["games"], 64)
                    if len(ep) != u["games"] or ep & seen or ep & exam_ids:
                        raise ValueError(f"Duplicate native training episode or train/exam overlap at {path}")
                    seen.update(ep)
                    used += u["used"]
            if used != limit:
                raise ValueError(f"Wrong effective train budget {kind}/{name}: {used} of {limit}")
            records[f"{kind}/{seed}"] = dict(effective_decisions=used, distinct_training_halls=len(seen))
    return dict(fields={k: len(v) for k, v in fields.items()}, train=records, overlaps=0)


def smoke(plan):
    engine = run.exam.full_environment()
    if (engine.game_version(), engine.build_info()["source_hash"]) != (plan["build"], plan["native"]):
        raise ValueError("Unexpected smoke engine")
    from bgagent import evaluation
    choose = evaluation._choose
    def cpu_choose(model, f, c, mask, sample, device, amp, rng):
        return choose(model, f, c, mask, sample, torch.device("cpu"), False, rng)

    train = pilot.DATA / "banks/train.json"
    release = audit.read(pilot.RELEASE)
    run.old.expect_sha(train, release["roles"]["train"]["sha256"])
    import json
    bank, info = exam.diag.load_exam(train, json.loads(engine.catalog_json()))
    if info["rejected"]:
        raise ValueError("Training smoke bank rejected")
    path, sha = get_weight("original", 19001, 1_000_000)
    model = load_policy(path, "cpu")
    result = {}
    for field, boards, policy in (("script", None, None), ("recorded_script", bank, None), ("recorded_model", bank, model)):
        start = 1_773_000_000
        with patch.object(evaluation, "_choose", side_effect=cpu_choose):
            rows = score(engine, policy, boards, start, 2, 0)
            control = exam.score_block(engine, policy, boards, start, 2, 0)
        pilot.verify_rows(rows, 2, [r["initial_sha256"] for r in control])
        if any(any(r[k] != v for k, v in c.items()) for r, c in zip(rows, control, strict=True)):
            raise ValueError("Instrumentation altered an original action, outcome, or snapshot")
        ranks, stats = summarize(rows)
        if paired(rows, rows, ranks, ranks)["ci95"] != [0., 0.]:
            raise ValueError("Self comparison was nonzero")
        result[field] = dict(games=2, native_comparison_unchanged=True, policy_sha256=sha if policy else None,
                             free=stats["free_upgrade"], upgrade=stats["upgrade"], ranks=ranks.tolist())
    if not any(v["free"]["decision"]["opportunities"] for v in result.values()):
        raise ValueError("Smoke failed to expose a native legal free upgrade")
    run.freeze(REPORT / "evaluator-smoke.json", result)
    print("CPU smoke verified against the uninstrumented evaluator.", flush=True)


def evaluate(plan, budgets, controls_only):
    engine = run.exam.full_environment()
    if (engine.game_version(), engine.build_info()["source_hash"]) != (plan["build"], plan["native"]):
        raise ValueError("Exam requires the frozen native build")
    source = dict(pilot.sources(), **{Path(__file__).name: audit.sha(Path(__file__))})
    run.freeze(REPORT / "evaluation-implementation.json", source)
    protocol_sha = audit.sha(PROTOCOL)
    src_sha = audit.sha(REPORT / "evaluation-implementation.json")
    bank = pilot.validation_bank(engine, plan)
    n, batch = plan["games_per_field_per_policy"], plan["lobbies_per_block"]
    if batch != exam.BATCH_SIZE:
        raise ValueError("Native block size changed")
    for budget in budgets:
        mode = "controls" if controls_only else "paired"
        proof = seed_audit(plan, budget, direct=not controls_only)
        run.freeze(REPORT / f"evaluation-seeds-{mode}-{budget}.json", proof)
        arms = ["original"] if controls_only else ["original", "direct"]
        labels = {"script": get_weight("script", None, None)}
        for seed in plan["seeds"]:
            for arm in arms:
                labels[f"{seed}-{arm}-{budget}"] = get_weight(arm, seed, budget)
        fields = {}
        for field, spec in plan["fields"].items():
            rows_by, ranks, stats, comparisons = {}, {}, {}, {}
            expected = None
            for label, (path, sha) in labels.items():
                model = None
                rows = []
                def collect():
                    nonlocal model
                    if path and model is None:
                        model = load_policy(path, "cuda")
                    return score(engine, model, bank if field == "validation" else None, seed0, count, offset)
                for offset in range(0, n, batch):
                    if (ROOT / "pause.requested").exists():
                        print("Paused at a committed exam block.", flush=True)
                        return
                    count, seed0 = min(batch, n - offset), spec["first_seed"] + offset
                    identity = dict(protocol=protocol_sha, implementation=src_sha, native=plan["native"], field=field,
                                    bank=spec.get("bank_sha256"), label=label, policy_sha256=sha, seed=seed0, count=count)
                    folder = REPORT / "games" / field / label / str(offset)
                    rows.extend(exam.cached_block(folder, identity, collect))
                pilot.verify_rows(rows, n, expected)
                if expected is None:
                    expected = [r["initial_sha256"] for r in rows]
                del model
                rows_by[label] = rows
                ranks[label], stats[label] = summarize(rows)
                print(f"{field} {label}: verified {n} matched full lobbies", flush=True)
            if not controls_only:
                for seed in plan["seeds"]:
                    old, new = (f"{seed}-{arm}-{budget}" for arm in ("original", "direct"))
                    comparisons[str(seed)] = paired(rows_by[new], rows_by[old], ranks[new], ranks[old])
            fields[field] = dict(policies=stats, direct_minus_original=comparisons,
                                 ordered_lobby_sha256=hashlib.sha256("".join(expected).encode()).hexdigest())
        run.freeze(REPORT / f"evaluation-{mode}-{budget}.json", dict(
            cumulative_decisions=budget, protocol_sha256=protocol_sha, implementation_sha256=src_sha,
            checkpoint_sha256={k: v[1] for k, v in labels.items()}, fields=fields))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("protocol", "smoke", "controls", "run"))
    cli.add_argument("--budget", type=int, choices=(1_000_000, 3_000_000, 6_000_000))
    args = cli.parse_args()
    plan = audit.read(PROTOCOL)
    if args.action == "protocol":
        print(PROTOCOL, audit.sha(PROTOCOL))
        return
    torch.set_num_threads(2)
    if args.action == "smoke":
        smoke(plan)
        return
    ROOT.mkdir(exist_ok=True, parents=True)
    with run_lock(ROOT):
        evaluate(plan, [args.budget] if args.budget else plan["budgets"], args.action == "controls")


if __name__ == "__main__":
    main()
