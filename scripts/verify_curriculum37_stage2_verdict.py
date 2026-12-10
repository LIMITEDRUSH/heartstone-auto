"""Recalculate the 1M cold-only Stage 2 verdict from paired simulation rows and checkpoint tensors."""
import gzip
import json
from pathlib import Path

import torch

import verify_curriculum37_stage1_verdict as base


OUT = base.PROJECT / "results/curriculum-37.2/stage2"
RUN = base.RUN.parent / "curriculum-stage2-cold-v1"
BUDGET = 1_000_000
PARENT = 3_000_000


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def identical(x, y):
    return (x.keys() == y.keys() and all(x[k].dtype == y[k].dtype and x[k].shape == y[k].shape
            and torch.equal(x[k], y[k]) for k in x))


def lineage(seed):
    path = RUN / f"seed-{seed}"
    parent_path = base.RUN / f"seed-{seed}/policy-{PARENT}.pt"
    parent = checkpoint(parent_path)
    start, finish = (checkpoint(path / f"state-{n}.pt") for n in (0, BUDGET))
    start_sha = base.sha(parent_path)
    assert start["parent_policy_sha256"] == finish["parent_policy_sha256"] == start_sha
    assert (parent["ppo_decisions"], start["ppo_decisions"], finish["ppo_decisions"]) == (PARENT, 0, BUDGET)
    assert identical(parent["model"], start["model"]) and not identical(start["model"], finish["model"])
    for amount, state in ((0, start), (BUDGET, finish)):
        policy_path = path / f"policy-{amount}.pt"
        policy = checkpoint(policy_path)
        public = base.read(OUT / f"seed-{seed}-{amount}.json")
        assert identical(state["model"], policy["model"]) and policy["ppo_decisions"] == amount
        assert base.sha(policy_path) == public["policy_sha256"]
        assert base.sha(path / f"state-{amount}.pt") == public["state_sha256"]
        assert public["parent_budget"] == PARENT and public["parent_policy_sha256"] == start_sha
        assert state["status"]["ppo_decisions"] == public["ppo_decisions"] == amount
    assert not start["optimizer"]["state"] and finish["optimizer"]["state"]
    updates = [base.read(p) for p in sorted((path / "updates").glob("*.json"))]
    assert sum(u["used"] for u in updates) == BUDGET
    for k, field in (("games", "games"), ("collected", "collected_decisions")):
        assert sum(u[k] for u in updates) == public[field]
    assert all(u["verified_empty_players"] == u["games"] * 8 and u["rejected"] == u["forced"] == 0 for u in updates)
    seed_set = set()
    protocol = base.read(path / "protocol.json")
    for i, u in enumerate(updates):
        assert u["seed"] == protocol["seed_base"] + i * 10_000
        seed_set.update(base.episode_seeds(u["seed"], u["games"], protocol["config"]["n_games"]))
    assert len(seed_set) == public["games"]
    return dict(parent_sha256=start_sha, stage2_start_sha256=base.sha(path / "policy-0.pt"),
                final_sha256=public["policy_sha256"], final_state_sha256=public["state_sha256"],
                equal_start_state_tensor_count=len(parent["model"]), parent_training_decisions=PARENT,
                added_ppo_decisions=BUDGET, cumulative_ppo_decisions=PARENT+BUDGET,
                collected_decisions=public["collected_decisions"], first_episodes=public["games"],
                verified_empty_player_histories=public["games"]*8), seed_set


def confirmation(seed, chain, exam_seed):
    prefix = OUT / "confirmation"
    report_path = prefix / f"seed-{seed}-budget-{BUDGET}.json"
    report = base.read(report_path)
    ident = report["identity"]
    assert (report["train_seed"], report["budget"], report["parent_budget"], report["phase"]) == (seed, BUDGET, PARENT, "confirmation")
    assert (ident["seed"], ident["games"], ident["parent_sha256"]) == (exam_seed, 256, chain["parent_sha256"])
    assert ident["native"] == "6c2afe6701810e7c" and ident["rules"]["timewarp_enabled"]
    assert report["policy_sha256"] == chain["final_sha256"] and report["state_sha256"] == chain["final_state_sha256"]
    assert report["parent_acceptance_sha256"] == base.sha(base.OUT / f"acceptance-{PARENT}.json")
    folder = prefix / f"seed-{seed}" / str(exam_seed)
    ranks, summaries = {}, {}
    for role, name, sha in (("script", "script", None), ("parent", "parent", chain["parent_sha256"]),
                            ("candidate", f"candidate-{BUDGET}", chain["final_sha256"])):
        raw = folder / (name + ".games.jsonl.gz")
        lock = base.read(folder / (name + ".json"))
        assert base.sha(raw) == lock["raw_sha256"] == report["raw_sha256"][role]
        assert lock["identity"] == dict(ident, role=role, policy_sha256=sha)
        with gzip.open(raw) as fp:
            rows = list(map(json.loads, fp))
        assert [r["game"] for r in rows] == list(range(256))
        ranks[role], summaries[role] = base.rows_summary(rows)
        assert all(report["summary"][role][k] == v for k, v in summaries[role].items())
    vs = {k: base.paired(ranks["candidate"], ranks[k]) for k in ("parent", "script")}
    assert all(report["vs"][k][field] == v for k, stats in vs.items() for field, v in stats.items())
    no_illegal = all(s["rejected"] == 0 and s["outside_mask"] == 0 for s in summaries.values())
    passed = no_illegal and vs["parent"]["ci95"][1] < 0
    assert report["qualifies"] == passed and report["action_gate"] == no_illegal
    return dict(seed=seed, exam_seed=exam_seed, confirmation_sha256=base.sha(report_path),
                raw_sha256=report["raw_sha256"], summary=summaries, vs=vs, qualifies=passed, lineage=chain)


def main():
    torch.set_num_threads(1)
    assert base.read(OUT / "supervision.json")["state"] == "accepted"
    accepted = base.read(OUT / f"acceptance-{BUDGET}.json")
    parent_approval = base.read(base.OUT / f"acceptance-{PARENT}.json")
    sel = base.read(OUT / "selection-initial.json")
    assert (sel["outcome"], sel["nominated_budget"]) == ("nominate", BUDGET)
    assert accepted["selection_sha256"] == base.sha(OUT / "selection-initial.json")
    protocol = base.read(OUT / "evaluation-protocol.json")
    initial = base.read(base.OUT / "evaluation-protocol.json")
    evidence, distinct = [], set()
    for seed in base.SEEDS:
        chain, training = lineage(seed)
        exam = protocol["confirmation_seeds"][str(BUDGET)][str(seed)]
        report = confirmation(seed, chain, exam)
        assert accepted["results"][str(seed)] == report["confirmation_sha256"]
        assert sel["policy_sha256"][str(seed)] == chain["final_sha256"]
        old_exam = initial["confirmation"][str(PARENT)][str(seed)]
        old = base.measure("confirmation", seed, PARENT, old_exam, 256)
        assert parent_approval["passed"] and parent_approval["per_seed"][str(seed)] == dict(passed=True, report_sha256=old["report_sha256"])
        assert old["qualifies"] and old["model_sha256"] == chain["parent_sha256"]
        report["same_parent_original_stage1_simplified_confirmation"] = dict(
            rules="stage 1 simplified", exam_seed=old_exam, policy=old["summary"]["policy"], report_sha256=old["report_sha256"])
        evidence.append(report)
        val = protocol["discovery_seeds"]["initial"][str(seed)]
        for cohort in (training, base.episode_seeds(val,128,32), base.episode_seeds(exam,256,32),
                       base.episode_seeds(old_exam,256,32)):
            assert distinct.isdisjoint(cohort)
            distinct.update(cohort)
    assert all(r["qualifies"] for r in evidence) == accepted["both_pass"] is True
    gate = base.read(OUT / "expanded-cold-gate.json")
    assert gate["decision"]["status"] == "HOLD"
    result = dict(state="accepted_cold_first_episode", build="37.2.0.258741", native="6c2afe6701810e7c",
                  games_per_arm_per_seed=256, confirmation_scenarios="Same lobbies across arms within each seed. Separate between seeds.",
                  bootstrap="10,000 paired whole lobbies; percentile 95% interval; PCG64(179)",
                  seed_check="Actual native first-episode seeds are disjoint across both Stage 2 training, discovery and confirmation cohorts and the two Stage 1 confirmation cohorts.",
                  parent_comparison="Same Stage 1 weights are re-evaluated under Stage 2 rules and are the within-lobby reference. Original Stage 1 scores use simplified rules and different lobbies.",
                  qualification="Both seeds require the paired candidate-minus-parent 95% upper bound < 0, with no rejected or outside-mask actions.",
                  acceptance_sha256=base.sha(OUT / f"acceptance-{BUDGET}.json"), per_seed=evidence,
                  scope=protocol["rules_scope"], unrestricted_cross_lobby_status="HOLD", cross_lobby_gate=gate["decision"]["reason"],
                  real_recorded_holdout_accessed=False)
    target = OUT / "independent-verdict.json"
    if target.exists():
        assert base.read(target) == result
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["state"], base.sha(target))


if __name__ == "__main__":
    main()
