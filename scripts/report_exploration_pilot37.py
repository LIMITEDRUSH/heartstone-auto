"""Reconcile exploration exposure and score final exports on fixed probe observations."""
from collections import Counter
from pathlib import Path

import audit_transition_exploration37 as probe
import evaluate_post_triple37 as inputs
import evaluate_triple_upgrade37 as factorial
import test_upgrade_routes37 as routes
import train_triple_action_exploration37 as trial


def audit_seed(seed, spec):
    checkpoint = trial.ROOT / f"seed-{seed}"
    rows = [routes.read(path) for path in sorted((checkpoint / "updates").glob("*.json"))]
    used = 0
    by_phase = {}
    for i, row in enumerate(rows):
        end, target = next((boundary, probability) for boundary, probability in trial.SCHEDULE if boundary > used)
        if (row["target_probability"] != {"A": 0, "B": target}
                or row["seed"] != trial.SEEDS[seed] + spec["rollout_update_stride"] * i
                or row["used"] != len(row["steps"]) * spec["configs"][str(seed)]["minibatch"]
                or used + row["used"] > end):
            raise ValueError("Unexpected rollout or effective optimizer schedule")
        used += row["used"]
        observed = by_phase.setdefault(target, {a: Counter() for a in trial.BRANCHES})
        for arm in trial.BRANCHES:
            evidence = row["rollout"][arm]
            counters = observed[arm]
            counters.update(evidence["context"])
            counters.update(ppo=row["used"], training_games=sum(evidence["place_counts"].values()))
            for step in row["steps"]:
                counters["optimizer_contexts"] += step[arm]["context_decisions"]
                counters["optimizer_upgrades"] += step[arm]["context_upgrades"]
                counters["optimizer_biased_decisions"] += step[arm]["biased_decisions"]
            if evidence["context"].get("proposed_upgrades", 0) != evidence["context"].get("accepted_upgrades", 0):
                raise ValueError("An exploratory proposal was rejected")
            if (arm == "A" or target == 0) and counters["optimizer_biased_decisions"]:
                raise ValueError("The unassisted training phase used an action offset")
    if used != spec["new_budget_per_branch"]:
        raise ValueError("Pilot did not use its matched effective decision budget")
    paths, receipts = {}, {}
    for arm in trial.BRANCHES:
        folder = trial.ROOT / arm / f"seed-{seed}"
        final = routes.read(folder / "final.json")
        path = folder / f"policy-{final['cumulative_ppo']}.pt"
        if (final["added_ppo"] != used or final["optimizer_steps"] != sum(len(r["steps"]) for r in rows)
                or final["parent_sha256"] != spec["parent_sha256"][str(seed)]
                or final["zero_offset_ppo"] != (used if arm == "A" else by_phase[0][arm]["ppo"])
                or final["exported_policy_bias"] or routes.store.FINGERPRINT(path) != final["policy_sha256"]):
            raise ValueError("A final export does not match its optimization audit")
        paths[arm], receipts[arm] = path, final
    return by_phase, paths, receipts


def write_report(results):
    lines = [
        "# 升本探索的等预算 PPO 试验", "",
        "两颗 600 万次基线各分 A/B，两臂各新增 4 万次有效 PPO 决策，使用同样的对手和终局奖励。"
        "B 仅在可见第三张牌、可付升本与买牌费用的上下文中增加训练采样概率。"
        "前两个阶段的父模型目标概率分别为 5% 和 2.5%。实际采样分布保留合法动作，并在优化时使用原采样偏置。"
        "最后 2 万次决策及导出策略均使用零偏置。", "",
        "| 种子 | 训练阶段 | B 遇到机会的对局 | 实际执行升本 A／B | 进入优化的小批次升本 A／B |",
        "|---|---|---:|---:|---:|",
    ]
    for seed, item in results.items():
        for probability, vals in item["phases"].items():
            a, b = vals["A"], vals["B"]
            lines.append(f"| {seed} | {probability:.1%} | {b['context_lobbies']} | "
                         f"{a['accepted_upgrades']}／{b['accepted_upgrades']} | "
                         f"{a['optimizer_upgrades']}／{b['optimizer_upgrades']} |")
    lines += ["", "## 零偏置权重在固定买前状态上的概率", "",
              "| 种子 | 父权重升本概率中位数 | A 中位数 | B 中位数 | B 贪心升本 |",
              "|---|---:|---:|---:|---:|"]
    for seed, item in results.items():
        profile = item["probe"]
        lines.append(f"| {seed} | {profile['parent']['upgrade_median']:.3g} | "
                     f"{profile['A']['upgrade_median']:.3g} | {profile['B']['upgrade_median']:.3g} | "
                     f"{profile['B']['greedy_upgrades']}/{profile['B']['roots']} |")
    lines += ["", "固定局面仅用于复查动作分布，正常开局成绩另行核验。第六步和封存录像待用户确认。", "",
              "[训练协议](training-protocol.json) · [曝光、权重和概率的核验](exploration-check.json)"]
    (trial.OUT / "RESULTS.zh-CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    routes.torch.set_num_threads(2)
    spec = routes.read(trial.OUT / "training-protocol.json")
    engine, bank, _, parents, _ = inputs.inputs()
    results = {}
    for seed in routes.MODELS:
        by_phase, paths, receipts = audit_seed(seed, spec)
        paths["parent"] = parents[seed][0]
        profiles = {a: probe.analyze(engine, bank, p, factorial.OUT, seed, "confirm")
                    for a, p in paths.items()}
        results[str(seed)] = dict(phases=by_phase, receipts=receipts, probe=profiles)
        print(seed, "phases", by_phase, "unassisted probability medians",
              {a: v["upgrade_median"] for a, v in profiles.items()}, flush=True)
    routes.store.freeze(trial.OUT / "exploration-check.json", dict(
        protocol_sha256=routes.store.FINGERPRINT(trial.OUT / "training-protocol.json"),
        reviewer_sha256=routes.store.FINGERPRINT(Path(__file__)), seeds=results,
    ))
    write_report(results)


if __name__ == "__main__":
    main()
