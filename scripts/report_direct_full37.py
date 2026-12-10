"""Render the frozen direct-versus-curriculum exams in English and Chinese."""
import argparse
import hashlib
import json
from pathlib import Path


REPORT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/direct-full-from-zero"


def signed(value):
    return f"{value:+.3f}"


def ci(entry, estimate):
    bounds = entry["ci95"]
    return f"{signed(entry[estimate])} [{signed(bounds[0])}, {signed(bounds[1])}]"


def md_table(columns, rows):
    parts = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    parts.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
    return "\n".join(parts)


def read_data(budgets):
    protocol_path = REPORT / "evaluation-protocol.json"
    plan = json.loads(protocol_path.read_bytes())
    plan_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    data = {}
    for b in budgets:
        report = json.loads((REPORT / f"evaluation-paired-{b}.json").read_bytes())
        if report["protocol_sha256"] != plan_sha or report["cumulative_decisions"] != b:
            raise ValueError("Budget or preregistration digest mismatch")
        data[b] = report
    return plan, data


def plot_comparisons(plan, data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharex=True, sharey="row")
    colors = ("#00736b", "#ad4a24")
    for col, (field, title) in enumerate((("script", "Native scripts"), ("validation", "Firestone validation"))):
        axes[0, col].set_title(title)
        for index, seed in enumerate(plan["seeds"]):
            x = [budget / 1e6 + (-.06, .06)[index] for budget in data]
            outcomes = [report["fields"][field]["direct_minus_original"][str(seed)] for report in data.values()]
            upgrades = [r["upgrade_rate_differences"]["voluntary_upgrade_by_t9"] for r in outcomes]
            for ax, records, key, scale in ((axes[0, col], outcomes, "mean_placement_difference", 1),
                                            (axes[1, col], upgrades, "estimate", 100)):
                values = [r[key] * scale for r in records]
                lower = [v - r["ci95"][0] * scale for v, r in zip(values, records)]
                upper = [r["ci95"][1] * scale - v for v, r in zip(values, records)]
                ax.errorbar(x, values, yerr=[lower, upper], label=f"Seed {seed}", color=colors[index],
                            marker=("o", "s")[index], markersize=5, lw=1.6, capsize=3)
        for ax in axes[:, col]:
            ax.axhline(0, color="#545c64", lw=1.0, zorder=0)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xticks(list(b / 1e6 for b in data))
            ax.set_xlim(.6, max(data) / 1e6 + .4)
        axes[1, col].set_xlabel("Effective PPO decisions per seed (millions)")
    axes[0, 0].set_ylabel("Mean placement difference\n(lower favors direct training)")
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[1, 0].set_ylabel("Upgraded by turn 9\n(difference in percentage points)")
    axes[1, 0].set_yticks([-100, -50, 0, 50, 100])
    axes[1, 0].set_ylim(-110, 110)
    fig.suptitle("Full rules from game one minus the original curriculum", fontsize=15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(.5, .94), frameon=False)
    fig.text(.5, .035, "256 matched lobbies per field. Bars show paired 95% bootstrap intervals.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.13, right=.97, top=.81, bottom=.16, wspace=.18, hspace=.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render(plan, data, zh, lang_paths):
    def tr(en, cn):
        return cn if zh else en

    field_names = {"script": tr("Native scripts", "原生脚本"), "validation": tr("Firestone", "Firestone")}
    route_names = {"original": tr("Curriculum", "原课程"), "direct": tr("Direct", "直接完整")}
    alt, target = tr("中文", "English"), lang_paths[not zh].name
    bot_rates, performance, diagnostics, middle = [], [], [], []
    for budget, report in data.items():
        stage = f"{budget // 1_000_000}M"
        for field, output in report["fields"].items():
            policies = output["policies"]
            field_name = field_names[field]
            if budget == min(data):
                bot = policies["script"]
                bot_rates.append([field_name, f"{bot['mean']:.3f}", bot["first"], bot["top4"], bot["eighth"]])
            for seed in plan["seeds"]:
                old, new = (policies[f"{seed}-{arm}-{budget}"] for arm in ("original", "direct"))
                pair = output["direct_minus_original"][str(seed)]
                def counts(p):
                    return f"{p['first']}/{p['top4']}/{p['eighth']}"
                performance.append([stage, field_name, seed, f"{old['mean']:.3f}", f"{new['mean']:.3f}",
                                    ci(pair, "mean_placement_difference"), counts(old), counts(new)])
                for label, p in (("original", old), ("direct", new)):
                    arm = route_names[label]
                    up, free = p["upgrade"], p["free_upgrade"]
                    def uptake(k):
                        return f"{free[k]['adoptions']}/{free[k]['opportunities']}"
                    diagnostics.append([stage, field_name, seed, arm, f"{up['ever']}/{p['games']}",
                                        f"{up['by_t9']}/{p['games']}", up["never_eliminated"], up["never_won"],
                                        uptake("decision"), uptake("turn"), uptake("game")])
                    turns = []
                    for t in ("7", "8", "9"):
                        m = p["middle"][t]
                        n = m["end_tier_counts"].get("1", 0)
                        turns.extend([m["reached"], f"{n}/{m['snapshot_count']}"])
                    middle.append([stage, field_name, seed, arm, *turns])
    n = plan["games_per_field_per_policy"]
    return "\n\n".join([
        "# " + tr("Full tavern from the first game", "从第一局就使用完整酒馆"),
        f"[{alt}]({target})",
        tr(f"Each field uses the same {n} full starting lobbies across routes, training seeds and checkpoints. "
           "The original route uses simplified rules for the first 3M effective PPO decisions, then full rules. "
           "The direct route uses full rules throughout. At 3M each route restarts AdamW while keeping its weights. "
           "All training uses the seven native opponents.",
           f"每个考场的两条路线、两颗训练种子和三个检查点使用相同的 {n} 个完整规则起始大厅。"
           "原课程的前 300 万次有效 PPO 决策使用简化酒馆，之后使用完整酒馆。直接路线全程使用完整酒馆。"
           "两条路线都在 300 万处继承权重并重置 AdamW，训练对手都是七席原生脚本。"),
        "## " + tr("Matched final placements", "配对整局名次"),
        tr("6M is the primary comparison. The two earlier checkpoints describe the learning curve. "
           "A negative placement difference favors the direct route. Each interval resamples matched complete lobbies "
           "10,000 times and conditions on the fixed checkpoints and field. Firestone uses 40 validation sources and 336 "
           "visible boards. Counts in the last two columns are first/top-four/eighth, each out of " + str(n) + ".",
           f"600 万是预先指定的主比较，100 万和 300 万用于观察学习曲线。名次差为负表示直接路线更好。"
           f"区间来自同大厅配对重抽样 10,000 次，只适用于这些冻结的检查点和考场。Firestone 桌来自 40 局验证来源、336 份可见阵容。"
           f"末两列分别列出第一／前四／第八局数，每项分母均为 {n}。"),
        md_table([tr("Budget", "累计预算"), tr("Field", "考场"), tr("Seed", "种子"), tr("Curriculum mean", "原均名"),
                  tr("Direct mean", "直接均名"), tr("Direct − curriculum [95% CI]", "直接减原课程 [95% 区间]"),
                  tr("Curriculum counts", "原课程局数"), tr("Direct counts", "直接路线局数")], performance),
        "## " + tr("Native bot reference", "原生脚本参照"),
        md_table([tr("Field", "考场"), tr("Mean", "均名"), tr("First", "第一"), tr("Top four", "前四"),
                  tr("Eighth", "第八")], bot_rates),
        "## " + tr("Voluntary upgrades", "主动升本"),
        tr("Ever and by R9 count a native-accepted Upgrade button press. The subsequent two columns split terminal "
           "outcomes for games with no voluntary upgrade. The free-adoption columns give adopted/eligible decisions, "
           "distinct turns and distinct lobbies. A single free upgrade can remain available for many decisions.",
           "整局升过本和第九回合结束前升过本都按引擎接受的主动升本动作统计。接下来两列把一直没主动升本的大厅拆成被淘汰和夺冠。"
           "免费采纳以实际采纳数除以免费且合法的机会数，分别按决策、不同回合和不同大厅计数。"
           "同一次免费机会可以在连续多个决策中持续可选。"),
        md_table([tr("Budget", "累计预算"), tr("Field", "考场"), tr("Seed", "种子"), tr("Route", "路线"),
                  tr("Ever", "整局升过"), tr("By R9", "至第九回合升过"), tr("Eliminated without", "未升淘汰"),
                  tr("Won without", "未升夺冠"), tr("Free decisions", "免费决策"), tr("Free turns", "免费回合"),
                  tr("Free games", "免费大厅")], diagnostics),
        "## " + tr("Recruit turns 7–9", "第 7–9 回合"),
        tr(f"Reached counts all {n} lobbies that entered this recruitment turn. Tier-one counts use observed end-of-recruit "
           "snapshots as the denominator. The paired JSON files also preserve entry and end tier histograms, warband size, "
           "the distribution of first-upgrade turns, and paired rate intervals.",
           f"到场数以全部 {n} 局为分母，表示进入该回合招募。招募结束时仍在一本的分母为该回合有结束快照的局数。"
           "下方配对明细还包含入场及结束的完整酒馆等级分布、随从数量、首次主动升本的回合分布及配对比例区间。"),
        md_table([tr("Budget", "累计预算"), tr("Field", "考场"), tr("Seed", "种子"), tr("Route", "路线"),
                  *[col for t in ("7", "8", "9") for col in (tr("R" + t + " reached", "T" + t + " 到场"),
                                                               tr("Tier 1 / observed", "一本／已观测"))]], middle),
        " · ".join(["[" + tr("Preregistered exam", "预注册评估") + "](evaluation-protocol.json)",
                    *[f"[{b // 1_000_000}M JSON](evaluation-paired-{b}.json)" for b in data]]) + "\n"
    ])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", type=int, choices=(1_000_000, 3_000_000, 6_000_000), default=6_000_000)
    args = p.parse_args()
    budgets = [b for b in (1_000_000, 3_000_000, 6_000_000) if b <= args.through]
    plan, data = read_data(budgets)
    stem = "EVALUATION" if args.through == 6_000_000 else f"EVALUATION-{args.through}"
    paths = {False: REPORT / (stem + ".md"), True: REPORT / (stem + ".zh-CN.md")}
    for zh, path in paths.items():
        content = render(plan, data, zh, paths)
        if args.through == 6_000_000:
            figure = REPORT / "paired-learning-curve.png"
            if not zh:
                plot_comparisons(plan, data, figure)
            text = "同场名次及第九回合主动升本的配对差" if zh else "Paired placement and upgrade differences"
            content += f"\n![{text}]({figure.name})\n"
        temp = path.with_suffix(".partial")
        temp.write_text(content, encoding="utf8")
        temp.replace(path)
        print(path)


if __name__ == "__main__":
    main()
