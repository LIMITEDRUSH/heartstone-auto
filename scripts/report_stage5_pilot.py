"""Render the frozen two-field pilot results after both CPU verifications have completed."""
from pathlib import Path
import json


REPORT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/stage5-pilot"


def load(name):
    return json.loads((REPORT / name).read_bytes())


def interval(row):
    lo,hi = row["ci95"]
    return f"{row['mean_placement_difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def number(value):
    return "—" if value is None else f"{value:g}"


def turn_cells(middle):
    reached, snapshots, growth, tier = [], [], [], []
    for turn in ("7","8","9"):
        event = middle[turn]
        reached.append(str(event["reached"]))
        snapshots.append(str(event["snapshot_count"]))
        growth.append(number(event["median"].get("total_atk_hp")))
        tier.append(number(event["median"].get("tier")))
    return [" / ".join(values) for values in (reached,snapshots,tier,growth)]


def draw_comparisons():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = load("evaluation-results.json")["fields"]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9.6, 3.5))
    colors = {"19001":"#155a78", "29003":"#a34825"}
    for ax, field, title in zip(axes, ("validation","script"),("Firestone validation","Native scripts")):
        ax.axvline(0, color="#535b60", linewidth=1)
        for i,(ref, seed) in enumerate((("A","19001"),("A","29003"),("B","19001"),("B","29003"))):
            comparison = fields[field]["paired"][f"{seed}-C_minus_{seed}-{ref}"]
            mean = comparison["mean_placement_difference"]
            lo,hi = comparison["ci95"]
            ax.errorbar(mean, 3-i, xerr=[[mean-lo],[hi-mean]], fmt="o", color=colors[seed],
                        markersize=6, linewidth=2, capsize=4)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title)
        ax.set_ylim(-.55,3.55)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([3,2,1,0], ["C − A   19001", "C − A   29003", "C − B   19001", "C − B   29003"])
    fig.supxlabel("Paired mean placement difference (negative favors C)", fontsize=10)
    fig.suptitle("300k decisions per branch  ·  95% paired intervals", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORT / "paired-placement.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render():
    evaluated = load("evaluation-results.json")
    verified = load("paired-verification.json")
    train = load("training-verification.json")
    if train["ppo_decisions"] != 1_800_000 or verified["scored_games"] != 2304:
        raise ValueError("Inconsistent training or evaluation totals")
    text = [
        "# Stage 5 pilot results",
        "",
        "[<kbd>简体中文</kbd>](#简体中文)",
        "",
        "Each of six policies received 300,000 effective PPO decisions. Two independent parent policies each produced three descendants under different opponent conditions. The primary field draws from the 40-game Firestone validation partition. The secondary field uses native scripts. Every policy shares 128 starting lobbies with its controls in each field. Intervals condition on the chosen checkpoints and fields. [Evaluation protocol](evaluation-protocol.json) · [Paired verification](paired-verification.json)",
        "",
        "## 简体中文", "",
        "A 对战内置脚本，B 使用 47 局旧录像训练库，C 使用包含新增录像的 232 局训练库。各支从对应种子的阶段 2 权重开始，使用同一争第一的终局奖励并独立初始化 AdamW。表中均名越小越好。每桌每种策略均为 128 局，第一、前四、第八为局数。T7/T8/T9 的到达数、招募结束快照数与中位数依次对应第 7、8、9 回合。阵容总攻血为己方场上随从攻击力与生命值之和。",
        "", "![两颗种子在录像与脚本两桌的配对均名差及 95% 区间](paired-placement.png)",
        "",
        "### 训练", "",
        "| 种子 | 分支 | 采集决策 | 有效 PPO 决策 | 完整训练局 | AdamW 步数 | 平均 KL | 裁剪比例 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label,arm in train["branches"].items():
        seed, name = label.split("-")
        m = arm["ppo_step_means"]
        text.append(f"| {seed} | {name} | {arm['collected']:,} | {arm['used']:,} | {arm['games']:,} | {arm['updates']} | {m['kl']:.5f} | {m['clipfrac']:.2%} |")
    text += ["", "每次完整采样后计算优势，再抽取有效 PPO 决策。KL 与裁剪比例按实际完成的优化小批次汇总。各分支记录的有效预算独立于父模型的 300 万。[检查点、训练曲线与完整对账](training-verification.json)"]
    for field, name in (("validation","真人录像验证桌"),("script","内置脚本桌")):
        data = evaluated["fields"][field]
        text += ["",f"### {name}","",
            "| 策略 | 均名 | 第一 | 前四 | 第八 | 到达 T7/8/9 | 快照 T7/8/9 | 酒馆等级中位数 | 总攻血中位数 |",
            "|---|---:|---:|---:|---:|---|---|---|---|"]
        for label,p in data["policies"].items():
            text.append("| " + " | ".join([label, f"{p['mean']:.3f}", str(p["first"]), str(p["top4"]), str(p["eighth"]),
                                            *turn_cells(p["middle"])]) + " |")
        text += ["","同种子在相同大厅的平均名次差及配对 95% 区间。负值有利于前一项。","",
                 "| 种子 | C 减 A | C 减 B | A 减父模型 | B 减父模型 | C 减父模型 |",
                 "|---:|---|---|---|---|---|"]
        for seed in ("19001","29003"):
            diffs = [interval(data["paired"][f"{seed}-{arm}_minus_{seed}-{ref}"]) for arm,ref in
                     (("C","A"),("C","B"),("A","parent"),("B","parent"),("C","parent"))]
            text.append("| " + " | ".join([seed,*diffs]) + " |")
    text += ["","每颗权重在固定的对局库中复测。配对区间按整个模拟大厅重抽；训练种子只有两颗，样本也来自同一回放来源。局数和对手库限制了对真人天梯或其他训练种子效果的外推。两桌逐局记录、分项差值和比例的区间可以单独复算。[原始配对结果](evaluation-results.json) · [逐局文件](evaluation-games/)"]
    return "\n".join(text)+"\n"


if __name__ == "__main__":
    path = REPORT / "RESULTS.md"
    data = render().encode("utf-8")
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Previously rendered results differ")
    if not path.exists():
        path.write_bytes(data)
    draw_comparisons()
