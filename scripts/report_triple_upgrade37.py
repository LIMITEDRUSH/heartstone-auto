"""Recount the terminal results and estimate paired factorial effects by source lobby."""
from collections import Counter
from itertools import product
from pathlib import Path

import evaluate_triple_upgrade37 as study
import test_upgrade_routes37 as routes


np, c = routes.np, routes.c
OUT, ARMS = study.OUT, tuple(study.ARMS)
# Coefficients apply to -placement, so positive effects mean better finishes.
EFFECTS = {
    "三连平均收益": (-0.5, 0.5, -0.5, 0.5),
    "本回合升本平均收益": (-0.5, -0.5, 0.5, 0.5),
    "额外配合收益": (1, -1, -1, 1),
    "延后升本时的三连收益": (-1, 1, 0, 0),
    "同回合升本时的三连收益": (0, 0, -1, 1),
    "放弃三连时的升本收益": (-1, 0, 1, 0),
    "买下三连时的升本收益": (0, -1, 0, 1),
    "两项一起做相对两项暂缓": (-1, 0, 0, 1),
}
ARM_LABELS = {"neither": "放弃三连，延后升本", "triple": "买下三连，延后升本",
              "upgrade": "放弃三连，本回合升本", "both": "买下三连，本回合升本"}


def audited_phase(phase, spec, digest, seen):
    roots, rows = [], []
    directory = OUT / phase
    for seed in routes.MODELS:
        manifest = routes.read(directory / f"roots-{seed}.json")
        items = manifest["items"]
        all_halls = set(manifest["all_native_seeds"])
        selected = {m["native_seed"] for m in items}
        if (manifest["protocol_sha256"] != digest
                or manifest["state_archive"] != routes.store.FINGERPRINT(directory / f"states-{seed}.json.gz")
                or Counter(m["group"] for m in items) != {g: spec["quota"] for g in study.STRATA}
                or seen & all_halls or len(selected) != len(items) or not selected <= all_halls):
            raise ValueError("Invalid or overlapping root archive")
        seen.update(all_halls)
        roots.extend(items)
        for offset in range(0, len(items), 2):
            ids = [m["id"] for m in items[offset:offset+2]]
            path = directory / "raw" / f"{seed}-{offset:02d}.json.gz"
            keys = set(product(ids, spec["futures"], ARMS))
            expected = dict(protocol_sha256=digest, phase=phase, seed=seed, rows=len(keys),
                            roots=ids, sha256=routes.store.FINGERPRINT(path))
            shard = c.read_gz(path)
            if routes.read(path.with_suffix(".receipt.json")) != expected or set(routes.index_pairs(shard)) != keys:
                raise ValueError(f"Missing paired outcome or invalid hash in {path}")
            for row in shard:
                buy, up = study.ARMS[row["arm"]]
                if (not 1 <= row["placement"] <= 8 or row["illegal"] or row["rejected"]
                        or (row["forced_buy"], row["forced_upgrade"]) != (buy, up)
                        or row["bought_golden_verified"] != buy):
                    raise ValueError("Invalid placement or treatment delivery")
            rows.extend(shard)
    if len({r["root_sha"] for r in rows}) != len(roots)*len(spec["futures"]):
        raise ValueError("A snapshot was reused across two distinct streams or lobbies")
    return roots, rows


def summarize(roots, rows, futures):
    index = routes.index_pairs(rows)
    ranks = np.array([[[index[m["id"], f, a]["placement"] for a in ARMS] for f in futures] for m in roots])
    coefficients = np.array(list(EFFECTS.values()))
    root_effects = -ranks.mean(axis=1) @ coefficients.T
    strata = {(seed, group): np.array([i for i, m in enumerate(roots) if (m["seed"], m["group"]) == (seed, group)])
              for seed, group in product(routes.MODELS, study.STRATA)}
    rng = np.random.default_rng(1037)

    def estimate(groups):
        draws = [root_effects[ids[rng.integers(0, len(ids), (10_000, len(ids)))]].mean(axis=1) for ids in groups]
        distribution = np.mean(draws, axis=0)
        mean = np.mean([root_effects[ids].mean(axis=0) for ids in groups], axis=0)
        ci = np.quantile(distribution, [0.025, 0.975], axis=0)
        return {name: dict(mean=float(mean[i]), ci95=ci[:, i].tolist()) for i, name in enumerate(EFFECTS)}

    by_arm = {}
    for i, arm in enumerate(ARMS):
        sample = [(m, index[m["id"], f, arm]) for m, f in product(roots, futures)]
        end = Counter(r["root_end"]["tier"] for _, r in sample if r["root_end"] is not None)
        fights = [b for m, r in sample if (b := r["combats"].get(str(m["root"]["turn"]))) and not b["truncated"]]
        casts = Counter(cast["tier"] for m, r in sample for cast in r["reward_casts"] if cast["turn"] == m["root"]["turn"])
        places = ranks[:, :, i].ravel()
        by_arm[arm] = dict(n=len(sample), mean=float(places.mean()), first=int(sum(places==1)),
                           top4=int(sum(places<=4)), eighth=int(sum(places==8)), root_end_tiers=dict(end),
                           root_reward_cast_tiers=dict(casts), golden_verified=sum(r["bought_golden_verified"] for _, r in sample),
                           first_fights=len(fights), first_fight_damage=float(np.mean(
                               [b["damage"] if b["outcome"]=="loss" else 0 for b in fights])) if fights else None)
    return dict(
        roots=len(roots), futures_per_root=len(futures), completed=len(rows), arms=by_arm,
        effects=estimate(list(strata.values())),
        by_seed={str(s): estimate([v for (seed, _), v in strata.items() if seed==s]) for s in routes.MODELS},
        by_price={p: estimate([v for (_, group), v in strata.items() if group==p]) for p in study.STRATA},
        by_root=[dict(id=m["id"], title=m["title"], turn=m["root"]["turn"], price=m["upgrade_price"],
                      mean_ranks=dict(zip(ARMS, ranks[i].mean(axis=0).tolist(), strict=True)),
                      effects=dict(zip(EFFECTS, root_effects[i].tolist(), strict=True)))
                 for i, m in enumerate(roots)],
    )


def effect_text(value):
    low, high = value["ci95"]
    return f"{value['mean']:+.3f}［{low:+.3f}, {high:+.3f}］"


def write_report(pilot, confirm):
    lines = [
        "# 三连与升本的四组配对续局", "",
        f"使用固定 37.2 模拟器与两颗 600 万次权重。先用 {pilot['roots']} 个局面和每局面 "
        f"{pilot['futures_per_root']} 组未来试跑，再用 {confirm['roots']} 个独立训练侧大厅、"
        f"每大厅 {confirm['futures_per_root']} 组新随机流复核，共 {confirm['completed']:,} 条正式续局。", "",
        "每个起点都可购买指定第三张牌并承担升本成本。升本组先升本，三连组买下同一张牌。"
        "延后升本和放弃购买只限制起点回合，后续出招使用同一套可见信息助手，五回合后恢复原模型。"
        "所有指定购买都核对了原生金色随从，逐局验证了合法动作与终局。", "",
        "## 四组终局", "", "| 招募组合 | 续局 | 均名 | 第一 / 前四 / 第八 | 首战平均掉血（可观察场次） |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, val in confirm["arms"].items():
        lines.append(f"| {ARM_LABELS[arm]} | {val['n']} | {val['mean']:.3f} | "
                     f"{val['first']} / {val['top4']} / {val['eighth']} | "
                     f"{val['first_fight_damage']:.2f}（{val['first_fights']}） |")
    lines += [
        "", "## 配对效应", "",
        "正值表示均名改善。额外配合收益等于同回合升本时的三连收益减去延后升本时的三连收益。"
        "各随机流的结果先按原始大厅求均值，再按训练种子和免费／付费场景分层重抽大厅。"
        "所列区间为逐项 95% 区间，适用范围为这两颗权重和这个训练录像池。", "",
        "| 效应 | 全部复核大厅 | 19001 | 29003 |", "|---|---:|---:|---:|",
    ]
    for name in EFFECTS:
        lines.append(f"| {name} | {effect_text(confirm['effects'][name])} | "
                     f"{effect_text(confirm['by_seed']['19001'][name])} | "
                     f"{effect_text(confirm['by_seed']['29003'][name])} |")
    lines += ["", "| 升本费用 | 三连平均收益 | 本回合升本平均收益 | 额外配合收益 |", "|---|---:|---:|---:|"]
    for key, label in (("free", "免费"), ("paid", "付费")):
        v = confirm["by_price"][key]
        lines.append("| " + " | ".join([label, *(effect_text(v[name]) for name in list(EFFECTS)[:3])]) + " |")
    counts = Counter((m["price"], m["turn"]) for m in confirm["by_root"])
    distribution = "；".join(f"{price} 金、第 {turn} 回合 {n} 个" for (price, turn), n in sorted(counts.items()))
    lines += ["", f"正式复核中，升本费用与回合组合为 {distribution}。"
              "免费和付费分层估计同时反映不同回合与局面，费用本身未作独立干预。"
              "首战掉血按能从原生记录读取且未截断的战斗计算。",
              "", "本轮只用训练分区的 185 个 Firestone 对手源局。第六步仍待用户确认。", "",
              "[锁定协议](protocol.json) · [试跑与正式统计](summary.json) · [正式逐局记录](confirm/raw/)"]
    (OUT / "RESULTS.zh-CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    path = OUT / "protocol.json"
    protocol = routes.read(path)
    digest = routes.store.FINGERPRINT(path)
    seen, results = set(), {}
    for phase in study.PHASES:
        spec = protocol["phases"][phase]
        roots, rows = audited_phase(phase, spec, digest, seen)
        results[phase] = summarize(roots, rows, spec["futures"])
    routes.store.freeze(OUT / "summary.json", dict(
        protocol_sha256=digest, report_sha256=routes.store.FINGERPRINT(Path(__file__)), **results,
    ))
    write_report(results["pilot"], results["confirm"])
    print({p: {name: result["effects"][name] for name in list(EFFECTS)[:3]}
           for p, result in results.items()}, flush=True)


if __name__ == "__main__":
    main()
