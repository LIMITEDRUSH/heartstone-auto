"""Verify committed recruitment pairs and summarize them without running the simulator."""
from collections import Counter
from itertools import product

import test_recruit_plans37 as test


np, report, store = test.np, test.REPORT, test.store
ARMS = test.ARMS
LABEL = {"model": "模型原样", "hold": "留一本保场面", "upgrade_only": "只升本", "grow": "升本并找成长"}
GROUP = {"tempo": "付费升本会挤掉眼前买怪", "growth": "免费升本且有搜索预算"}
ACTION = {"buy": "买", "sell": "卖", "choose": "选择", "play": "打出", "magnetize": "磁力",
          "end": "结束回合", "refresh": "刷新", "freeze": "冻结", "upgrade": "升本", "move": "调整站位",
          "flip": "手牌翻页", "other": "动作"}


def read(path):
    return test.capture.direct.audit.read(path)


def load(seed, protocol, protocol_hash):
    manifest = read(report / f"states-{seed}.json")
    if manifest["protocol_sha256"] != protocol_hash:
        raise ValueError("State manifest protocol mismatch")
    states = manifest["states"]
    result = {}
    for start in range(0, len(states), 3):
        shard = report / "raw" / f"{seed}-{start:03d}.json.gz"
        receipt = read(shard.with_suffix(".receipt.json"))
        ids = [m["state_id"] for m in states[start:start+3]]
        keys = set(product(ids, test.FUTURES, ARMS))
        expected = dict(protocol_sha256=protocol_hash, policy_sha256=protocol["policy_sha256"][str(seed)],
                        state_ids=ids, rows=len(keys), sha256=store.FINGERPRINT(shard))
        if receipt != expected:
            raise ValueError(f"Receipt failed for {shard}")
        rows = test.capture.read_gz(shard)
        indexed = {(r["state_id"], r["future"], r["arm"]): r for r in rows}
        if set(indexed) != keys or len(rows) != len(keys):
            raise ValueError("Incomplete or duplicated branch keys")
        result.update(indexed)
    for m, future in product(states, test.FUTURES):
        pair = [result[m["state_id"], future, arm] for arm in ARMS]
        if (len({r["restore_sha256"] for r in pair}) != 1
                or not all(1 <= r["placement"] <= 8 for r in pair)
                or any(not r["reached"] or r["reached"][0] != m["root"]["turn"] for r in pair)):
            raise ValueError("Invalid paired native results")
        preferred, hold, upgraded, grow = pair
        if not hold["overrides"] and hold["suffix_sha256"] != preferred["suffix_sha256"]:
            raise ValueError("Hold without overrides changed the trajectory")
        if not any(r["step"] > 0 for r in grow["overrides"]) and grow["suffix_sha256"] != upgraded["suffix_sha256"]:
            raise ValueError("Growth without subsequent overrides changed the trajectory")
        if future == 0 and (preferred["restore_sha256"] != m["state_sha256"]
                or manifest["sources"][m["hall"]]["placement"] != preferred["placement"]):
            raise ValueError("Original model continuation did not reproduce source")
    return manifest, result


def interval(group):
    values = np.asarray(group, dtype=float)
    draws = np.random.default_rng(179).integers(0, len(values), (10_000, len(values)))
    ci = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return dict(mean=float(values.mean()), ci95=ci.tolist(), halls=len(values))


def retained(row):
    bought = {o["card"] for o in row["growth_opportunities"] if o["bought"]}
    events = [e for t in row["trace"]["turns"].values() for e in t["events"]]
    acquired = {e["eid"]: e["card"] for e in events if e["kind"] == "buy" and e["card"] in bought
                and e["eid"] is not None}
    return sorted({e["card"] for e in events if e["kind"] == "play" and e["retained_at_window_end"]
                   and acquired.get(e["eid"]) == e["card"]})


def action_kind(action):
    if action["kind"] == "other" and action["index"] >= test.L.A_MOVE:
        return "flip" if action["index"] == test.L.A_MOVE else "move"
    return action["kind"]


def group_summary(states, rows):
    def arm_values(fn, arm, futures=test.FUTURES):
        return np.array([[fn(m, rows[m["state_id"], f, arm]) for f in futures] for m in states])

    def place(m, row):
        return row["placement"]

    def reached(m, row, lag):
        return m["root"]["turn"] + lag in row["reached"]

    arms = {}
    for arm in ARMS:
        records = [(m, rows[m["state_id"], f, arm]) for m, f in product(states, test.FUTURES)]
        ranks = arm_values(place, arm)
        next_combat = [r["combats"].get(str(m["root"]["turn"])) for m, r in records]
        next_combat = [c for c in next_combat if c is not None and not c["truncated"]]
        first_override = Counter(
            (action_kind(event["policy"]), action_kind(event["plan"]))
            for _, r in records
            if (event := next((e for e in r["overrides"] if e["step"] > 0), None)) is not None)
        arms[arm] = dict(continuations=len(records), mean=float(ranks.mean()), first=int((ranks == 1).sum()),
                         top4=int((ranks <= 4).sum()), eighth=int((ranks == 8).sum()),
                         next_recruit=sum(reached(m, row, 1) for m, row in records),
                         second_next_recruit=sum(reached(m, row, 2) for m, row in records),
                         observed_first_fights=dict(Counter(c["outcome"] for c in next_combat)),
                         first_fights_observed=len(next_combat),
                         observed_growth_shop=sum(bool(r["growth_opportunities"]) for _, r in records),
                         buys_eligible_growth=sum(any(o["bought"] for o in r["growth_opportunities"]) for _, r in records),
                         bought_played_and_retained=sum(bool(retained(r)) for _, r in records),
                         first_post_root_override=[dict(model=k[0], plan=k[1], count=v)
                                                   for k, v in first_override.most_common()])
    contrasts = {}
    for comparison, a, b in (("grow_minus_hold","grow","hold"), ("up_minus_model","upgrade_only","model"),
                             ("grow_minus_up","grow","upgrade_only"), ("hold_minus_model","hold","model")):
        delta = arm_values(place, a) - arm_values(place, b)
        values = {"place": interval(delta.mean(axis=1)), "place_reseeded": interval(delta[:, 1:].mean(axis=1))}
        for lag in (1, 2):
            func = lambda m, r: reached(m, r, lag)
            change = arm_values(func, a).astype(int) - arm_values(func, b).astype(int)
            values[f"reach_{lag}"] = interval(change.mean(axis=1))
        contrasts[comparison] = values
    return dict(halls=len(states), arms=arms, contrasts=contrasts)


def case_choice(group, states, rows):
    def rank(m):
        values = {arm: np.array([rows[m["state_id"], f, arm]["placement"] for f in test.FUTURES]) for arm in ARMS}
        if group == "tempo":
            d = values["grow"] - values["hold"]
            return (int((d > 0).sum()), d.mean(), (values["upgrade_only"]-values["model"]).mean())
        d = np.minimum(values["model"]-values["grow"], values["upgrade_only"]-values["grow"])
        natural = rows[m["state_id"], 0, "grow"]
        return (bool(retained(natural)), int((d > 0).sum()), d.mean())
    return sorted(states, key=rank, reverse=True)[0]


def case_stats(m, rows):
    original = {a: rows[m["state_id"], 0, a] for a in ARMS}
    return dict(state=m, placements={a: [rows[m["state_id"], f, a]["placement"] for f in test.FUTURES] for a in ARMS},
                source_turn_combats={a: r["combats"] for a, r in original.items()},
                original_growth_retained={a: retained(r) for a, r in original.items()},
                first_original_growth_override=next((x for x in original["grow"]["overrides"] if x["step"] > 0), None),
                first_original_hold_override=next(iter(original["hold"]["overrides"]), None),
                first_model_growth_opportunity=next(iter(original["upgrade_only"]["growth_opportunities"]), None),
                original_ordinary_events={a: {t: [e for e in r["trace"]["turns"][t]["events"]]
                                              for t in r["trace"]["turns"]} for a,r in original.items()})


def display_action(action, titles):
    kind = action_kind(action)
    stem = ACTION.get(kind, kind)
    if action["card"]:
        return f"{stem}「{titles.get(action['card'], action['card'])}」"
    return stem if kind != "other" else f"动作 {action['index']}"


def formatted(value):
    lo, hi = value["ci95"]
    return f"{value['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def low_health_section(data):
    lines = ["", "## 晚期低血量复测", "",
             "补测来自新大厅。选样要求第 8–11 回合、血甲合计 1–20、有合法升本机会，"
             "并能执行一个可见的买怪、换下较弱随从或把手牌随从打上空场位的动作。每局面使用三组配对未来。",
             "", "| 权重 | 大厅数 | 模型原样均名 | 留一本均名 | 只升本均名 | 升本找成长均名 | "
             "下一回合到达，原样 / 留本 / 只升 / 找成长 |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for seed, payload in data.items():
        result = payload["results"]
        means = " | ".join(f"{result['arms'][a]['mean']:.3f}" for a in ARMS)
        survival = " / ".join(str(result["arms"][a]["next_recruit"]) for a in ARMS)
        total = result["arms"]["model"]["continuations"]
        lines.append(f"| {seed} | {result['halls']} | {means} | {survival}（各 {total}） |")
    lines += ["", "[低血量协议](late-survival/protocol.json) · [完整配对统计与逐卡案例](late-survival/summary.json) "
              "· [低血量逐局原始分支](late-survival/raw/)"]
    return lines


def first_action_section(data, titles):
    lines = ["", "## 单动作复跑", "",
             "各选一个上表中按结果挑选的成长案例。先从同一局面升本，随后只替换原成长方案首次改动的动作，"
             "剩余操作全交回模型。沿用同一组四种未来，结果用于定位该案例中的动作。",
             "", "| 权重与局面 | 改动的动作 | 只升本 | 只改这一步 | 完整成长打法 |",
             "|---|---|---|---|---|"]
    for seed, payload in data["policies"].items():
        actions = list(dict.fromkeys(
            f"{display_action(t['policy'], titles)} → {display_action(t['plan'], titles)}"
            for t in payload["targets"] if t))
        scores = " | ".join(" / ".join(map(str, payload[key])) for key in
                            ("upgrade_only", "first_change_only", "complete_growth_plan"))
        lines.append(f"| {seed} · {payload['state_id']} | {'、'.join(actions)} | {scores} |")
    lines += ["", "[单动作复跑逐局与核验](single-action-probe.json)"]
    return lines


def render(summary, titles):
    lines = [
        "# 酒馆战棋 37.2 运营分叉",
        "",
        "使用原课程的 19001、29003 两颗冻结权重。每颗累计 600 万次有效 PPO 决策，"
        "包括简化规则 300 万及完整规则 300 万。实验只运行推理。七席取自既有的 40 源局 Firestone 验证库。",
        "",
        "选样只使用分叉前玩家可见的状态。付费组要求升级至少花 2 金并挤掉一张当前可买的即战力随从。"
        "免费组要求至少 24 点血甲、场面至少四只、至少四金且可刷新。免费组能搜索成长组件，"
        "实际是否遇到取决于商店。两种主要打法在当前回合和下一回合执行：留一本保场面，或升二本后主动找可用的成长牌。"
        "另记录模型原样与只点升本的参照。全部分支之后打到终局。",
        "",
        "四组后续随机性包含原始流和三组重设流。每个局面内四种打法共享同一起始状态和同一组后续随机性。"
        "名次越小越好。区间按原始模拟大厅配对重抽一万次。估计限于固定模型、选样规则与录像库。",
        "",
        "## 名次与生存",
        "",
        "| 权重 | 局面 | 大厅数 | 模型原样 | 留一本 | 只升本 | 升本找成长 | 升本找成长减留一本 [95%] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, data in summary["seeds"].items():
        for group, info in data["groups"].items():
            means = " | ".join(f"{info['arms'][a]['mean']:.3f}" for a in ARMS)
            difference = formatted(info["contrasts"]["grow_minus_hold"]["place"])
            lines.append(f"| {seed} | {GROUP[group]} | {info['halls']} | {means} | {difference} |")
    lines += ["", "每行差值按列出的顺序相减。只用重设随机性的结果及各比较的生存区间见统计 JSON。",
              "", "| 权重 | 局面 | 只升本减模型 | 升本找成长减只升本 | 留一本减模型 |",
              "|---|---|---:|---:|---:|"]
    for seed, data in summary["seeds"].items():
        for group, info in data["groups"].items():
            entries = " | ".join(formatted(info["contrasts"][ref]["place"]) for ref in
                                 ("up_minus_model", "grow_minus_up", "hold_minus_model"))
            lines.append(f"| {seed} | {GROUP[group]} | {entries} |")
    lines += ["", "| 权重 | 局面 | 打法 | 第一/前四/第八 | 到达下一回合 / 再下一回合 | 首战胜/平/负 | "
              "遇到匹配成长牌 / 买入 / 打出并留场 |",
              "|---|---|---|---|---|---|---|"]
    for seed, data in summary["seeds"].items():
        for group, info in data["groups"].items():
            for arm, a in info["arms"].items():
                fights = "/".join(str(a["observed_first_fights"].get(k,0)) for k in ("win","tie","loss"))
                lines.append(f"| {seed} | {GROUP[group]} | {LABEL[arm]} | {a['first']}/{a['top4']}/{a['eighth']} | "
                             f"{a['next_recruit']}/{a['second_next_recruit']}（共 {a['continuations']}） | {fights} | "
                             f"{a['observed_growth_shop']}/{a['buys_eligible_growth']}/{a['bought_played_and_retained']} |")
    lines += ["", "首战只计能从原生记录读回的结果，未读回的分支仍计入终局和到达率。成长牌留场按相同随从实体追踪，"
              "三连、磁力和变形可改变实体。匹配成长牌使用协议中列出的人工卡牌规则，匹配只代表场上有可配合的条件。"
              "各组的多个未来属于同一个局面，不能按多局独立样本理解。",
              "", "## 代表局面",
              "", "以下案例按结果挑选，用于解释动作轨迹。表中的置信区间涵盖每组预先选定的所有局面。"]
    for seed, data in summary["seeds"].items():
        for group, case in data["cases"].items():
            m = case["state"]
            root = m["root"]
            lines += ["", f"### {seed} · {GROUP[group]} · {m['state_id']}", "",
                      f"第 {root['turn']} 回合，{root['health']} 血、{root['armor']} 甲、{root['gold']} 金，"
                      f"场上 {root['board_size']} 只、总攻血 {root['total_atk_hp']}，升本费用 {root['upgrade_price']}。"]
            if m["tempo_offer"]:
                card = m["tempo_offer"]["id"]
                lines.append(f"当前可选的即战力牌是「{titles.get(card, card)}」。")
            lines.append("四组配对名次为 " + "。".join(
                f"{LABEL[arm]} {' / '.join(map(str, case['placements'][arm]))}" for arm in ARMS) + "。")
            for key, label in (("first_original_hold_override","留本方案"), ("first_original_growth_override","升本方案")):
                if event := case[key]:
                    a, b = display_action(event["policy"], titles), display_action(event["plan"], titles)
                    lines.append(f"原始随机流中，{label}在第 {event['turn']} 回合、{event['gold']} 金时，将**{a}**改为**{b}**。")
            if missed := case["first_model_growth_opportunity"]:
                a = display_action(missed["policy"], titles)
                name = titles.get(missed["card"], missed["card"])
                suffix = "随后行为见逐局轨迹。" if not missed["bought"] else "模型当步买入。"
                lines.append(f"只升本分支的首个记录机会为第 {missed['turn']} 回合的「{name}」，模型当步选择**{a}**。{suffix}")
            active = case["original_growth_retained"]["grow"]
            if active:
                names = "、".join(f"「{titles.get(c,c)}」" for c in active)
                lines.append(f"原始随机流的成长路线买下、打出并留下了{names}。")
    if "low_health_supplement" in summary:
        lines.extend(low_health_section(summary["low_health_supplement"]))
    if "single_action_probe" in summary:
        lines.extend(first_action_section(summary["single_action_probe"], titles))
    lines += ["", "## 复核",
              "", "[实验协议](protocol.json) · [汇总和完整案例数据](summary.json) · [逐局原始分支和校验凭据](raw/)",
              "", "使用已有的 37.2 Python 环境运行 `scripts/test_recruit_plans37.py`，再运行 "
              "`scripts/test_recruit_survival37.py` 及其 `--report` 模式、"
              "`scripts/probe_first_recruit_change37.py` 和 `scripts/report_recruit_plans37.py`。"
              "汇总复核每个原始分片的哈希、配对根状态，以及模型原轨迹和原始随机流终局的一致性。"]
    return "\n".join(lines) + "\n"


def main():
    protocol_path = report / "protocol.json"
    protocol = read(protocol_path)
    protocol_hash = store.FINGERPRINT(protocol_path)
    engine = test.capture.direct.run.exam.full_environment()
    titles = {c["id"]: c["name"] for c in test.orjson.loads(engine.catalog_json())}
    output = dict(protocol_sha256=protocol_hash, seeds={}, completed_branches=0)
    for seed in test.capture.MODELS:
        manifest, rows = load(seed, protocol, protocol_hash)
        info = {"groups": {}, "cases": {}, "eligible_halls": manifest["eligible_halls"], "checked_branches":len(rows)}
        for group in test.STRATA:
            states = [m for m in manifest["states"] if m["stratum"] == group]
            if len({s["hall"] for s in states}) != len(states):
                raise ValueError("Independent hall nesting failed")
            info["groups"][group] = group_summary(states, rows)
            info["cases"][group] = case_stats(case_choice(group, states, rows), rows)
        output["seeds"][str(seed)] = info
        output["completed_branches"] += len(rows)
    supplement = report / "late-survival" / "summary.json"
    if supplement.exists():
        output["low_health_supplement"] = read(supplement)
        output["supplement_branches"] = sum(a["continuations"] for seed in output["low_health_supplement"].values()
                                             for a in seed["results"]["arms"].values())
    probe = report / "single-action-probe.json"
    if probe.exists():
        output["single_action_probe"] = read(probe)
        if output["single_action_probe"]["protocol_sha256"] != protocol_hash:
            raise ValueError("Single-action probe protocol mismatch")
    store.save_json(report / "summary.json", output)
    (report / "RESULTS.zh-CN.md").write_text(render(output,titles), encoding="utf-8")
    print(f"Verified and summarized {output['completed_branches']} paired branches.")


if __name__ == "__main__":
    main()
