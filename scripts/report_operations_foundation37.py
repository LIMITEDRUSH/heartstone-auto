"""Audit the operations banks and show the two frozen policy baselines."""
import argparse
from collections import Counter
from itertools import product

import build_operations_foundation37 as b
from report_recruit_plans37 import display_action, interval


FAMILY_NAMES = {
    "tempo":"一本保场面",
    "transition":"一本可转型",
    "engine2":"二本接成长",
    "engine3":"三本接成长",
    "engine4":"四本接成长",
}
PLAN = {"model":"模型原样","tempo":"即战力","growth":"成长"}


def shard_rows(kind, seed, manifest, digest, spec):
    combined = []
    for start in range(0,len(manifest["items"]),b.BLOCK):
        raw = b.OUT/"raw"/f"{kind}-{seed}-{start:03d}.json.gz"
        record = b.read(raw.with_suffix(".receipt.json"))
        chunk = b.c.read_gz(raw)
        expected=dict(protocol_sha256=digest, archive_sha256=manifest["archive_sha256"],
                      weight_sha256=spec["weights"][str(seed)],
                      items=[i["id"] for i in manifest["items"][start:start+b.BLOCK]],
                      rows=len(chunk), sha256=b.store.FINGERPRINT(raw))
        if expected != record or any(x["id"] not in record["items"] or x["illegal"] or x["rejected"]
                                     or not 1 <= x["placement"] <= 8 for x in chunk):
            raise ValueError(f"Invalid row or receipt: {raw}")
        combined.extend(chunk)
    return combined


def audit_warmstart(manifest, seed, digest, spec):
    seen, counts = {}, Counter()
    items = {m["id"]:m for m in manifest["items"]}
    duplicates = {next(m["id"] for m in manifest["items"] if m["family"]==group) for group in b.FAMILIES}
    rows = shard_rows("warmstart",seed,manifest,digest,spec)
    for x in rows:
        meta = items[x["id"]]
        if x["future"] or x["plan"] != "model" or x["root_sha256"] != meta["state_sha256"] or not x["actions"]:
            raise ValueError("Warm-start did not originate from the stored native state")
        if x["turns"][0] != meta["root"]["turn"] or x["turns"] != sorted(set(x["turns"])):
            raise ValueError("Warm-start turn continuity failed")
        counts[x["id"]] += 1
        if x["id"] in seen and x != seen[x["id"]]:
            raise ValueError("Deterministic warm-start repeat does not match")
        seen[x["id"]] = x
    if dict(counts) != {k:1+(k in duplicates) for k in items}:
        raise ValueError("Missing or unexpected warm-start validations")
    return dict(restored=len(seen), deterministic_duplicates=len(duplicates), completed=len(rows),
                decisions=sum(r["actions"] for r in seen.values()),
                rank_counts=dict(Counter(r["placement"] for r in seen.values())),
                examples={k:dict(placement=r["placement"],actions=r["actions"],first_turn=r["turns"][0],
                                 root_action=r["root_policy"]["actual"]) for k,r in seen.items()})


def audit_exam(manifest, archive, seed, digest, spec):
    items = {i["id"]:i for i in manifest["items"]}
    raw = shard_rows("exam",seed,manifest,digest,spec)
    got = {(r["id"],r["future"],r["plan"]):r for r in raw}
    if set(got) != set(product(items,b.FUTURES,b.ARMS)) or len(got) != len(raw):
        raise ValueError("Exam slate is incomplete or has duplicate rows")
    compiled = {}
    for identity, item in items.items():
        target = target_entity(item,archive[identity])
        by_arm={a:[got[identity,f,a] for f in b.FUTURES] for a in b.ARMS}
        root_metadata = []
        for f in b.FUTURES:
            arms = [by_arm[a][f] for a in b.ARMS]
            hashes = {x["root_sha256"] for x in arms}
            if len(hashes) != 1 or (not f and hashes != {item["state_sha256"]}):
                raise ValueError("The paired plans do not share a root state")
            for a,x in zip(b.ARMS,arms,strict=True):
                expected = x["root_policy"]["actual"] if a=="model" else item[f"{a}_plan"]
                if x["key_actions"][0]["selected"] != expected or x["turns"][0] != item["root"]["turn"]:
                    raise ValueError("Reference did not execute its declared first action")
            root_metadata.extend(x["root_policy"] for x in arms)
        if any(x != root_metadata[0] for x in root_metadata):
            raise ValueError("Model first move changed across identical visible states")
        compiled[identity]=dict(root_policy=root_metadata[0],
            plans={a:[x["placement"] for x in by_arm[a]] for a in b.ARMS},
            reached_next={a:sum(item["root"]["turn"]+1 in x["turns"] for x in by_arm[a]) for a in b.ARMS},
            first_combat={a:dict(Counter(v["outcome"] for x in by_arm[a] if
                (v := x["combats"].get(str(item["root"]["turn"]))) and not v["truncated"])) for a in b.ARMS},
            target_development={a:dict(
                bought=sum(target_event(x,target,"buy") for x in by_arm[a]),
                played=sum(target_event(x,target,"play") for x in by_arm[a]),
                retained=sum(target_retained(x,target) for x in by_arm[a])) for a in b.ARMS})
    return compiled


def target_entity(meta, saved):
    target = meta["growth_target"]
    if target is None:
        return None
    index = target["action"]
    zone = target["source"]
    start, stride = (b.L.A_BUY,1) if zone=="shop" else (b.L.A_PLAY,b.L.N_POS)
    card = b.recruit._native_minion(saved["native"]["game"]["players"][0],zone,(index-start)//stride)
    if card is None:
        raise ValueError("The declared growth target is missing from the native root")
    return int(card["eid"])


def target_event(row, target, kind):
    return target is not None and any(e["eid"] == target and e["kind"] == kind
                                     for turn in row["trace"]["turns"].values() for e in turn["events"])


def target_retained(row, target):
    if target is None or len(row["trace"]["turns"]) < 2:
        return False
    turn = row["trace"]["turns"][str(max(map(int,row["trace"]["turns"])))]
    return turn["end"] is not None and target in turn["end"].get("board_eids",[])


def provisional(item_id, by_seed):
    votes={}
    for seed, rows in by_seed.items():
        r=rows[item_id]["plans"]
        delta=b.np.array(r["growth"])-b.np.array(r["tempo"])
        means=float(delta.mean())
        preference=("growth" if (delta<0).sum()>=3 and means<=-0.5 else
                    "tempo" if (delta>0).sum()>=3 and means>=0.5 else None)
        votes[seed]=dict(paired_growth_minus_tempo=delta.tolist(),mean=means,preference=preference)
    directions={x["preference"] for x in votes.values()}
    return dict(label=next(iter(directions)) if len(directions)==1 else None, details=votes)


def score_groups(items, by_seed, labels):
    groups = {}
    for seed, rows in by_seed.items():
        groups[seed] = {}
        for group in ("all",*b.FAMILIES):
            slate = [i for i in items if group=="all" or i["family"]==group]
            details = [rows[i["id"]] for i in slate]
            actual = [d["root_policy"]["actual"] for d in details]
            means = {a:float(b.np.mean([r["plans"][a] for r in details])) for a in b.ARMS}
            delta = [b.np.mean(b.np.array(r["plans"]["growth"])-r["plans"]["tempo"]) for r in details]
            answerable=[(i,d) for i,d in zip(slate,details,strict=True) if labels[i["id"]]["label"]]
            groups[seed][group]=dict(items=len(slate), mean_placement=means, growth_minus_tempo=interval(delta),
                first_move_tempo=sum(x==i["tempo_plan"] for x,i in zip(actual,slate,strict=True)),
                first_move_growth=sum(x==i["growth_plan"] for x,i in zip(actual,slate,strict=True)),
                consensus_labeled=len(answerable),
                agrees_on_pair=sum(d["root_policy"]["pair_preference"] == labels[i["id"]]["label"] for i,d in answerable),
                chose_labeled_first_move=sum(d["root_policy"]["actual"] == i[f"{labels[i['id']]['label']}_plan"]
                                             for i,d in answerable),
                target_development={a:{k:sum(r["target_development"][a][k] for r in details)
                                       for k in ("bought","played","retained")} for a in b.ARMS})
    return groups


def format_card(unit):
    return f"{unit['title']} {unit['atk']}/{unit['hp']}"


def case_heading(item):
    r=item["root"]
    return (f"第 {r['turn']} 回合，{r['tier']} 本，{r['health']} 血、{r['armor']} 甲、"
            f"{r['gold']} 金，升本费用 {r['upgrade_price']}，场上 {r['board_size']} 只。")


def samples(exam, warm, summary, names, hero_names):
    lines=["# 酒馆战棋 37.2 局面样本","","## 开发验收题",
           "", "每类展示一例，二本优先展示满场题。题目中的两种计划均从相同的原生局面起步。"
           "终局分数按四组配对随机性依次列出。"]
    for group in b.FAMILIES:
        options=[m for m in exam["items"] if m["family"]==group]
        chosen=next((m for m in options if group=="engine2" and m["root"]["board_size"]==7),options[0])
        r=chosen["root"]
        lines += ["",f"### {FAMILY_NAMES[group]} · {chosen['id']}","",case_heading(chosen),
                  f"英雄为 **{hero_names[chosen['id']]}**。",
                  "", "场上为 " + "、".join(format_card(u) for u in r["board"]) + "。",
                  "", "手牌为 " + ("、".join(x["title"] for x in r["hand"]) or "空") + "。",
                  "", "商店为 " + ("、".join(f"{x['title']}（{x['cost']} 金）" for x in r["shop"]) or "空") + "。",
                  "", f"即战力起手 **{display_action(chosen['tempo_plan'],names)}**。"
                  f"成长起手 **{display_action(chosen['growth_plan'],names)}**。"]
        if target:=chosen["growth_target"]:
            name=names[target["card"]]
            lines += ["",f"成长组件为 **{name}**，卡面效果是 {target['reason']}"]
        info=summary["labels"][chosen["id"]]
        lines += ["", f"暂定答案为 **{PLAN[info['label']] if info['label'] else '证据不足'}**。"]
        for seed, bench in summary["exam_by_weight"].items():
            row=bench[chosen["id"]]
            first=display_action(row["root_policy"]["actual"],names)
            scores="。".join(PLAN[a]+" "+" / ".join(map(str,row["plans"][a])) for a in b.ARMS)
            lines += ["",f"**{seed}** 实际起手为{first}。配对终局为 {scores}。"]
            if chosen["growth_target"]:
                counts = "；".join(f"{PLAN[a]} " + "/".join(str(row["target_development"][a][k])
                                        for k in ("bought","played","retained")) for a in b.ARMS)
                lines += ["",f"指定组件买入、打出、两回合末留场的分支数为 {counts}。"]
    lines += ["", "## 全部暂定答案", "",
              "| 题号 | 表现较好的参考方案 | 19001 领先名次 | 29003 领先名次 |", "|---|---|---:|---:|"]
    for item in exam["items"]:
        label = summary["labels"][item["id"]]
        if label["label"]:
            effects = " | ".join(f"{abs(v['mean']):.3f}" for v in label["details"].values())
            lines.append(f"| {item['id']} | {PLAN[label['label']]} | {effects} |")
    lines += ["","## 可恢复中盘样本","","按类展示五例。终局来自从该快照恢复后的冻结策略推理。"]
    for group in b.FAMILIES:
        options=[m for m in warm["items"] if m["family"]==group]
        chosen=next((m for m in options if group=="engine2" and m["root"]["board_size"]==7),options[0])
        places=[f"{seed} 第 {x['examples'][chosen['id']]['placement']} 名"
                for seed,x in summary["warmstart_by_weight"].items()]
        lines += ["",f"- **{chosen['id']}**。{case_heading(chosen)} 恢复后分别为{'、'.join(places)}。"]
    lines += ["","[完整验收题](exam-manifest.json) · [完整中盘样本清单](warmstart-manifest.json) · [逐题结果](summary.json)"]
    return "\n".join(lines)+"\n"


def render(exam, warm, summary, spec):
    labels = [v["label"] for v in summary["labels"].values() if v["label"]]
    total = len(exam["items"])
    sources = spec["replay_banks"]
    lines = ["# 酒馆战棋 37.2 运营验收基线与中盘局面", "",
             f"原课程 19001、29003 两颗冻结策略各累计 600 万次有效 PPO 决策。本实验均为推理。"
             f"开发验收包含 {total} 个不同原始模拟大厅，可恢复中盘库包含 {len(warm['items'])} 个不同原始大厅。",
             "", f"录像池按原始对局和录制账号隔离。开发验收使用 {sources['exam']['source_games']} 个验证源局、"
             f"{sources['exam']['boards']} 份阵容；中盘库使用 {sources['warmstart']['source_games']} 个训练源局、"
             f"{sources['warmstart']['boards']} 份阵容。39 个封存 Firestone 源局维持封存。",
             "", "## 样本分布", "",
             "| 局面类型 | 验收题 | 可恢复中盘 |", "|---|---:|---:|"]
    for grp in b.FAMILIES:
        counts=[]
        for bank in (exam,warm):
            slate=[m for m in bank["items"] if m["family"]==grp]
            full=sum(m["root"]["board_size"]==7 for m in slate)
            turns=[m["root"]["turn"] for m in slate]
            window=f"T{min(turns)}" if min(turns)==max(turns) else f"T{min(turns)}–{max(turns)}"
            counts.append(f"{len(slate)}，{window}，满场 {full}")
        lines.append(f"| {FAMILY_NAMES[grp]} | {' | '.join(counts)} |")
    lines += ["", "## 双权重验收基线", "",
              "每题运行模型原样、即战力方案、成长方案，三者共享四组续局随机性。"
              "方案在当回合和下一回合干预，之后交回同一冻结模型。名次越小越好。",
              "", "| 权重 | 场景 | 模型均名 | 即战力均名 | 成长均名 | 成长减即战力 [95%] | 模型实际起手即战力 / 成长 |",
              "|---|---|---:|---:|---:|---:|---|"]
    for seed, groups in summary["groups"].items():
        for group, row in groups.items():
            ranks = " | ".join(f"{row['mean_placement'][k]:.3f}" for k in b.ARMS)
            d=row["growth_minus_tempo"]
            lo,hi=d["ci95"]
            lines.append(f"| {seed} | {FAMILY_NAMES.get(group,'全部')} | {ranks} | {d['mean']:+.3f} "
                         f"[{lo:+.3f}, {hi:+.3f}] | {row['first_move_tempo']} / {row['first_move_growth']}"
                         f"（{row['items']} 题） |")
    lines += ["", "二至四本题以原生实体编号追踪题中指定的成长牌。买入、打出和两回合末留场"
              "分别计数；手牌起点可直接打出，三连、磁力与变形也可能改变实体。留场属于运营诊断指标。", "",
              "| 权重 | 方案 | 买入 / 打出 / 留场 | 分支总数 |", "|---|---|---:|---:|"]
    for seed, groups in summary["groups"].items():
        higher = [v for name,v in groups.items() if name.startswith("engine")]
        for arm in b.ARMS:
            sequence="/".join(str(sum(r["target_development"][arm][k] for r in higher))
                              for k in ("bought","played","retained"))
            lines.append(f"| {seed} | {PLAN[arm]} | {sequence} | {sum(r['items'] for r in higher)*len(b.FUTURES)} |")
    lines += ["", f"有 **{len(labels)}/{total}** 题获得暂定答案（即战力 {labels.count('tempo')}、"
              f"成长 {labels.count('growth')}）。只有两颗冻结权重各自的四条配对续局中，同一方案至少赢三条，"
              "而且平均至少领先半名，才标为暂定答案。区间按原始模拟大厅重抽，限于这套题与固定录像池。",
              "", "## 恢复核验", "",
              "| 权重 | 完整恢复并打到终局 | 额外确定性复跑 | 非法 / 拒绝动作 |", "|---|---:|---:|---:|"]
    for seed, result in summary["warmstart_by_weight"].items():
        lines.append(f"| {seed} | {result['restored']} | {result['deterministic_duplicates']} | 0 / 0 |")
    lines += ["", "原生状态、随机流、对手抽样账本和动作过滤历史均随快照保存。"
              "复核逐个检查状态哈希、恢复后的特征与卡牌张量、原生及有效动作掩码，再运行到原生终局。"
              "重复样本的动作序列哈希、名次和招募记录一致。",
              "", "[可读样本](SAMPLES.zh-CN.md) · [验收题清单](exam-manifest.json) · "
              "[验收原生快照](exam-states.json.gz) · [中盘清单](warmstart-manifest.json) · "
              "[可恢复中盘快照](warmstart-states.json.gz) · [完整统计](summary.json) · [逐局与校验凭据](raw/)",
              "", "使用原有 37.2 Python 环境运行 `scripts/build_operations_foundation37.py all`，"
              "然后运行 `scripts/report_operations_foundation37.py`。指定 "
              "`--replay <中盘样本 ID> --seed 19001` 可单独复跑一个中盘样本。"]
    return "\n".join(lines)+"\n"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay")
    cli.add_argument("--seed",type=int,choices=b.c.MODELS,default=19001)
    args=cli.parse_args()
    protocol=b.OUT/"protocol.json"
    spec,digest=b.read(protocol),b.store.FINGERPRINT(protocol)
    for name,sha in spec["source_sha256"].items():
        if b.store.FINGERPRINT(b.Path(__file__).with_name(name)) != sha:
            raise ValueError(f"Frozen implementation changed: {name}")
    exam,exam_archive=b.load_state_bank("exam",digest)
    warm,archive=b.load_state_bank("warmstart",digest)
    seeds=[m["native_seed"] for manifest in (exam,warm) for m in manifest["items"]]
    roots=[m["initial_sha256"] for manifest in (exam,warm) for m in manifest["items"]]
    if len(set(seeds)) != len(seeds) or len(set(roots)) != len(roots):
        raise ValueError("A source hall crosses a bank or question boundary")
    engine=b.c.direct.run.exam.full_environment()
    banks,provenance,catalog=b.banks(engine)
    if provenance != spec["replay_banks"]:
        raise ValueError("Bank provenance changed")
    if args.replay:
        item=next(m for m in warm["items"] if m["id"]==args.replay)
        path,sha=b.c.direct.get_weight("original",args.seed,b.old.BUDGET)
        if sha != spec["weights"][str(args.seed)]:
            raise ValueError("Frozen checkpoint changed")
        model=b.c.load_policy(path,"cuda")
        print(b.json.dumps(b.run_configs(engine,model,banks["warmstart"],catalog,archive,[(item,0,"model")])[0],
                           ensure_ascii=False))
        return
    by_seed={str(s):audit_exam(exam,exam_archive,s,digest,spec) for s in b.c.MODELS}
    labels={i["id"]:provisional(i["id"],by_seed) for i in exam["items"]}
    summary=dict(protocol_sha256=digest,exam_by_weight=by_seed,labels=labels,
                 groups=score_groups(exam["items"],by_seed,labels),
                 warmstart_by_weight={str(s):audit_warmstart(warm,s,digest,spec) for s in b.c.MODELS},
                 exam_complete=len(exam["items"])*len(b.c.MODELS)*len(b.ARMS)*len(b.FUTURES),
                 source_lobby_overlap=0)
    for s in b.c.MODELS:
        if b.c.direct.get_weight("original",s,b.old.BUDGET)[1] != spec["weights"][str(s)]:
            raise ValueError("Frozen checkpoint changed")
    titles={r["id"]:r["name"] for r in catalog.cards.values()}
    heroes={m["id"]:catalog.cards[exam_archive[m["id"]]["native"]["game"]["players"][0]["hero"]+1]["name"]
            for m in exam["items"]}
    b.store.save_json(b.OUT/"summary.json",summary)
    (b.OUT/"SAMPLES.zh-CN.md").write_text(samples(exam,warm,summary,titles,heroes),encoding="utf-8")
    (b.OUT/"RESULTS.zh-CN.md").write_text(render(exam,warm,summary,spec),encoding="utf-8")
    print(f"Verified {summary['exam_complete']} exam continuations and "
          f"{sum(x['completed'] for x in summary['warmstart_by_weight'].values())} warm-start continuations.")


if __name__=="__main__":
    main()
