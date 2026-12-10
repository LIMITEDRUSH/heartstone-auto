"""Recount the 37.2 start-state experiment from committed updates and paired raw games."""
from collections import Counter
from pathlib import Path

import evaluate_midgame_ab37 as ev
import report_operations_foundation37 as ops
import train_midgame_ab37 as t


np, read, sha, out = ev.np, t.read, t.sha, t.OUT
ROLES=("cold","warm")
MODEL_KINDS=("parent","A","B")
FAMILIES=("all","higher","tempo","transition","engine2","engine3","engine4")
NAMES=dict(all="36 道题",higher="二至四本",tempo="一本保场面",transition="一本转型",
           engine2="二本",engine3="三本",engine4="四本",recorded="录像阵容",script="内置脚本")


def training_ledger(spec):
    results={}
    for seed in t.SEEDS:
        for arm in t.BRANCHES:
            path=t.ROOT/arm/f"seed-{seed}"
            rows=sorted((path/"updates").glob("*.json"))
            totals={role:Counter() for role in ROLES}
            keys,families,tiers=Counter(),Counter(),Counter()
            used=collected=steps=games=0
            seconds=0.0
            for i,file in enumerate(rows):
                r=read(file)
                o=r["origins"]
                expected=0 if arm=="A" else r["games"]*3//10
                if (int(file.stem)!=i+1 or r["seed"]!=t.SEEDS[seed]+i*t.UPDATE_STRIDE
                        or r["games"]!=r["cohorts"]*t.COHORT or o["warm"].get("starts",0)!=expected
                        or r["games"]!=sum(x.get("starts",0) for x in o.values())
                        or r["collected"]!=sum(x.get("collected",0) for x in o.values())
                        or r["used"]!=sum(x["ppo_used"] for x in o.values()) or r["ppo"]["skipped"]
                        or r["used"]!=r["ppo"]["updates"]*spec["configs"][str(seed)]["minibatch"]
                        or not 0<r["used"]<=r["quota"] or r["quota"]!=min(t.QUOTA,t.TARGET-used)
                        or sum(r["warm_items"].values())!=expected or sum(r["warm_families"].values())!=expected
                        or sum(r["warm_root_tiers"].values())!=expected):
                    raise ValueError(f"Update accounting failed at {file}")
                for origin in ROLES:
                    totals[origin].update(o[origin])
                keys.update(r["warm_items"])
                families.update(r["warm_families"])
                tiers.update(r["warm_root_tiers"])
                used+=r["used"]
                collected+=r["collected"]
                steps+=r["ppo"]["updates"]
                games+=r["games"]
                seconds+=r["total_seconds"]
            final, progress=read(path/"final.json"),read(path/"progress.json")
            receipt=read(sorted(path.glob("gen-*.json"))[-1])
            cp=sorted(path.glob("gen-*.pt"))[-1]
            if (used!=t.TARGET or progress["ppo_decisions"]!=used or receipt["added_ppo"]!=used
                    or progress["collected_decisions"]!=collected or progress["optimizer_steps"]!=steps
                    or progress["games"]!=games or final["parent_sha256"]!=spec["parent_sha256"][str(seed)]
                    or sha(cp)!=receipt["sha256"] or receipt["identity"]!=final["identity"]):
                raise ValueError("Final model failed independent PPO ledger reconciliation")
            results[f"{seed}-{arm}"]=dict(origins=totals, games=games, ppo_used=used,collected=collected,
                 optimizer_steps=steps,updates=len(rows),seconds=seconds,warm_items=keys,warm_families=families,
                 warm_tiers=tiers,final=final)
    return results


def read_shard(path,base,spec,label,scope,digest,offset=None,items=None):
    receipt=read(path.with_suffix(".receipt.json"))
    rows=ev.c.read_gz(path)
    expected=dict(protocol_sha256=digest,policy_sha256=base,scope=scope,label=label,
                  rows=len(rows),sha256=sha(path))
    if offset is not None:
        expected.update(first_seed=spec["fields"][scope]["seed"]+offset,offset=offset)
    if items is not None:
        expected.update(states=items)
    if expected!=receipt:
        raise ValueError(f"Raw-score provenance mismatch at {path}")
    return rows


def cold_rows(spec,digest,models,field):
    result={}
    comparison_hashes=None
    count=spec["fields"][field]["games"]
    for label,(_,fingerprint) in models.items():
        stitched=[]
        for i in range(0,count,spec["block"]):
            path=out/"raw"/"cold"/field/label/f"{i:03d}.json.gz"
            stitched.extend(read_shard(path,fingerprint,spec,label,field,digest,offset=i))
        if [r["game"] for r in stitched]!=list(range(count)) or any(
                r["rejected"] or r["outside_mask"] or not 1<=r["placement"]<=8 for r in stitched):
            raise ValueError("Fresh exam not complete and legal")
        hashes=[r["initial_sha256"] for r in stitched]
        if len(set(hashes))!=count or (comparison_hashes is not None and hashes!=comparison_hashes):
            raise ValueError("Some policies received different initial games")
        comparison_hashes=hashes
        result[label]=stitched
    return result


def cold_metrics(rows):
    rank=np.array([r["placement"] for r in rows])
    free = [r["free_tier_one"] for r in rows]
    first = [r["first_voluntary_upgrade_turn"] for r in rows]
    return dict(games=len(rows),mean=float(rank.mean()), first=int((rank==1).sum()),
                top4=int((rank<=4).sum()), eighth=int((rank==8).sum()),
                upgrade_ever=sum(x is not None for x in first),
                upgrade_by_t9=sum(x is not None and x<=9 for x in first),
                first_upgrade_turns=dict(Counter(x for x in first if x is not None)),
                three_ever=sum(r["tier3_turn"] is not None for r in rows),
                three_by_t9=sum(r["tier3_turn"] is not None and r["tier3_turn"]<=9 for r in rows),
                free_games=sum(bool(x) for x in free), free_games_adopted=sum(any(x.values()) for x in free),
                free_turns=sum(len(x) for x in free), free_turns_adopted=sum(sum(x.values()) for x in free),
                actions=sum(r["actions"] for r in rows))


def pair_cold(new,old):
    def values(rows,fn):
        return np.array([fn(r) for r in rows],dtype=float)
    result={}
    for key,fn in (
            ("placement",lambda r:r["placement"]),("first",lambda r:r["placement"]==1),
            ("top4",lambda r:r["placement"]<=4),("eighth",lambda r:r["placement"]==8),
            ("upgrade_by_t9",lambda r:(v:=r["first_voluntary_upgrade_turn"]) is not None and v<=9),
            ("tier3_by_t9",lambda r:(v:=r["tier3_turn"]) is not None and v<=9)):
        result[key]=ops.interval(values(new,fn)-values(old,fn))
    return result


def operation_cases(spec,digest,models):
    mf,archive=ev.foundation.load_state_bank("exam",spec["operations_protocol_sha256"])
    baseline=read(ev.foundation.OUT/"summary.json")
    index={m["id"]:m for m in mf["items"]}
    rows={}
    ids=set(index)
    for seed, cases in baseline["exam_by_weight"].items():
        rows[f"{seed}-parent"]={k:dict(places=v["plans"]["model"],root=v["root_policy"],
                                       target=v["target_development"]["model"]) for k,v in cases.items()}
        if set(rows[f"{seed}-parent"])!=ids:
            raise ValueError("Different historical slate at baseline")
    for label,(_,weight) in models.items():
        if label.endswith("-parent"):
            continue
        compiled={}
        for i in range(0,len(index),ev.QUESTION_BLOCK):
            items=mf["items"][i:i+ev.QUESTION_BLOCK]
            chunk=read_shard(out/"raw"/"operations"/label/f"{i:03d}.json.gz",weight,spec,
                             label,"operations",digest,items=[m["id"] for m in items])
            expected=[(m["id"],f) for m in items for f in ev.foundation.FUTURES]
            if [(r["id"],r["future"]) for r in chunk]!=expected or any(
                    r["plan"]!="model" or r["illegal"] or r["rejected"] for r in chunk):
                raise ValueError("Incomplete or invalid benchmark question")
            for m in items:
                question=[r for r in chunk if r["id"]==m["id"]]
                item_id=m["id"]
                if (question[0]["root_sha256"]!=m["state_sha256"]
                        or any(r["root_policy"]!=question[0]["root_policy"] for r in question)):
                    raise ValueError("Mismatched restored root policy")
                choices=ops.target_entity(m,archive[item_id])
                compiled[item_id]=dict(places=[r["placement"] for r in question],
                    root=question[0]["root_policy"], root_hashes=[r["root_sha256"] for r in question],
                    target=dict(bought=sum(ops.target_event(r,choices,"buy") for r in question),
                                played=sum(ops.target_event(r,choices,"play") for r in question),
                                retained=sum(ops.target_retained(r,choices) for r in question)))
        if set(compiled)!=ids:
            raise ValueError("New candidate did not answer every fixed question")
        rows[label]=compiled
    for s in t.SEEDS:
        for item_id in ids:
            if rows[f"{s}-A"][item_id]["root_hashes"]!=rows[f"{s}-B"][item_id]["root_hashes"]:
                raise ValueError("Question's paired futures differ across training arms")
    return mf["items"],baseline["labels"],rows


def group_stats(items,labels,rows):
    groups={}
    for label,by_id in rows.items():
        section={}
        for family in FAMILIES:
            slate=[m for m in items if family=="all" or m["family"]==family
                   or family=="higher" and m["family"].startswith("engine")]
            q=[(m,by_id[m["id"]]) for m in slate]
            d=[(m,r,labels[m["id"]]["label"]) for m,r in q if labels[m["id"]]["label"]]
            section[family]=dict(questions=len(q), mean=float(np.mean([r["places"] for _,r in q])),
                growth_first=sum(m["growth_plan"]==r["root"]["actual"] for m,r in q),
                tempo_first=sum(m["tempo_plan"]==r["root"]["actual"] for m,r in q),
                growth_preference=sum(r["root"]["pair_preference"]=="growth" for _,r in q),
                mean_growth_action_probability=float(np.mean([r["root"]["p_growth"] for _,r in q])),
                labeled=len(d),labeled_pair_agreement=sum(r["root"]["pair_preference"]==y for _,r,y in d),
                labeled_exact_first=sum(r["root"]["actual"]==m[f"{y}_plan"] for m,r,y in d),
                target={k:sum(r["target"][k] for _,r in q) for k in ("bought","played","retained")})
        groups[label]=section
    paired={}
    for s in t.SEEDS:
        a,b=rows[f"{s}-A"],rows[f"{s}-B"]
        paired[str(s)]={}
        for family in FAMILIES:
            selected=[m["id"] for m in items if family=="all" or m["family"]==family
                      or family=="higher" and m["family"].startswith("engine")]
            paired[str(s)][family]=ops.interval([np.mean(np.array(b[k]["places"])-a[k]["places"]) for k in selected])
    return groups,paired


def effect(row):
    low,high=row["ci95"]
    return f"{row['mean']:+.3f} [{low:+.3f}, {high:+.3f}]"


def render(data):
    lines=["# 37.2 中盘起点 A/B 结果","",
           "两颗原课程权重各从 600 万有效 PPO 决策分支。A 全从正常开局，"
           "B 按启动局数用 70% 正常开局与 30% 中盘快照。每支新增 30 万，总计 120 万次。"
           "两臂同用 185 个训练录像源局、同样的七席抽样、线性终局奖励和新初始化的 AdamW。",
           "", "## 实际进入训练的数据", "",
           "| 种子 / 臂 | 正常 / 中盘开局 | 正常 / 中盘有效 PPO 动作 | 正常 / 中盘中三本以上动作 | 中盘快照覆盖 |",
           "|---|---:|---:|---:|---:|"]
    for name,x in data["training"].items():
        a,b=x["origins"]["cold"],x["origins"]["warm"]
        lines.append(f"| {name} | {a.get('starts',0):,} / {b.get('starts',0):,} | {a['ppo_used']:,} / {b['ppo_used']:,} | "
                     f"{a['ppo_tier3_plus']:,} / {b['ppo_tier3_plus']:,} | {len(x['warm_items'])} / 60 |")
    lines += ["", "开局比例按完成整局的启动次数计算。三本以上的有效动作中包括进入起点时已经有的酒馆等级。"
              "按实际进入 AdamW 的小批次计数，保证预算与动作来源对得上。",
              "", "## 从正常开局复测", "",
              "三个策略使用同一批全新大厅。录像桌用 40 个验证源局，脚本桌为次要诊断。"
              "机会采纳统计仅针对一本免费升本，有机会局和回合分别作分母。"
              "三本到达包含可见或经引擎接受的到达，终局均名越小越好。",
              "", "| 考场 | 权重 | 均名 | 第一 / 前四 / 第八 | 主动升本 ≤T9 / 整局 | 到三本 ≤T9 / 整局 | 免费升本已采纳 / 有机会局 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for field,info in data["cold"].items():
        for label,s in info["metrics"].items():
            lines.append(f"| {NAMES[field]}（{s['games']} 局） | {label} | {s['mean']:.3f} | "
                f"{s['first']} / {s['top4']} / {s['eighth']} | {s['upgrade_by_t9']} / {s['upgrade_ever']} | "
                f"{s['three_by_t9']} / {s['three_ever']} | {s['free_games_adopted']} / {s['free_games']} |")
    lines += ["", "| 考场与训练种子 | B 减 A 均名差及配对 95% 区间 | A 减原权重 | B 减原权重 |",
              "|---|---:|---:|---:|"]
    for field,info in data["cold"].items():
        for seed,cmp in info["comparisons"].items():
            lines.append(f"| {NAMES[field]} {seed} | {effect(cmp['B-A']['placement'])} | "
                         f"{effect(cmp['A-parent']['placement'])} | {effect(cmp['B-parent']['placement'])} |")
    lines += ["", "## 固定运营题", "",
              "与原来同一冻结题库、同样四组未来配对。新版策略原样出招。"
              "原来的三道暂定答案与两套参考打法沿用原结果。指定成长牌用原生实体编号追踪。",
              "", "| 权重 | 36 题均名 | 二至四本题均名 | 二至四本指定牌买入 / 打出 / 留场（各 48 条） |"
              " 一本转型题实际首选升本（12 题） | 暂定题两路线排序一致 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label,groups in data["operations"]["groups"].items():
        target=groups["higher"]["target"]
        lines.append(f"| {label} | {groups['all']['mean']:.3f} | {groups['higher']['mean']:.3f} | "
                     f"{target['bought']} / {target['played']} / {target['retained']} | "
                     f"{groups['transition']['growth_first']} | "
                     f"{groups['all']['labeled_pair_agreement']} / {groups['all']['labeled']} |")
    lines += ["", "| 种子 | 36 题 B 减 A | 二至四本题 B 减 A | 一本转型题 B 减 A |",
              "|---|---:|---:|---:|"]
    for seed,sections in data["operations"]["paired"].items():
        lines.append(f"| {seed} | {effect(sections['all'])} | {effect(sections['higher'])} | "
                     f"{effect(sections['transition'])} |")
    lines += ["", "区间以配对原始模拟大厅为重抽单位，限于已冻结的权重和固定的录像库，"
              "没有把同一题的四条未来当独立样本。两颗训练种子的结果分别报告。"
              "39 个 Firestone 封存源局保留给独立验收。", "",
              "[训练配置](training-protocol.json) · [采样冒烟](sampler-smoke.json) · "
              "[新进程恢复核验](resume-check.json) · [评估配置](evaluation-protocol.json) · "
              "[训练与评估大厅隔离](seed-isolation.json) · [分项统计](summary.json) · [逐局结果](raw/)"]
    return "\n".join(lines)+"\n"


def main():
    train_protocol=read(out/"training-protocol.json")
    p=out/"evaluation-protocol.json"
    spec,digest=read(p),sha(p)
    if sha(out/"training-protocol.json")!=spec["training_protocol_sha256"]:
        raise ValueError("Evaluation did not freeze the actual training protocol")
    trained=training_ledger(train_protocol)
    models=ev.weights()
    final_cold={}
    for field in spec["fields"]:
        rows=cold_rows(spec,digest,models,field)
        comparisons={}
        for seed in t.SEEDS:
            a,b,base=(rows[f"{seed}-{k}"] for k in ("A","B","parent"))
            comparisons[str(seed)]={"B-A":pair_cold(b,a),"A-parent":pair_cold(a,base),"B-parent":pair_cold(b,base)}
        final_cold[field]=dict(metrics={label:cold_metrics(x) for label,x in rows.items()},comparisons=comparisons)
    items,labels,rows=operation_cases(spec,digest,models)
    groups,paired=group_stats(items,labels,rows)
    data=dict(evaluation_protocol_sha256=digest,training=trained,cold=final_cold,
              operations=dict(groups=groups,paired=paired,items=rows),
              cold_eval_games=sum(len(models)*x["games"] for x in spec["fields"].values()),
              new_operations_branches=4*len(items)*len(ev.foundation.FUTURES))
    ev.store.save_json(out/"summary.json",data)
    (out/"RESULTS.zh-CN.md").write_text(render(data),encoding="utf-8")
    print("Verified",data["cold_eval_games"],"fresh games and",data["new_operations_branches"],"new benchmark continuations.")


if __name__=="__main__":
    main()
