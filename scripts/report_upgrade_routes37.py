"""Audit paired upgrade-route data and export only independently confirmed teaching cases."""
import argparse
from collections import Counter
from itertools import product

import report_recruit_plans37 as ops
import test_upgrade_routes37 as t


LABELS={"hold-model":"留本／模型","up-model":"升本／模型","hold-balanced":"留本／均衡",
        "up-balanced":"升本／均衡","hold-growth":"留本／成长",
        "up-growth":"升本／成长","paid":"付费会挤掉买怪","ready":"资源允许换阵"}


def audited(path,expected):
    info=t.read(path.with_suffix(".receipt.json"))
    if info!=dict(**expected,sha256=t.store.FINGERPRINT(path)):
        raise ValueError(f"Raw shard differs from its receipt: {path}")
    records=t.c.read_gz(path)
    if len(records)!=expected["rows"] or any(
            not 1<=r["placement"]<=8 or r["illegal"] or r["rejected"] for r in records):
        raise ValueError("Invalid terminal result")
    return records


def tree(seed,digest):
    manifest=t.read(t.OUT/f"roots-{seed}.json")
    archive=t.OUT/f"states-{seed}.json.gz"
    if (manifest["protocol_sha256"]!=digest or manifest["archive_sha256"]!=t.store.FINGERPRINT(archive)
            or len({i["native_seed"] for i in manifest["items"]})!=len(manifest["items"])):
        raise ValueError("Invalid source identity, capture bytes, or duplicated source lobby")
    cand=t.read(t.OUT/f"confirm-plan-{seed}.json")
    if cand["protocol_sha256"]!=digest:
        raise ValueError("A confirmation selection comes from a different protocol")
    screened=[]
    for i in range(0,len(manifest["items"]),2):
        ids=[m["id"] for m in manifest["items"][i:i+2]]
        want=dict(protocol_sha256=digest,seed=seed,ids=ids,rows=len(ids)*len(t.ARMS)*len(t.SCREEN))
        screened.extend(audited(t.OUT/"raw"/f"screen-{seed}-{i:02d}.json.gz",want))
    screen=t.index_pairs(screened)
    if set(screen)!=set(product([m["id"] for m in manifest["items"]],t.SCREEN,t.ARMS)):
        raise ValueError("Screen is missing one or more paired futures")
    if t.select_for_confirmation(screen,manifest)!=cand["candidates"]:
        raise ValueError("Frozen discovery selection does not match the screen")
    verified=[]
    for n,d in enumerate(cand["candidates"]):
        arms=set((d["winner"],d["opponent"],"hold-model"))
        want=dict(protocol_sha256=digest,seed=seed,decision=d,rows=len(arms)*len(t.CONFIRM))
        rows=audited(t.OUT/"raw"/f"confirm-{seed}-{n:02d}.json.gz",want)
        if {(r["id"],r["future"],r["arm"]) for r in rows}!=set(product([d["id"]],t.CONFIRM,arms)):
            raise ValueError("A confirmation shard has the wrong future or policy")
        verified.extend(rows)
    return manifest,screen,cand["candidates"],t.index_pairs(verified)


def development(row):
    eligible={e["eid"]:e for e in row["events"] if e["kind"]=="buy" and e.get("printed_tier",0)>=2
              and e.get("fit",0)>=4.5 and e["tier"]>=2}
    fielded={e["eid"]:e for e in row["events"] if e["kind"]=="play" and e.get("eid") in eligible}
    remaining={k:v for k,v in fielded.items() if any(
        k in b["eids"] for turn,b in row["boards"].items() if int(turn)>=v["turn"])}
    return dict(bought=len(eligible),played=len(fielded),retained=len(remaining),
                retained_cards=[x["card"] for x in remaining.values()])


def aggregate(manifest,screen):
    by_stratum={}
    for group in t.GROUPS:
        items=[m for m in manifest["items"] if m["group"]==group]
        checks={}
        for arm in t.ARMS:
            rows=[screen[m["id"],f,arm] for m,f in product(items,t.SCREEN)]
            development_trace=[development(r) for r in rows]
            checks[arm]=dict(
                mean=float(t.np.mean([r["placement"] for r in rows])),
                first=sum(r["placement"]==1 for r in rows),top4=sum(r["placement"]<=4 for r in rows),
                eighth=sum(r["placement"]==8 for r in rows),n=len(rows),
                tier3=sum(r["max_tier"]>=3 for r in rows),tier4=sum(r["max_tier"]>=4 for r in rows),
                any_growth_bought=sum(d["bought"]>0 for d in development_trace),
                any_growth_played=sum(d["played"]>0 for d in development_trace),
                any_growth_retained=sum(d["retained"]>0 for d in development_trace))
        contrasts={}
        for profile in ("model",*t.coaching.PROFILES):
            changes=[-t.pair_delta(screen,m["id"],f"up-{profile}",f"hold-{profile}",t.SCREEN).mean() for m in items]
            contrasts[profile]=ops.interval(changes)
        by_stratum[group]=dict(roots=len(items),arms=checks,upgrade_minus_hold=contrasts)
    return by_stratum


def confirm_result(d,index,lookup):
    ident=d["id"]
    a=t.pair_delta(index,ident,d["winner"],d["opponent"],t.CONFIRM)
    b=t.pair_delta(index,ident,d["winner"],"hold-model",t.CONFIRM)
    sep=len(a)//2
    ia,ib=ops.interval(a),ops.interval(b)
    evidence=[]
    for i,x,y in zip(t.CONFIRM,a,b,strict=True):
        r=index[ident,i,d["winner"]]
        dev=development(r)
        if x>0 and (d["direction"]=="hold" or y>0 and dev["retained"]):
            evidence.append(dict(future=i,lead=int(x),lead_vs_model=int(y),place=r["placement"],development=dev))
    practical=bool(ia["mean"]>=0.5 and ia["ci95"][0]>0 and a[:sep].mean()>0 and a[sep:].mean()>0)
    if d["direction"]=="up":
        practical=bool(practical and ib["mean"]>=0.5 and ib["ci95"][0]>0 and evidence)
    else:
        practical=bool(practical and ib["mean"]>=-0.25)
    if not practical:
        evidence=[]
    arms=list(dict.fromkeys((d["winner"],d["opponent"],"hold-model")))
    positions={arm:[index[ident,f,arm]["placement"] for f in t.CONFIRM] for arm in arms}
    return dict(**d,passed=practical,weight=lookup[ident]["weight"],root=lookup[ident]["root"],
                paired_lead=ia,paired_vs_model=ib,first_counts={k:v.count(1) for k,v in positions.items()},
                placements=positions, evidence=evidence)


def make_report(data,titles):
    third=t.coaching.PROFILES[-1]
    second_name=LABELS["up-"+third].split("／")[1]
    lines=["# 酒馆战棋 37.2 升本前后运营路线试验","",
           "原课程两颗权重各累计 600 万有效 PPO 决策。新局面来自训练侧的 185 个 Firestone 源局对手池。"
           "36 道运营题和 39 个封存源局均留给后续验收。"
           "从相同的一本局面出发，留本臂两回合内保留原等级；升本臂第一步升本。"
           f"两侧都比较模型原样，以及四回合均衡、五回合{second_name}两套可见信息方案。之后全部由原模型打到终局。",
           "", "## 四组随机流筛选", "",
           "| 种子 | 局面 | 路线 | 均名 | 第一 / 前四 / 第八 | 到三本 / 四本 | 匹配成长牌买入 / 打出 / 留场 |",
           "|---|---|---|---:|---:|---:|---:|"]
    for seed,payload in data["screen_by_seed"].items():
        for group,section in payload.items():
            for arm,r in section["arms"].items():
                lines.append(f"| {seed} | {LABELS[group]} | {LABELS[arm]} | {r['mean']:.3f} | "
                             f"{r['first']} / {r['top4']} / {r['eighth']} | {r['tier3']} / {r['tier4']} | "
                             f"{r['any_growth_bought']} / {r['any_growth_played']} / {r['any_growth_retained']}（各 {r['n']}） |")
    lines+=["","成长牌以原生实体对齐，仅统计升本后从商店取得、卡面和当时己方阵容符合记录规则的二本以上组件。"
               "买入、打出、留场分别计数。三连、磁力或变形可能改变实体。留场说明动作完成，触发收益仍由续局检验。",
            "", f"| 种子 | 局面 | 原模型续打升本减留本 | 均衡方案升本减留本 | {second_name}方案升本减留本 |",
            "|---|---|---:|---:|---:|"]
    for seed,payload in data["screen_by_seed"].items():
        for group,sec in payload.items():
            x=sec["upgrade_minus_hold"]
            lines.append(f"| {seed} | {LABELS[group]} | {ops.formatted(x['model'])} | "
                         f"{ops.formatted(x['balanced'])} | {ops.formatted(x[third])} |")
    lines+=["","## 16 组新随机流复核","",
            "候选与最佳对照在看新结果前锁定。正的名次优势表示候选更靠前。"
            "每个局面的区间按配对随机流重抽。跨局面筛选区间按原始大厅重抽。",
            "", "| 局面 | 候选 | 对照 | 候选相对对照 | 候选相对原样留本 | 第一，候选 / 对照 | 资格 |",
            "|---|---|---|---:|---:|---:|---|"]
    for x in data["confirmation"]:
        lines.append(f"| {x['id']} | {LABELS[x['winner']]} | {LABELS[x['opponent']]} | "
                     f"{ops.formatted(x['paired_lead'])} | {ops.formatted(x['paired_vs_model'])} | "
                     f"{x['first_counts'][x['winner']]} / {x['first_counts'][x['opponent']]} | "
                     f"{'复核通过' if x['passed'] else '未通过'} |")
    launch=data["teaching_gate"]
    lines+=["",f"复核通过 **{launch['hold']} 条留本路线、{launch['up']} 条升本路线**。"
            "升本样本要求终局优势能同时胜过锁定的最佳留本方案和原模型留本，并有实际匹配牌留场。"
            "留本样本要求胜过对侧路线，且与原模型留本成绩相近。",
            "", "## 代表性续局"]
    for example in data["examples"]:
        r=example["root"]
        events=example["actions"]
        moves=[]
        for e in events:
            card=titles.get(e.get("card"),e.get("card"))
            moves.append(f"T{e['turn']} {ops.ACTION.get(e['kind'],e['kind'])}"+(f" {card}" if card else ""))
        lines+=["",f"- **{example['id']}**。第 {r['turn']} 回合，{r['health']} 血、{r['armor']} 甲、{r['gold']} 金，"
                  f"升本花 {r['upgrade_price']} 金。候选名次 {example['place']}，配对对照第 {example['other_place']} 名。"
                  f" 关键操作为{' → '.join(moves)}。"]
    lines+=["", "[锁定协议](protocol.json) · [配对结果与逐项案例](summary.json) · [逐局原始续局](raw/)"]
    return "\n".join(lines)+"\n"


def best_example(item,index):
    if item["evidence"]:
        future=max(item["evidence"],key=lambda r:(r["lead"],-r["future"]))["future"]
    else:
        future=t.CONFIRM[0]
    a,b=(index[item["id"],future,arm] for arm in (item["winner"],item["opponent"]))
    actions=[e for e in a["events"] if e["step"]==0 or e["reason"] in (
        "buy_engine","play_engine","clear_engine_slot","advance_with_reserve","search_with_purchase_reserve")][:12]
    return dict(id=item["id"],root=item["root"],future=future,place=a["placement"],other_place=b["placement"],
                actions=actions, matched_growth=development(a))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export-teaching",action="store_true")
    op=cli.parse_args()
    path=t.OUT/"protocol.json"
    digest=t.store.FINGERPRINT(path)
    spec=t.read(path)
    screen, confirmation, studies, examples = {},[],{},[]
    used=set()
    for seed in t.MODELS:
        meta,a,chosen,b=tree(seed,digest)
        studies[seed]=(meta,b)
        lookup={m["id"]:m for m in meta["items"]}
        if used.intersection(base["native_seed"] for base in lookup.values()):
            raise ValueError("A source native lobby is shared by two model seeds")
        used.update(m["native_seed"] for m in lookup.values())
        screen[str(seed)]=aggregate(meta,a)
        comparisons=[confirm_result(d,b,lookup) for d in chosen]
        confirmation.extend(comparisons)
        for side in ("hold","up"):
            subset=[x for x in comparisons if x["direction"]==side]
            if subset:
                best=max(subset,key=lambda x:(x["passed"],x["paired_lead"]["mean"]))
                examples.append(best_example(best,b))
    counts=Counter(x["direction"] for x in confirmation if x["passed"])
    gate=dict(hold=counts["hold"],up=counts["up"],train=bool(counts["up"] and counts["hold"]))
    data=dict(protocol_sha256=digest,screen_by_seed=screen,confirmation=confirmation,examples=examples,
              teaching_gate=gate,screen_branches=len(used)*len(t.SCREEN)*len(t.ARMS),
              confirmation_branches=sum(len(s[1]) for s in studies.values()))
    t.store.save_json(t.OUT/"summary.json",data)
    store_ready = t.OUT/"teaching-gate.json"
    t.store.freeze(store_ready,dict(protocol_sha256=digest,**gate))
    engine,bank,catalog,paths,_=t.items_and_bank()
    titles={card["id"]:card["name"] for card in catalog.cards.values()}
    (t.OUT/"RESULTS.zh-CN.md").write_text(make_report(data,titles),encoding="utf-8")
    print("Verified",data["screen_branches"],"screen and",data["confirmation_branches"],"confirmation branches; gate",gate,flush=True)
    if op.export_teaching and (gate["hold"] or gate["up"]):
        export(engine,bank,catalog,paths,studies,confirmation,digest)


def export(engine,bank,catalog,paths,studies,confirmation,digest):
    t.torch.set_num_threads(2)
    examples=[]
    for seed in t.MODELS:
        viable=[r for r in confirmation if r["weight"]==seed and r["passed"]]
        if not viable:
            continue
        meta,index=studies[seed]
        native=t.c.read_gz(t.OUT/f"states-{seed}.json.gz")
        lookup={r["id"]:r for r in meta["items"]}
        model=t.c.load_policy(paths[seed][0],"cuda")
        for item in viable:
            runs=sorted(item["evidence"],key=lambda x:(-x["lead"],x["future"]))[:2]
            cfg=[(lookup[item["id"]],v["future"],item["winner"]) for v in runs]
            rows=t.terminal_routes(engine,model,bank,catalog,native,cfg,teach=True)
            for row in rows:
                old=index[row["id"],row["future"],row["arm"]]
                recorded=row.pop("teaching")
                if row!=old or not recorded or recorded[0]["step"]:
                    raise ValueError("Teaching rollout does not reproduce complete confirmation trajectory")
                # One root label plus at most six sequence decisions from the verified policy.
                selected=recorded[:1]
                priorities=("clear_engine_slot","buy_engine","play_engine","search_with_purchase_reserve",
                            "advance_with_reserve","buy_stabilizer","field_minion","replace_weak_unit")
                for reason in priorities:
                    match=next((d for d in recorded[1:] if d["reason"]==reason),None)
                    if match is not None and len(selected)<7:
                        selected.append(match)
                examples.append(dict(case=item["id"],direction=item["direction"],seed=seed,future=row["future"],
                                     placement=row["placement"],actions=sorted(selected,key=lambda x:x["step"])))
        del model
        t.torch.cuda.empty_cache()
    if not examples:
        raise ValueError("Confirmed routes did not contain a reproducible teaching example")
    sha=t.c.gzip_write(t.OUT/"teaching-sequences.json.gz",examples)
    t.store.freeze(t.OUT/"teaching-sequences.json",dict(protocol_sha256=digest,archive_sha256=sha,
        trajectories=len(examples),supervised_decisions=sum(len(e["actions"]) for e in examples),
        direction_counts=Counter(e["direction"] for e in examples),source_cases=sorted({e["case"] for e in examples})))
    print("Exported",len(examples),"verified teaching sequences",flush=True)


if __name__=="__main__":
    main()
