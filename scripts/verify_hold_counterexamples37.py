"""Retest native decisions to keep tier one against the strongest screened upgrade route."""
from itertools import product

import report_upgrade_routes37 as report
import test_upgrade_routes37 as t


OUT=t.OUT/"hold-counterexamples"
FUTURES=tuple(range(201,217))


def choose(meta,screen):
    candidates=[]
    for m in meta["items"]:
        if m["group"]!="paid":
            continue
        label=m["id"]
        first=screen[label,t.SCREEN[0],"hold-model"]["events"][0]
        if first["kind"] not in ("buy","play","sell") or not first.get("card"):
            continue
        rivals=[a for a in t.ARMS if a.startswith("up-")]
        best=min(rivals,key=lambda a:t.np.mean([screen[label,f,a]["placement"] for f in t.SCREEN]))
        delta=t.pair_delta(screen,label,"hold-model",best,t.SCREEN)
        if delta.mean()>=0.25 and (delta>0).sum()>=2:
            candidates.append(dict(id=label,opponent=best,screen_lead=float(delta.mean()),first=first))
    return sorted(candidates,key=lambda m:(-m["screen_lead"],m["id"]))[:2]


def run():
    engine,bank,catalog,paths,digest=t.items_and_bank()
    titles={c["id"]:c["name"] for c in catalog.cards.values()}
    t.torch.set_num_threads(2)
    protocol=dict(primary_protocol_sha256=digest,driver_sha256=t.store.FINGERPRINT(t.Path(__file__)),
                  selection="Use only paid roots where the native keep-tier action is a real buy, play or sale. "
                            "Compare frozen-model hold with the best screened upgrade route. Require positive "
                            "discovery effect of at least 0.25 and two wins; at most two per weight.",
                  futures=list(FUTURES), validation="Fresh pair, at least 0.5 place estimated lead and paired 95% "
                  "interval above zero, both half-batch means positive. Terminal placement; report first count.")
    t.store.freeze(OUT/"protocol.json",protocol)
    results=[]
    for seed in t.MODELS:
        meta,screen,_,_=report.tree(seed,digest)
        selected=choose(meta,screen)
        t.store.freeze(OUT/f"selection-{seed}.json",selected)
        if not selected:
            continue
        archive=t.c.read_gz(t.OUT/f"states-{seed}.json.gz")
        lookup={m["id"]:m for m in meta["items"]}
        model=t.c.load_policy(paths[seed][0],"cuda")
        for j,x in enumerate(selected):
            m=lookup[x["id"]]
            cases=list(product([m],FUTURES,("hold-model",x["opponent"])))
            want=dict(protocol_sha256=t.store.FINGERPRINT(OUT/"protocol.json"),identity=x["id"],rows=len(cases))
            filename=OUT/"raw"/f"{seed}-{j:02d}.json.gz"
            rows=t.replay_shard(filename,want,lambda:t.terminal_routes(engine,model,bank,catalog,archive,cases))
            index=t.index_pairs(rows)
            effect=t.pair_delta(index,x["id"],"hold-model",x["opponent"],FUTURES)
            pair=report.ops.interval(effect)
            qualified=bool(pair["mean"]>=0.5 and pair["ci95"][0]>0 and effect[:8].mean()>0 and effect[8:].mean()>0)
            positions={a:[index[x["id"],f,a]["placement"] for f in FUTURES] for a in ("hold-model",x["opponent"])}
            results.append(dict(**x,passed=qualified, effect=pair,positions=positions,root=m["root"]))
            print(x["id"],pair,"passed" if qualified else "unresolved",flush=True)
        del model
        t.torch.cuda.empty_cache()
    data=dict(results=results,validated=sum(r["passed"] for r in results),
              count=sum(len(v) for r in results for v in r["positions"].values()))
    t.store.save_json(OUT/"summary.json",data)
    lines=["# 付费升本的留本反例", "",
           "从主试验的付费局面中选自然做出买、卖或出牌的原模型留本路线。"
           "与筛选时表现最好的升本路线比较，再启用 16 组原试验未用过的配对随机流。",
           "", "| 局面 | 留本起手 | 升本对照 | 留本领先名次及配对 95% 区间 | 第一，留本 / 升本 | 资格 |",
           "|---|---|---|---|---|---|"]
    for r in results:
        act=report.ops.display_action(r["first"],titles)
        lines.append(f"| {r['id']} | {act} | {report.LABELS[r['opponent']]} | {report.ops.formatted(r['effect'])} | "
                     f"{r['positions']['hold-model'].count(1)} / {r['positions'][r['opponent']].count(1)} | "
                     f"{'通过' if r['passed'] else '待定'} |")
    lines+=["","[锁定协议](protocol.json) · [逐项成绩](summary.json) · [逐局数据](raw/)"]
    (OUT/"RESULTS.zh-CN.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Verified",data["count"],"counterexample continuations.",flush=True)


if __name__=="__main__":
    run()
