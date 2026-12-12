"""Track the investment and recruit follow-through of the four existing ordinary reference actors."""
from collections import Counter
import gzip
import json
from pathlib import Path

import update_operating_references37 as ref


def summarize(games):
    first_turn=Counter();first_cost=Counter();reached=Counter();conversion={};ordered=0;cont=0
    tiers={i:[] for i in range(1,7)}
    for g in games:
        actions=g["actions"];ends=g["end_turn"]
        tiers_seen=[e["tier"] for e in ends]
        if len(ends)!=actions.count(0):raise ValueError("Missing recorded recruit close")
        paid=[u for u in g["upgrades"] if u["price"]>0]
        if not all(actions[u["decision"]]==3 for u in g["upgrades"]):raise ValueError("Payment attribution shifted")
        if paid:
            u=paid[0];first_turn[u["turn"]]+=1;first_cost[u["price"]]+=1
            after=actions[u["decision"]+1:]
            buy=next((j for j,a in enumerate(after) if 8<=a<16),None)
            ordered+=int(buy is not None and any(46<=a<196 for a in after[buy+1:]))
            cont+=any(e["turn"]>=u["turn"]+2 for e in ends)
        for tier in tiers:
            t=next((e["turn"] for e in ends if e["tier"]>=tier),None)
            if t is not None:tiers[tier].append((t,g["placement"]))
        reached[max(tiers_seen,default=0)]+=1
    for tier,values in tiers.items():
        conversion[tier]=dict(games=len(values),first_arrival=dict(Counter(t for t,_ in values)),
                              first=sum(r==1 for _,r in values),top4=sum(r<=4 for _,r in values),
                              eighth=sum(r==8 for _,r in values))
    return dict(games=len(games),first_payment_by_turn=dict(first_turn),first_payment_by_price=dict(first_cost),
                distinct_paid=sum(first_turn.values()),peak_at_recorded_end=dict(reached),reached_tier_at_end=conversion,
                bought_then_later_played_or_magnetized_after_first_paid=ordered,ended_two_rounds_after_first_paid=cont)


def main():
    manifest=json.loads((ref.OUT/"inputs.json").read_bytes())["panels"]
    groups={k:[] for k in ref.ACTORS}
    for name,files in manifest.items():
        for rel,sha in files.items():
            path=ref.BASE/name/"normal"/rel
            if ref.digest(path)!=sha:raise ValueError("Changed frozen reference")
            arm=rel.split("/")[0];label=arm if name==ref.PANELS[0] else "-".join(reversed(arm.split("-")))
            groups[label].extend(json.loads(gzip.decompress(path.read_bytes())))
    for rows in groups.values():
        if len(set(g["native_seed"] for g in rows))!=1536:raise ValueError("Lost reference origins")
    ref.freeze(ref.OUT/"progression.json",dict(driver=ref.digest(Path(__file__)),inputs=ref.digest(ref.OUT/"inputs.json"),
        interpretation="All counts use actual accepted own actions and observed voluntary or native-forced EndTurn traces. Peak is tier at a recorded close; an earlier death can omit a final tier change. Buy then later play preserves temporal order only; target identity and profitability are not inferred. Conditional placements among those reaching a tier are survival-selected and do not estimate the effect of an upgrade. Original native tapes retain source association.",
        by_actor={k:summarize(v) for k,v in groups.items()}))


if __name__=="__main__":main()
