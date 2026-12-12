"""Measure post-investment shop offers which are one gold beyond the current legal menu."""
import argparse
from collections import Counter
import json
from pathlib import Path

from prepare_purchase_horizon37 import DATA, L, ROOT, SEEDS, catalog, digest, frozen, native, np, read, slots

OUT=ROOT/"sale-financed-purchase-v1"


def run():
    frozen(OUT/"coverage-protocol.json",dict(code=digest(Path(__file__)),archive=digest(DATA/"data-lock.json"),
        question="The earlier exchange policies used a minion already in hand or a currently affordable offer. Can "
        "a real sale instead unlock an unavailable higher-tier purchase after an earlier positive-price upgrade? "
        "This targets an economic sequence where the initial legal action mask excludes the desired purchase.",
        sample="All original fitting blocks of both native archives. After the first prior positive-price elective "
        "upgrade, T5..12 ordinary decision with END and at least two legal board sales, fewer than ten visible hand "
        "items, no legal hand-page flip. A currently unbuyable positive-price shop minion not present by base identity "
        "in visible board/hand, unique by that identity in this market, costs exactly one more than current own gold "
        "and its printed tier exceeds the tier BEFORE the first actual positive-price upgrade. Use first such menu "
        "per turn; no requirement on the action taken or final rank. A higher-tier offer is not proof that the "
        "earlier payment caused it. Printed price is not an assumption about payment currency.",
        proof="For an actual observed sale at that menu check the next elective decision is the very next accepted "
        "action of the same learner in the same turn; exactly +1 public gold, same printed minion at same shop slot "
        "and price, now native buy legal. Count those actually bought immediately. Keep all non-sales, missing "
        "adjacencies and other cash changes separately. Counts are historical simulator support, not rank effects. "
        "To test a real full-game sale/hold comparison require each seed >=256 distinct opportunities, >=48 separate "
        "origins with verified +1 unlocks, and >=24 origins with an actual immediate linked purchase. Otherwise "
        "end this formulation without a training run. No held blocks, validation sources, sealed sources or simulation."))
    priors=read(DATA/"data-lock.json")
    base=catalog()
    tiers=np.zeros(len(base),int)
    for card in json.loads(native(True).catalog_json()):
        tiers[card["cid"]+1]=card["tier"] or 0
    allstats={}
    for s in SEEDS:
        stats=Counter()
        roots={k:set() for k in ("eligible","sale","end","unlocked","purchased")}
        matched=[]
        for block in range(1,129):
            if not block%8:continue
            if Path("E:/TavernGym-runs/policy-research/buy-head-v1/pause.requested").exists():return
            idx=DATA/str(s)/f"data-{block:03}.json"
            if digest(idx)!=priors["data"][f"{s}-{block}"]:raise ValueError("Original native block changed")
            ref=read(idx);file=ref["files"]["actor"];path=Path(file["path"])
            if not ref["fit"] or digest(path)!=file["sha256"]:raise ValueError("Bad training partition or native data")
            with np.load(path,allow_pickle=False) as d:
                f,ids,lane,at,act=(d[k] for k in ("f","ids","lane","at","action"))
                mask=np.unpackbits(d["mask"],axis=1,count=L.N_ACTIONS).astype(bool)
            turns=np.rint(f[:,0]*20).astype(int)
            gold=np.rint(f[:,7]*10).astype(int)
            board,hand,shop=(slots(ids,z) for z in ("board","hand","shop"))
            items=f[:,slice(*L.F["shop"])].reshape(len(f),-1,L.ITEM_F)
            prices=np.rint(items[:,:,2]*5).astype(int)
            possible=(f[:,L.F["pending"][0]]>0)&(turns>=5)&(turns<=12)&mask[:,L.A_END]&~mask[:,L.A_MOVE]
            possible&=(mask[:,L.A_SELL:L.A_ACTIVATE].sum(1)>=2)&((hand!=0).sum(1)<10)
            offered=(items[:,:,1]>0)&(prices>0)&(prices==gold[:,None]+1)&~mask[:,L.A_BUY:L.A_SELL]
            for h,root in enumerate(ref["ids"]):
                fees=np.flatnonzero((lane==h)&(act==L.A_UPGRADE)&(f[:,11]>0))
                if not len(fees):continue
                old_tier=round(float(f[fees[0],10])*6)
                used=set()
                for j in np.flatnonzero((lane==h)&possible&offered.any(1)):
                    t=int(turns[j])
                    if j<=fees[0] or t in used:continue
                    offers=base[shop[j]]
                    ours=set(base[board[j]])|set(base[hand[j]])
                    wanted=[int(p) for p in np.flatnonzero(offered[j]&(tiers[shop[j]]>old_tier))
                            if offers[p] not in ours and np.count_nonzero(offers==offers[p])==1]
                    if not wanted:continue
                    used.add(t);roots["eligible"].add(root);stats["eligible"]+=1
                    if act[j]==L.A_END:
                        roots["end"].add(root);stats["chose_end"]+=1
                    if not L.A_SELL<=act[j]<L.A_ACTIVATE:
                        stats["did_not_sell"]+=1
                        continue
                    stats["sold"]+=1;roots["sale"].add(root)
                    k=j+1
                    if k==len(lane) or lane[k]!=h or at[k]!=at[j]+1 or turns[k]!=t:
                        stats["no_adjacent_same_turn"]+=1
                        continue
                    if gold[k]-gold[j]!=1:
                        stats["other_cash_change"]+=1
                        continue
                    now=[p for p in wanted if shop[j,p]==shop[k,p] and prices[j,p]==prices[k,p] and mask[k,L.A_BUY+p]]
                    if not now:
                        stats["no_same_slot_newly_legal"]+=1
                        continue
                    stats["unlocked"]+=1;roots["unlocked"].add(root)
                    bought=int(act[k])-L.A_BUY in now
                    if bought:
                        stats["immediately_bought"]+=1;roots["purchased"].add(root)
                    matched.append([root,block,int(at[j]),t,int(act[j]),int(act[k]),int(gold[j]),wanted,now])
        counts={k:len(v) for k,v in roots.items()}
        ok=counts["eligible"]>=256 and counts["unlocked"]>=48 and counts["purchased"]>=24
        frozen(OUT/f"linked-{s}.json",matched)
        allstats[s]=dict(planned_fit_roots=3584,menus=dict(stats),roots=counts,eligible=ok)
    frozen(OUT/"coverage.json",dict(seeds=allstats,entry=all(x["eligible"] for x in allstats.values()),new_native_games=0))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
