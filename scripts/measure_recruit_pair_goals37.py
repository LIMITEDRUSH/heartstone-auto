"""Count actionable two-card goals in complete, previously collected native fitting trajectories."""
import argparse
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path

from describe_reverse_warbands37 import archive
from prepare_purchase_horizon37 import DATA, L, ROOT, SEEDS, TURNS, catalog, digest, frozen, np, read, slots

OUT=ROOT/"recruit-pair-goals-v1"
RUN=Path("E:/TavernGym-runs/policy-research")/OUT.name


def opportunity(board,hand,shop,items,legal,base):
    """Return every distinct, equally priced visible minion goal with two competing buy options."""
    owned=set(base[board])|set(base[hand])
    groups={}
    for slot in np.flatnonzero(legal & (items[:,1]>0) & (items[:,2]>0)):
        card=int(base[shop[slot]])
        if card and card not in owned:
            groups.setdefault(float(items[slot,2]),set()).add(card)
    return sorted({pair for cards in groups.values() if len(cards)>=3
                   for pair in combinations(sorted(cards),2)})


def block(seed,i,lock,base):
    idx=DATA/str(seed)/f"data-{i:03}.json"
    if digest(idx)!=lock["data"][f"{seed}-{i}"]:
        raise ValueError("Unrecognized native source")
    ref=read(idx)
    if not ref["fit"]:
        raise ValueError("Fitting openings only")
    fd=ref["files"]["actor"]
    path=Path(fd["path"])
    if digest(path)!=fd["sha256"]:
        raise ValueError("Native archive changed")
    with np.load(path,allow_pickle=False) as d:
        f,ids,lanes,act,at=(d[k] for k in ("f","ids","lane","action","at"))
        legal=np.unpackbits(d["mask"],axis=1,count=L.N_ACTIONS)[:,L.A_BUY:L.A_SELL].astype(bool)
    boards,hands,shops=(slots(ids,z) for z in ("board","hand","shop"))
    items=f[:,slice(*L.F["shop"])].reshape(len(f),-1,L.ITEM_F)
    ordinary=f[:,L.F["pending"][0]]>0
    turn=np.rint(f[:,0]*20).astype(int)
    records=[]
    for h,root in enumerate(ref["ids"]):
        own=np.flatnonzero(lanes==h)
        outcomes={t:int(w[0]) for t in range(6,13) if len(w:=own[(turn[own]==t)&ordinary[own]])}
        fees=own[(act[own]==L.A_UPGRADE)&(f[own,11]>0)]
        used=set()
        for j in own[ordinary[own]&np.isin(turn[own],TURNS)&(legal[own].sum(1)>=3)]:
            t=int(turn[j])
            if t in used:
                continue
            goals=opportunity(boards[j],hands[j],shops[j],items[j],legal[j],base)
            if not goals:
                continue
            used.add(t)
            # All feasible pairs are now defined, before reading any later move or board.
            k=outcomes.get(t+2)
            buys=own[(own>=j)&(turn[own]<=t+1)&(act[own]>=L.A_BUY)&(act[own]<L.A_SELL)]
            bought={int(base[shops[b,int(act[b])-L.A_BUY]]) for b in buys if items[b,int(act[b])-L.A_BUY,1]}
            completed=set(base[boards[k]])&bought if k is not None else set()
            successes=[g for g in goals if g[0] in completed and g[1] in completed]
            records.append(dict(root=root,lane=h,turn=t,at=int(at[j]),end_at=None if k is None else int(at[k]),
                paid_before=bool(len(fees) and fees[0]<j),offered=goals,acquired_and_fielded=successes))
    return records


def run():
    lock=read(DATA/"data-lock.json")
    frozen(OUT/"coverage-protocol.json",dict(code=digest(Path(__file__)),source=digest(DATA/"data-lock.json"),
        question="Can indexed native episodes teach a goal-conditioned sequence to assemble two specific available "
        "minion types, without depending on terminal victories? The old return-conditioned actor used desired rank "
        "and the warband mixture modeled composition but did not train a goal-conditioned recruit sequence.",
        opportunities="Every original FITTING block (outside each eighth). Per T4..10, first ordinary elective menu "
        "with at least three distinct positive-priced native legal minion types at the same quoted price, all absent "
        "from the currently visible board and hand. Enumerate all unordered pairs in qualifying price groups before "
        "looking at the actual action. Merge golden and normal printed types. At most one capture per root/round. "
        "Success requires actual minion BUY decisions for BOTH after capture through T+1, and BOTH types on the "
        "same first observed ordinary T+2 board. Later reacquisition, goldens and off-page items are possible. "
        "This label measures assembly of printed types, not ownership of the exact initial shop instances or "
        "the value of pursuing them. Missing endpoints counted explicitly. No future in the goal menu.",
        entry="Each generator needs >=1000 contributing fitting roots, >=128 distinct roots with an achieved pair "
        "and >=64 with both achieved and unachieved goal options at the very same menu; additionally >=64 distinct "
        "roots both paying before such a menu and executing a successful pair. Passing permits a matched learned "
        "skill test with requested goals assigned before outcomes on fresh native openings. Failing ends this "
        "recipe; do not lower support thresholds on these data. No validation/sealed reads or new games."))
    base=catalog()
    selected={}
    for seed in SEEDS:
        ids=set()
        stats=Counter()
        sets={k:set() for k in ("eligible","achieved","discriminating","paid_achieved")}
        for i in range(1,129):
            if not i%8:
                continue
            if (RUN.parent/"buy-head-v1/pause.requested").exists():
                return
            p=OUT/str(seed)/f"block-{i:03}.json"
            if not p.exists():
                rows=block(seed,i,lock,base)
                data=json.dumps(rows,separators=(",",":")).encode()
                file=RUN/str(seed)/f"block-{i:03}.json.gz"
                file.parent.mkdir(parents=True,exist_ok=True)
                tmp=file.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(data,mtime=0))
                tmp.replace(file)
                frozen(p,dict(source=lock["data"][f"{seed}-{i}"],file=dict(path=str(file),sha256=digest(file))))
            file=read(p)["file"]
            rows=archive(Path(file["path"]),file["sha256"])
            origins=set(read(DATA/str(seed)/f"data-{i:03}.json")["ids"])
            if len(origins)!=32 or ids&origins or any(v["root"] not in origins for v in rows):
                raise ValueError("Duplicated or mismatched native start")
            ids|=origins
            for v in rows:
                root=v["root"]
                sets["eligible"].add(root)
                good=len(v["acquired_and_fielded"])
                n=len(v["offered"])
                stats.update(menus=1,feasible_pairs=n,achieved_pairs=good,missing_endpoint_menus=v["end_at"] is None)
                if good:
                    sets["achieved"].add(root)
                    if good<n: sets["discriminating"].add(root)
                    if v["paid_before"]: sets["paid_achieved"].add(root)
        rates={k:len(x) for k,x in sets.items()}
        selected[seed]=dict(starts=len(ids),**stats,roots=rates,
            meets=all(rates[k]>=v for k,v in dict(eligible=1000,achieved=128,discriminating=64,paid_achieved=64).items()))
    frozen(OUT/"coverage.json",dict(seeds=selected,eligible=all(x["meets"] for x in selected.values()),new_native_games=0))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
