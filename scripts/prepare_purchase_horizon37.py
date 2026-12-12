"""Extract real purchases and their two-round outcomes from existing 37.2 native trajectories."""
import argparse
from collections import Counter
import json
from pathlib import Path

from measure_previsit_composition37 import DATA, L, ROOT, digest, frozen, native, np, read

OUT = ROOT / "purchase-horizon-v1"
RUN = Path("E:/TavernGym-runs/policy-research") / OUT.name
SEEDS = (19001, 29003)
TURNS = tuple(range(4, 11))


def catalog():
    entries = json.loads(native(True).catalog_json())
    by_id = {c["id"]: c["cid"] + 1 for c in entries}
    base = np.zeros(max(by_id.values()) + 1, dtype=np.int32)
    for c in entries:
        base[c["cid"] + 1] = by_id[c.get("normal_id") or c["id"]]
    return base


def protocol():
    frozen(OUT/"protocol.json", dict(adapter=digest(Path(__file__)),
        learner=digest(Path(__file__).with_name("learn_purchase_horizon37.py")),
        data=digest(DATA/"data-lock.json"), fit=list(i for i in range(1,129) if i%8), hold=list(range(8,129,8)),
        design="Use all 4096 pre-existing normal 185-library training starts per generating seed, "
        "one first eligible logged ordinary minion purchase per learner per T4..10. Positive posted price; "
        "another legal minion at that price with distinct base ID; chosen base not currently visible in own hand or board. "
        "Use the actions actually taken. Missing T+2 ordinary observations remain an explicit target class. "
        "These old simulator hold blocks were previously exposed to other research; no independent evaluation claim.",
        target="At first recorded elective ordinary observation on exactly T+2 in the same native lane: "
        "was this printed base on board, absent from board, or was no such observation available? Normal and golden map "
        "to the same base, replacement or reacquisition is possible. Secondary conditional target: "
        "asinh((other units' visible attack+HP at endpoint minus all current board attack+HP)/40), excluding every "
        "endpoint copy of the purchased base. Other-unit change may include different units, combat and any later choices. "
        "Occurrence or growth is neither the causal effect of buying nor a utility/preference label.",
        inputs="Current learner globals, visible board and visible hand, plus the chosen shop item's actual public features "
        "and printed ID. No chosen slot number, outcome, source, evaluator, step count, future or terminal rank in predictors. "
        "Input has two towers, state and prospective card. They can be recomputed for any visible alternative before buying.",
        contrast="Both predictors have equal parameters, matched cold initialization and identical root-weighted updates. "
        "Both have a non-linear state tower, card tower and additive logits. One also uses elementwise state-by-card "
        "products, the other equally many additive within-tower square terms. This tests contextual card discrimination "
        "beyond general state and marginal card effects. Eight epochs, batches 256, AdamW .001 wd .001, norm clip 2, "
        "3-class CE plus 0.25 conditional smooth-L1 for other units. One final endpoint; no tuning on held blocks.",
        gate="Require each seed >=256 contributing held roots and >=64 paid-before-purchase roots. For each seed "
        "root-equal held 3-class NLL gain >=.01 and conditional other-unit MSE reduction >=2% vs additive control; "
        "both paired opening bootstrap lower bounds positive (97.5% intervals). Only a pass warrants testing "
        "this representation in full native outcome-optimized policy learning. Never directly reward or recommend "
        "a retained purchase. No simulations, no validation sources or sealed sources in this stage."))


def slots(ids, zone):
    a, b = L.C[zone]
    return ids[:, a-L.C["board"][0]:b-L.C["board"][0]]


def extract(seed, i, lock, base):
    ref = DATA / str(seed) / f"data-{i:03}.json"
    if digest(ref) != lock["data"][f"{seed}-{i}"]:
        raise ValueError("Changed native decision receipt")
    meta = read(ref)
    actor = meta["files"]["actor"]
    path = Path(actor["path"])
    if digest(path) != actor["sha256"] or bool(i%8) != meta["fit"]:
        raise ValueError("Changed raw public data or partition")
    with np.load(path, allow_pickle=False) as d:
        f, ids, lanes, at, action = (d[k] for k in ("f", "ids", "lane", "at", "action"))
        mask = np.unpackbits(d["mask"], axis=1, count=L.N_ACTIONS).astype(bool)
    turn = np.rint(f[:,0]*20).astype(int)
    ordinary = f[:,L.F["pending"][0]] > 0
    board = f[:,slice(*L.F["board"])].reshape(len(f), L.N_BOARD, L.MINION_F)
    hand = f[:,slice(*L.F["hand"])].reshape(len(f), -1, L.ITEM_F)
    shop = f[:,slice(*L.F["shop"])].reshape(len(f), -1, L.ITEM_F)
    board_ids, hand_ids, shop_ids = (slots(ids,k) for k in ("board","hand","shop"))
    body = np.rint(board[:,:,1:3]*10).sum(2)
    if not np.array_equal(board_ids!=0, board[:,:,0]>0):
        raise ValueError("Visible board IDs do not match occupied slots")
    counts = Counter(roots=len(meta["ids"]))
    rows, positions, labels, outcomes, paid = [], [], [], [], []
    for lane in range(len(meta["ids"])):
        ours = np.flatnonzero(lanes==lane)
        first = {t: int(where[0]) for t in range(6,13)
                 if len(where := ours[(turn[ours]==t) & ordinary[ours]])}
        fees = ours[(action[ours]==L.A_UPGRADE) & (f[ours,11]>0)]
        picked = set()
        for j in ours[np.isin(turn[ours],TURNS) & ordinary[ours] & (action[ours]>=L.A_BUY) & (action[ours]<L.A_SELL)]:
            t = int(turn[j])
            p = int(action[j])-L.A_BUY
            item = shop[j,p]
            if not mask[j,int(action[j])]:
                raise ValueError("Illegal historical shop purchase")
            if not item[1] or item[2]<=0:
                continue
            counts["regular_positive_minion_buys"] += 1
            chosen = base[shop_ids[j,p]]
            if not chosen:
                raise ValueError("Visible minion with no print identity")
            alternatives = (shop[j,:,1]>0) & (shop[j,:,2]==item[2]) & mask[j,L.A_BUY:L.A_SELL]
            if not np.any(alternatives & (base[shop_ids[j]]!=chosen)):
                counts["no_distinct_legal_same_price"] += 1
                continue
            if np.any(base[board_ids[j]]==chosen) or np.any(base[hand_ids[j]]==chosen):
                counts["already_visible_in_inventory"] += 1
                continue
            if t in picked:
                counts["later_eligible_same_turn"] += 1
                continue
            picked.add(t)
            k = first.get(t+2)
            label, change = 0, 0.
            if k is not None:
                if at[k]<=at[j] or lanes[k]!=lanes[j]:
                    raise ValueError("Wrong two-turn endpoint")
                same = base[board_ids[k]]==chosen
                label = 2 if same.any() else 1
                change = np.arcsinh((body[k,~same].sum()-body[j].sum())/40.)
            counts[("endpoint_unobserved","absent","present")[label]] += 1
            rows.append(j)
            positions.append(p)
            labels.append(label)
            outcomes.append(change)
            paid.append(bool(len(fees) and fees[0]<j))
    ix = np.array(rows,dtype=int)
    pos = np.array(positions,dtype=int)
    # Provenance columns are outside the model's input contract.
    return dict(globals=f[ix,:L.F["board"][0]], board=board[ix], hand=hand[ix], item=shop[ix,pos],
        board_ids=board_ids[ix],hand_ids=hand_ids[ix],card=shop_ids[ix,pos],label=np.array(labels,np.int64),
        change=np.array(outcomes,np.float32),paid=np.array(paid,bool),at=at[ix],turn=turn[ix],lane=lanes[ix],
        root=np.array(meta["ids"],np.uint64)[lanes[ix]]), dict(counts)


def run():
    lock, base = read(DATA/"data-lock.json"), catalog()
    for seed in SEEDS:
        for i in range(1,129):
            if (RUN.parent/"buy-head-v1/pause.requested").exists():
                return
            receipt = OUT/str(seed)/f"block-{i:03}.json"
            if receipt.exists():
                continue
            data, counts = extract(seed,i,lock,base)
            path = RUN/str(seed)/f"block-{i:03}.npz"
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as fd:
                np.savez_compressed(fd,**data)
            tmp.replace(path)
            frozen(receipt,dict(source=lock["data"][f"{seed}-{i}"],fit=bool(i%8),counts=counts,
                file=dict(path=str(path),sha256=digest(path))))
    frozen(OUT/"data-lock.json",{f"{s}/{i}":digest(OUT/str(s)/f"block-{i:03}.json")
           for s in SEEDS for i in range(1,129)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","prepare"))
    args=p.parse_args()
    protocol()
    if args.mode=="prepare":
        run()
