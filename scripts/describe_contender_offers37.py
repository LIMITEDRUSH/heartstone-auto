"""Relate previously renewed first-place prefixes to actual legal special-card offers in fitting trajectories."""
import argparse
from collections import Counter
from pathlib import Path

import prepare_reverse_recruit37 as course
import train_native_iql37 as offline

np, L, c, mix, r, store = offline.np,offline.L,offline.c,offline.mix,offline.r,offline.store
IDS = ("BG37_Giant_306","BG34_PreMadeChamp_022")
OUT = course.OUT/"historical-offers"


def summarize():
    cat=course.order.study.inputs()[1]
    cardsets={name:{k for k,v in cat.cards.items() if (v.get("normal_id") or v["id"])==name} for name in IDS}
    prefix_counts={}
    opportunity={}
    for s in course.SEEDS:
        counter={k:Counter() for k in ("winner","sibling")}
        for receipt in (course.prefixes.OUT/str(s)).glob("prefixes-*.json"):
            ref=mix.read(receipt)
            path=Path(ref["path"])
            offline.checked(path,ref["sha256"])
            for arm,entries in c.read_gz(path).items():
                for g in entries:
                    role="winner" if arm==g["pair"]["winner"] else "sibling"
                    counter[role]["assigned"]+=1
                    if not g["reached"]:continue
                    counter[role]["reached"]+=1
                    owned={card+1 for card,_,_ in g["board"]}
                    for name,cards in cardsets.items():counter[role][name]+=bool(owned&cards)
                    counter[role]["both"]+=all(owned&cards for cards in cardsets.values())
        prefix_counts[str(s)]=counter
        measurements={name:Counter() for name in IDS}
        for i in offline.FIT:
            if course.base.paused():return
            with offline.shard(s,i,"actor") as d:
                ids=d["ids"]
                lane=d["lane"]
                action=d["action"].astype(int)
                mask=np.unpackbits(d["mask"],axis=1,count=L.N_ACTIONS)[:,L.A_CHOOSE:L.A_PLAY].astype(bool)
            lo,hi=L.C["choice"]
            choices=ids[:,lo-L.C["board"][0]:hi-L.C["board"][0]]
            for name,cards in cardsets.items():
                stats=measurements[name]
                cardlist=list(cards)
                visible=np.isin(choices,cardlist)&mask
                eligible=visible.any(1)
                take=(action>=L.A_CHOOSE)&(action<L.A_PLAY)&visible[np.arange(len(action)),np.clip(action-L.A_CHOOSE,0,hi-lo-1)]
                on_board=np.isin(ids[:,:L.N_BOARD],cardlist).any(1)
                stats["all_fitting_openings"]+=32
                for h in np.unique(lane[eligible]):
                    same=lane==h
                    menu=np.flatnonzero(same&eligible)
                    purchased=np.flatnonzero(same&take)
                    stats["offered"]+=1
                    stats["took_first_offer"]+=int(take[menu[0]])
                    stats["took_ever"]+=bool(len(purchased))
                    if len(purchased):stats["same_card_visible_on_board_after_take"]+=bool(on_board[(np.arange(len(lane))>purchased[0])&same].any())
        opportunity[str(s)]=measurements
    store.freeze(OUT/"results.json",dict(code=r.train.sha(Path(__file__)),source=r.train.sha(offline.OUT/"data-lock.json"),
        prefix_evidence=r.train.sha(course.prefixes.OUT/"results.json"),visible_card_indices={k:sorted(v) for k,v in cardsets.items()},
        prefixes=prefix_counts, elective_offers=opportunity,scope="Exploratory. These two cards were selected after inspecting "
        "the existing 54 first-discordant opening pairs; their presence in the T11 board is not a causal card payoff. "
        "Prefix denominators include non-survivors with reached listed separately. The second panel uses every "
        "ordinary/sustained stochastic fitting trajectory in the existing offline corpus (earlier eight fitting blocks "
        "already inspected). Count exact public, legal selectable choices and the learner's actual acceptance. "
        "Card identity later visible on own board is not an entity-level causal follow-through. These counts describe "
        "these behavior policies, not a guarantee about any new learned actor, all acquisition routes or late-game strength. "
        "No new simulations, protected sources, action labels or phase-gate changes."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    offline.torch.set_num_threads(1)
    summarize()
