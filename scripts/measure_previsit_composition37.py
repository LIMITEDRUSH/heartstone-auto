"""Measure legal ways to change one's tribal mix before the next public seasonal visit."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from describe_reverse_warbands37 import ROOT, digest, frozen, read
from check_reflector_origin37 import native

native(True)
sys.path.insert(0,str(Path.home()/".local/share/heartstone-stage-a/bg-tavern-agent"))
from bgagent import layout as L

DATA=ROOT/"native-implicit-value-v1"
OUT=ROOT/"previsit-composition-v1"
DRAGON=2
RACES=11
WINDOW={4:6,5:6,7:9,8:9}


def inventory(f):
    start=L.F["global"][1]-RACES
    lobby=f[start:start+RACES]>0
    board=f[slice(*L.F["board"])].reshape(-1,L.MINION_F)
    hand=f[slice(*L.F["hand"])].reshape(-1,L.ITEM_F)
    types=slice(-RACES-2,-2)
    counts=board[:,types].sum(0)+(hand[:,types]*hand[:,1,None]).sum(0)
    return lobby,counts


def choices(f,mask,action):
    if not L.A_BUY<=action<L.A_SELL or not f[L.F["pending"][0]]: return []
    turn=round(20*float(f[0]))
    if turn not in WINDOW: return []
    shop=f[slice(*L.F["shop"])].reshape(-1,L.ITEM_F)
    item=shop[action-L.A_BUY]
    race=slice(-RACES-2,-2)
    if not item[1] or item[race][DRAGON] or item[2]<=0: return []
    options=np.flatnonzero((shop[:,1]>0)&(shop[:,race][:,DRAGON]>0)&(shop[:,2]==item[2])&mask[L.A_BUY:L.A_SELL])
    if not len(options): return []
    lobby,counts=inventory(f)
    if not lobby[DRAGON]: return []
    others=lobby.copy()
    others[DRAGON]=False
    if not others.any(): return []
    def margin(cnt): return cnt[DRAGON]-cnt[others].max()
    default=counts+item[race]
    before=margin(default)
    need=2 if WINDOW[turn]==6 else 3
    alternatives=[]
    for slot in options:
        after=counts+shop[slot,race]
        reach_lead=before<=0 and margin(after)>before and margin(after)>=0
        cross=default[DRAGON]<need<=after[DRAGON]
        if reach_lead or cross:
            alternatives.append(int(slot)+L.A_BUY)
    return alternatives


def measure(seed,fit_ids,manifest,lookup):
    all_ids=set()
    totals={str(t):Counter() for t in (6,9)}
    records=[]
    for i in fit_ids:
        idx=DATA/str(seed)/f"data-{i:03}.json"
        if digest(idx)!=manifest["data"][f"{seed}-{i}"]: raise ValueError("Data receipt changed")
        ref=read(idx)
        if not ref["fit"]: raise ValueError("Held record outside study")
        file=ref["files"]["actor"]
        p=Path(file["path"])
        if digest(p)!=file["sha256"]: raise ValueError("Native rows changed")
        with np.load(p,allow_pickle=False) as d:
            f,ids,lanes,act=d["f"],d["ids"],d["lane"],d["action"].astype(int)
            mask=np.unpackbits(d["mask"],axis=1,count=L.N_ACTIONS).astype(bool)
        turns=np.rint(f[:,0]*20).astype(int)
        if set(ref["ids"])&all_ids: raise ValueError("Repeated native opening")
        all_ids.update(ref["ids"])
        by_lane=[{6:[],9:[]} for _ in ref["ids"]]
        buys=np.flatnonzero(np.isin(turns,list(WINDOW)) & (act>=L.A_BUY)&(act<L.A_SELL))
        for j in buys:
            a=choices(f[j],mask[j],act[j])
            if a:
                by_lane[lanes[j]][WINDOW[turns[j]]].append(int(j))
        lo,hi=L.C["choice"]
        slots=ids[:,lo-L.C["board"][0]:hi-L.C["board"][0]]
        for visit in (6,9):
            where=(turns==visit)&(f[:,L.F["pending"][0]+8]>0)
            shown=np.isin(slots,lookup[visit])&mask[:,L.A_CHOOSE:L.A_PLAY]
            for h,root in enumerate(ref["ids"]):
                stat=totals[str(visit)]
                stat["origins"]+=1
                yes=bool(by_lane[h][visit])
                j=by_lane[h][visit][0] if yes else None
                in_visit=(lanes==h)&where
                offered=bool(shown[in_visit].any())
                stat["logged_elective_visit"]+=bool(in_visit.any())
                stat["target_visible_legal"]+=offered
                stat["earlier_buy_alternative"]+=yes
                stat["eligible_and_visit"]+=yes and bool(in_visit.any())
                stat["eligible_and_later_target"]+=yes and offered
                stat["decisions"]+=len(by_lane[h][visit])
                if yes:
                    records.append(dict(native=root,block=i,visit=visit,first_turn=int(turns[j]),
                        changes=len(by_lane[h][visit]),logged_visit=bool(in_visit.any()),original_offer=offered))
    if len(all_ids)!=32*len(fit_ids): raise ValueError("Incomplete fitting roots")
    return dict(totals={k:dict(v) for k,v in totals.items()},opportunities=records)


def run():
    if L.MINION_F!=34 or L.ITEM_F!=43 or L.F["global"]!=(0,53): raise ValueError("Wrong 37.2 observation")
    fit_ids=read(DATA/"training-protocol.json")["fit_blocks"]
    prior=ROOT/"reverse-recruit-v1/historical-offers/results.json"
    lookup=read(prior)["visible_card_indices"]
    frozen(OUT/"coverage-protocol.json",dict(code=digest(Path(__file__)),data=digest(DATA/"data-lock.json"),
        old_offers=digest(prior),warbands=digest(ROOT/"reverse-recruit-v1/warbands/results.json"),blocks=fit_ids,
        question="Actual opportunities to alter a normal minion purchase before scheduled T6/T9 visits, distinct "
        "from changing decisions once special offers are on screen. Require >=64 independent original normal roots "
        "per generator with an opportunity in the same visit window to investigate a conditional policy there. "
        "T4/5 or T7/8, no pending action, active Dragon lobby, actual positive-price non-dragon purchase and legal "
        "same-posted-price dragon purchase. Using current visible board and hand including multi-type cards, adding "
        "the alternative to that inventory would cross the 2/3 count threshold or improve a non-leading type to "
        "at least tied for lead, compared with adding the original pick. These are nominal count changes before "
        "triples or subsequent plays. Hero exceptions, tied random selections, future purchases and survivorship "
        "prevent interpreting this as a guaranteed offer or a gain. Report all normal fitting openings, elective "
        "seasonal visits and actual unique legal target offers. No held blocks, simulations or labels."))
    lock=read(DATA/"data-lock.json")
    found={str(s):measure(s,fit_ids,lock,{6:lookup["BG37_Giant_306"],9:lookup["BG34_PreMadeChamp_022"]}) for s in (19001,29003)}
    windows=[t for t in (6,9) if all(v["totals"][str(t)]["earlier_buy_alternative"]>=64 for v in found.values())]
    frozen(OUT/"coverage.json",dict(seeds=found,supported_windows=windows))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
