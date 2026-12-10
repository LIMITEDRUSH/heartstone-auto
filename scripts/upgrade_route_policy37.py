"""Visible-information recruit plans for the 37.2 upgrade experiment."""
import re

import numpy as np

import build_operations_foundation37 as foundation


L, recruit = foundation.L, foundation.recruit
ROWS, CARDS = recruit._rows, recruit._cards
PROFILES = ("balanced","growth")
HORIZON = {"balanced":4,"growth":5}


def card_traits(catalog):
    traits={}
    for key,card in catalog.cards.items():
        text=card["text"].lower()
        tags={
            "battlecry":"battlecry" in text,"deathrattle":"deathrattle" in text,"rally":"rally" in text,
            "end":"end of your turn" in text,"start":"start of your turn" in text,
            "spell":"tavern spell" in text,"cast":"cast" in text,
            "magnetic":"magnetic" in text,"summon":"summon" in text,
            "economy":bool(re.search(r"get .*gold|cost[s]? \(|tavern coin|free refresh|reduce the cost",text)),
            "persist":(catalog.growth[key] or "this game" in text or "permanently" in text),
            "mission":"mission:" in text,"buff":("+" in text or "gain" in text or "double" in text),
        }
        traits[key]=(frozenset(card["races"])-{"ALL"}, tags, text)
    return traits


def potential(key, others, hand, traits, catalog):
    races,tags,text=traits[key]
    allies=[traits[x] for x in others if x]
    hand_cards=[traits[x] for x in hand if x]
    same=sum(bool(races & r) for r,_,_ in allies)
    same_hand=sum(bool(races & r) for r,_,_ in hand_cards)
    base=0.0
    if tags["persist"] and tags["buff"]:
        if tags["start"] or tags["end"]:
            base=4.0+min(4,same)
        elif tags["deathrattle"] or tags["rally"]:
            base=2.0+min(4,same+sum(t["rally"] for _,t,_ in allies))
        else:
            base=1.0+min(7,1.4*same+2.0*same_hand)
            if "battlecry" in text and any(t["battlecry"] for _,t,_ in allies+hand_cards):
                base+=2.0
            if tags["spell"] and any(t["spell"] or t["cast"] for _,t,_ in allies+hand_cards):
                base+=2.0
    if foundation.old.card_plan(catalog,key,others):
        base=max(base,5.0+min(4,same))
    # Full-board quests, triples and economy matter below the upgrade.
    if tags["mission"] and ("full" in text or "7 minions" in text or "7 friendly" in text):
        base=max(base,6.0 if len(allies)>=4 else 2.0)
    if tags["economy"]:
        base+=2.5
    return base


def play_positions(hand_slot, mask):
    base=L.A_PLAY+hand_slot*L.N_POS
    return base+np.flatnonzero(mask[base:base+L.N_POS])


def slot_quality(row, key, board, hand, catalog, traits, scale):
    immediate=recruit._minion_score(row,key,catalog,board)
    future=potential(int(key),board,hand,traits,catalog)
    return float(immediate+scale*future), future


def choose_action(f,cards,mask,scores,catalog,traits,profile,state,allow_upgrade):
    """Choose from current observation only; no simulator, seed, or future is passed."""
    proposed=int(scores.argmax())
    if not f[L.F["pending"][0]]:
        return proposed,"resolve_visible_choice"
    board,hand,shop=(CARDS(cards,z) for z in ("board","hand","shop"))
    b,h,s=(ROWS(f,z) for z in ("board","hand","shop"))
    size=int(np.count_nonzero(board))
    turn,tier,gold=(recruit._int(f[i],q) for i,q in ((0,20),(10,6),(7,10)))
    price=recruit._int(f[11],10)
    life=recruit._int(f[5],40)+recruit._int(f[6],20)
    scale=(0.55 if life<=15 else 1.15) if profile=="balanced" else (0.85 if life<=15 else 1.75)
    power=sum(recruit._int(row[1],10)+recruit._int(row[2],10) for key,row in zip(board,b,strict=True) if key)
    if proposed==L.A_UPGRADE:
        alternative=scores.copy()
        alternative[L.A_UPGRADE]=-np.inf
        proposed=int(alternative.argmax())
    sales=[]
    for j,key in enumerate(board):
        if key and mask[L.A_SELL+j]:
            strength,future=slot_quality(b[j],int(key),np.delete(board,j),hand,catalog,traits,scale)
            races,tags,_=traits[int(key)]
            # Preserve unusual catalysts and full-board payoffs.
            strength+=2.0*tags["mission"]+1.0*tags["rally"]+1.0*bool(races)
            sales.append((strength,L.A_SELL+j,int(key)))
    weak=min(sales,default=(float("inf"),None,0))
    playable=[]
    for i,key in enumerate(hand):
        if not key or not h[i,1]:
            continue
        legal=play_positions(i,mask)
        quality,future=slot_quality(h[i,9:],int(key),board,np.delete(hand,i),catalog,traits,scale)
        if len(legal) and size<L.N_BOARD:
            # Keep truly targeted card actions on the model's legal target when it offers one.
            action=proposed if proposed in legal else int(legal[-1])
            playable.append((quality,action,int(key),future))
        elif size==L.N_BOARD and not traits[int(key)][1]["magnetic"]:
            playable.append((quality,None,int(key),future))
    if size<L.N_BOARD and playable:
        _,a,_,fut=max(playable,key=lambda x:(x[0],-x[1]))
        return a, "play_engine" if fut>=4.5 else "field_minion"
    if size==L.N_BOARD and playable and weak[1] is not None:
        quality,_,target,fut=max(playable,key=lambda x:x[0])
        if quality>=weak[0]+(3.5 if fut>=4.5 else 5.0):
            if fut>=4.5:
                safe=foundation.clear_slot(f,cards,mask,catalog,target)
                if safe is not None:
                    return safe,"clear_engine_slot"
            elif life>=12 or quality>=weak[0]+8:
                return weak[1],"replace_weak_unit"
    if L.A_MAGNETIZE<=proposed<L.A_MOVE:
        return proposed,"attach_component"
    if L.A_PLAY<=proposed<L.A_MAGNETIZE and not h[(proposed-L.A_PLAY)//L.N_POS,1]:
        return proposed,"cast_visible_spell"

    buys=[]
    for i,key in enumerate(shop):
        if not key or not s[i,1] or not mask[L.A_BUY+i]:
            continue
        quality,future=slot_quality(s[i,9:],int(key),board,hand,catalog,traits,scale)
        copies=int((board==key).sum()+(hand==key).sum())
        third=copies>=2 and not s[i,14]
        quality+=12.0*third+2.5*(copies==1)
        if size<L.N_BOARD or third or quality>=weak[0]+4:
            buys.append((quality,L.A_BUY+i,int(key),future,third))
    choice=max(buys,key=lambda x:(x[0],-x[1]),default=None)
    strong_offer=bool(choice and (choice[3]>=6.0 or choice[4]))
    affordable_room=gold-price
    if allow_upgrade and tier<4 and mask[L.A_UPGRADE] and not state["leveled"] and size>=5:
        safe=life>= (25 if profile=="balanced" else 20) and power>=turn*(8 if tier>=2 else 5)
        curve=(tier==1 and turn>=6) or (tier==2 and turn>=7) or (tier==3 and turn>=9)
        if curve and safe and (price==0 or affordable_room>=3) and not strong_offer:
            return L.A_UPGRADE,"advance_with_reserve"
    if choice:
        return choice[1],"buy_engine" if choice[3]>=4.5 else "buy_stabilizer"
    if L.A_BUY<=proposed<L.A_SELL and not s[proposed-L.A_BUY,1]:
        return proposed,"buy_visible_spell"
    if mask[L.A_REFRESH] and gold>=4 and state["refreshes"]<(2 if profile=="growth" else 1):
        return L.A_REFRESH,"search_with_purchase_reserve"
    if not state["positioned"] and proposed>L.A_MOVE:
        return proposed,"position_for_combat"
    if proposed not in (L.A_REFRESH,L.A_FREEZE,L.A_UPGRADE) and not L.A_SELL<=proposed<L.A_ACTIVATE:
        return proposed,"legal_model_fallback"
    return (L.A_END,"conserve_position") if mask[L.A_END] else (proposed,"legal_model_fallback")
