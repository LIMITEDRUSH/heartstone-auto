"""Use a single operating slot to play stranded Battlecries at a natural recruit ending."""
from collections import Counter

import economic_stage_policy37 as stages
import numpy as np

L = stages.L
LIMITS = (0, 1, 3)


class CardRoles:
    def __init__(self, catalog):
        size = max(catalog.cards)+1
        self.battlecry = np.zeros(size,bool)
        self.engine = np.zeros(size,bool)
        self.buff = np.zeros(size,bool)
        for cid, card in catalog.cards.items():
            text = card["text"].lower()
            self.battlecry[cid] = card["kind"]=="minion" and "battlecry:" in text
            self.engine[cid] = catalog.growth[cid] or ("trigger" in text and "twice" in text)
            self.buff[cid] = ("give" in text or "play" in text or "cast" in text or "gain" in text)


def body(units):
    return 10*np.maximum(0,units[:,1]+units[:,2])


def menu(f, ids, scores, roles):
    hand = f[slice(*L.F["hand"])].reshape(L.N_HAND,L.ITEM_F)
    board = f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
    b = ids[slice(*L.C["board"])]
    h = ids[slice(*L.C["hand"])]
    sell = np.isfinite(scores[L.A_SELL:L.A_ACTIVATE])
    full = (b!=0).all()
    unique = (h[:,None]==h).sum(1)==1
    payload = np.flatnonzero((hand[:,1]>0) & (hand[:,3]==0) & unique & roles.battlecry[h])
    if not full or not sell.any() or (hand[:,0]>0).sum()<3 or not len(payload):
        return None
    # Protect larger bodies, recurring effects and key combat abilities when opening a slot.
    values = np.log1p(body(board)) + 1.6*roles.engine[b] + .4*(board[:,9]+board[:,11]+board[:,17])
    weakest = int(np.argmin(np.where(sell,values,np.inf)))
    desirability = np.log1p(body(hand[:,9:])) + roles.buff[h] + .4*hand[:,13]*6
    incoming = int(h[payload[np.argmax(desirability[payload])]])
    x = [float(f[0]), float(f[5]+f[6]/2), float(f[7]), float(f[10]), float(f[11]),
         float((h!=0).mean()), len(payload)/L.N_HAND, float(values[weakest]), float(values.mean()),
         float(roles.engine[b].mean()), float(desirability[payload].max()), float(np.log1p(body(board).sum())),
         float(f[3]), float(roles.buff[h[payload]].mean()), float(hand[payload,13].mean())]
    return weakest,incoming,x


class Policy:
    def __init__(self, expert, roles, count, *, fixed=None, fitted=None):
        self.expert, self.roles = expert, roles
        self.fixed, self.fitted = fixed,fitted
        self.mode = np.full(count,-1,int)
        self.steps = np.zeros(count,int)
        self.paid = np.zeros(count,bool)
        self.used_turn = np.full(count,-1,int)
        self.pending = {}
        self.roots = {}
        self.counts = [Counter() for _ in range(count)]

    def start(self, lane, t, f, ids, scores):
        choice=menu(f,ids,scores,self.roles)
        if choice is None:
            return None
        slot,incoming,x=choice
        if self.mode[lane]<0:
            self.roots[lane]=dict(x=x,turn=t,weakest=slot,incoming=incoming,decision=int(self.steps[lane]))
            self.mode[lane] = self.fixed if self.fixed is not None else int(stages.predict(self.fitted,np.array([x]))[0])
        self.used_turn[lane]=t
        mode=self.mode[lane]
        if mode==0:
            return None
        self.counts[lane]["opened"]+=1
        self.pending[lane]=dict(phase="play",turn=t,incoming=incoming,played=0)
        return L.A_SELL+slot

    def advance(self,lane,t,f,ids,scores,ordinary):
        p=self.pending[lane]
        counts=self.counts[lane]
        if t!=p["turn"]:
            del self.pending[lane]
            counts["turn_fallback"]+=1
            return None
        if not ordinary:
            counts["delegated_prompt_steps"]+=1
            return None
        del self.pending[lane]
        board_ids=ids[slice(*L.C["board"])]
        b=tuple(int(x) for x in board_ids if x)
        h=ids[slice(*L.C["hand"])]
        if p["phase"]=="play":
            ix=np.flatnonzero(h==p["incoming"])
            if len(ix)==1 and len(b)<L.N_BOARD:
                start=L.A_PLAY+int(ix[0])*L.N_POS
                legal=np.flatnonzero(np.isfinite(scores[start:start+L.N_POS]))
                if len(legal):
                    pos=len(b) if len(b) in legal else int(legal[0])
                    expected=list(b);expected.insert(pos,p["incoming"])
                    p.update(phase="verify",played=p["played"]+1,board=tuple(expected),slot=pos)
                    self.pending[lane]=p
                    counts["play_submitted"]+=1
                    return start+pos
            counts["play_fallback"]+=1
            return None
        if b!=p["board"]:
            counts["board_changed_or_cancelled"]+=1
            return None
        counts["deployment_seen"]+=1
        if p["played"]>=LIMITS[self.mode[lane]] or not np.isfinite(scores[L.A_SELL+p["slot"]]):
            return None
        hand=f[slice(*L.F["hand"])].reshape(L.N_HAND,L.ITEM_F)
        candidates=np.flatnonzero((hand[:,1]>0) & (hand[:,3]==0) & ((h[:,None]==h).sum(1)==1))
        if not len(candidates):
            return None
        payload=candidates[self.roles.battlecry[h[candidates]]]
        value=np.log1p(body(hand[:,9:]))+self.roles.buff[h]+.4*hand[:,13]*6
        if len(payload):
            take=int(payload[value[payload].argmax()])
        else:
            board=f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
            take=int(candidates[value[candidates].argmax()])
            if body(hand[:,9:])[take]<=body(board)[p["slot"]] or self.roles.engine[b[p["slot"]]]:
                return None
        # Only resell the just-deployed slot after matching the entire visible board order.
        p.update(phase="play",incoming=int(h[take]))
        self.pending[lane]=p
        counts["cycled_sale"]+=1
        return L.A_SELL+p["slot"]

    def __call__(self,f,ids,logits,lanes):
        scores=self.expert(f,ids,logits,lanes)
        actions=scores.argmax(1)
        turns=np.rint(f[:,0]*20).astype(int)
        ordinary=f[:,L.F["pending"][0]]>0
        active=(actions==L.A_END)&ordinary&(turns>=7)&self.paid[lanes]&(self.used_turn[lanes]!=turns)
        if self.pending:
            active|=np.isin(lanes,list(self.pending))
        for j in np.flatnonzero(active):
            lane=int(lanes[j])
            if lane in self.pending:
                a=self.advance(lane,int(turns[j]),f[j],ids[j],scores[j],ordinary[j])
            else:
                a=self.start(lane,int(turns[j]),f[j],ids[j],scores[j])
            if a is not None:
                if not np.isfinite(scores[j,a]):
                    raise ValueError("Hand cycle selected an illegal native action")
                scores[j,a]=scores[j,actions[j]]+1
                actions[j]=a
        self.paid[lanes]|=(actions==L.A_UPGRADE)&(f[:,11]>0)
        self.steps[lanes]+=1
        return scores
