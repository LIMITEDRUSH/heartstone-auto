"""Visible-state contract for a learned full-board sale, purchase and deployment option."""
from collections import Counter
import numpy as np

import train_warband_value37 as war

L = war.L
NAMES = ("body","higher_tier","recurring","late_frequency","pair","keywords","shop_price","threshold",
         "late_threshold","held_bonus","upgrade_bias","upgrade_reserve","upgrade_full")
CENTER = np.array([1.,1.,.50,.30,.45,.45,.15,1.15,-.25,.15,0.,0.,0.])
SCALE = np.array([.35,.65,.65,.45,.55,.45,.25,.75,.55,.55,.50,.65,.60])


class TransactionPolicy:
    def __init__(self, prior, anchor, weights, n):
        self.prior, self.anchor = prior, np.array(anchor)
        self.w = np.asarray(weights) if weights is not None else None
        self.plan = [None]*n
        self.deployed = [None]*n
        self.attempt_turn = np.full(n,-1)
        self.counts = [Counter() for _ in range(n)]

    def values(self, data, keys, board_ids, board_slot=False):
        w,p = self.w,self.prior
        affinity=p.pair[p.compact[keys][:,:,None],p.compact[board_ids][:,None,:]]
        if board_slot:
            diagonal=np.arange(L.N_BOARD)
            affinity[:,diagonal,diagonal]=0
        keyword=data[:,:,9]+data[:,:,11]+np.maximum(data[:,:,12],data[:,:,13])+data[:,:,17]
        return (w[0]*np.log1p(np.maximum(0,10*(data[:,:,1]+data[:,:,2])))+w[1]*data[:,:,4]
                +w[2]*p.growth[keys]+w[3]*p.frequency[keys]+w[4]*affinity.max(2)+w[5]*keyword)

    def __call__(self,f,cards,logits,lanes):
        n=len(f)
        scores=self.prior.project(f,cards,logits,np.broadcast_to(self.anchor,(n,len(self.anchor))))
        if self.w is None:
            return scores
        zone=lambda name,width:f[:,slice(*L.F[name])].reshape(n,-1,width)
        ids=lambda name:cards[:,slice(*L.C[name])]
        board=zone("board",L.MINION_F)
        filled=board[:,:,0].sum(1)
        scores[:,L.A_UPGRADE]+=self.w[10]+self.w[11]*(f[:,7]-f[:,11])+self.w[12]*(filled==L.N_BOARD)
        base=scores.argmax(1)
        actions=base.copy()
        turn=np.rint(f[:,0]*20).astype(int)
        ordinary=(turn>0)&(f[:,L.F["pending"][0]]>0)
        board_ids,hand_ids,shop_ids=ids("board"),ids("hand"),ids("shop")
        hand,shop=zone("hand",L.ITEM_F),zone("shop",L.ITEM_F)
        # A plan is only carried across adjacent learner decisions in the same recruit.
        for j,lane in enumerate(lanes):
            pending=self.deployed[lane]
            if pending is not None:
                self.deployed[lane]=None
                card_id,old_count,when=pending
                present=(board_ids[j]==card_id).sum()
                key="deploy_seen_same_turn" if turn[j]==when and present>old_count else "deploy_unconfirmed_next_view"
                self.counts[lane][key]+=1
            plan=self.plan[lane]
            if plan is None:
                continue
            self.plan[lane]=None
            counts=self.counts[lane]
            if turn[j]!=plan["turn"] or not ordinary[j]:
                counts["fallback_turn_or_prompt"]+=1
                continue
            target=np.flatnonzero(hand_ids[j]==plan["incoming"])
            if len(target)!=1 or not hand[j,target[0],1]:
                counts["fallback_hand_changed"]+=1
                continue
            if plan["step"]=="sell":
                sale=L.A_SELL+plan["slot"]
                if tuple(board_ids[j])!=plan["board"] or not np.isfinite(scores[j,sale]):
                    counts["fallback_sale_unavailable"]+=1
                    continue
                actions[j]=sale
                self.plan[lane]={**plan,"step":"play"}
                counts["sale_after_purchase"]+=1
            else:
                start=L.A_PLAY+int(target[0])*L.N_POS
                choices=scores[j,start:start+L.N_POS]
                if not np.isfinite(choices).any() or filled[j]>=L.N_BOARD:
                    counts["fallback_deploy_unavailable"]+=1
                    continue
                desired=min(plan["slot"],int(filled[j]))
                pos=desired if np.isfinite(choices[desired]) else int(choices.argmax())
                actions[j]=start+pos
                self.deployed[lane]=(plan["incoming"],int((board_ids[j]==plan["incoming"]).sum()),int(turn[j]))
                counts["deploy_submitted"]+=1
        eligible=ordinary&(filled==L.N_BOARD)&(self.attempt_turn[lanes]!=turn)
        if eligible.any():
            eng=np.flatnonzero(eligible)
            b,h,s=board_ids[eng],hand_ids[eng],shop_ids[eng]
            present=np.concatenate([b,h],axis=1)
            printed=self.prior.normal
            sale=self.values(board[eng],b,b,board_slot=True)
            legal_sell=np.isfinite(scores[eng,L.A_SELL:L.A_ACTIVATE])
            sale=np.where(legal_sell,sale,np.inf)
            outgoing=sale.argmin(1)
            hand_score=self.values(hand[eng,:,9:],h,b)+self.w[9]
            shop_score=self.values(shop[eng,:,9:],s,b)-self.w[6]*shop[eng,:,2]*5
            # Keep a reproducible visible identity across steps. A new ordinary
            # shop purchase must have no matching hand card or prospective triple.
            exact=(h[:,:,None]==h[:,None,:]).sum(2)==1
            can_hand=(h!=0)&exact&(hand[eng,:,1]>0)&(hand[eng,:,3]==0)
            can_shop=(s!=0)&(shop[eng,:,1]>0)&np.isfinite(scores[eng,L.A_BUY:L.A_SELL])
            can_shop&=~(s[:,:,None]==h[:,None,:]).any(2)
            copies=((printed[s][:,:,None]==printed[present][:,None,:])&(present[:,None,:]!=0)).sum(2)
            can_shop&=(copies<2)&(hand[eng,:,0].sum(1)<L.N_HAND)[:,None]
            offers=np.concatenate([np.where(can_hand,hand_score,-np.inf),np.where(can_shop,shop_score,-np.inf)],axis=1)
            incoming=offers.argmax(1)
            gain=offers[np.arange(len(eng)),incoming]-sale[np.arange(len(eng)),outgoing]
            threshold=self.w[7]+self.w[8]*(turn[eng]>=8)
            # Explicitly retain the incumbent investment decision unless the
            # proposed replacement clears a larger margin. The upgrade itself
            # remains a legal scored choice on every learner decision.
            threshold+=1.5*(base[eng]==L.A_UPGRADE)
            for k in np.flatnonzero(gain>threshold):
                j=eng[k]; lane=lanes[j]; slot=int(outgoing[k]); item=int(incoming[k])
                from_shop=item>=L.N_HAND
                item=item-L.N_HAND if from_shop else item
                cid=int(s[k,item] if from_shop else h[k,item])
                actions[j]=L.A_BUY+item if from_shop else L.A_SELL+slot
                self.plan[lane]=dict(turn=int(turn[j]),slot=slot,board=tuple(b[k]),incoming=cid,
                                     step="sell" if from_shop else "play")
                self.attempt_turn[lane]=turn[j]
                self.counts[lane]["shop_transaction" if from_shop else "hand_transaction"]+=1
        if not np.all(np.isfinite(scores[np.arange(n),actions])):
            raise ValueError("Full-board policy proposed an unsupported action")
        different=actions!=base
        scores[np.flatnonzero(different),actions[different]]=scores[different].max(1)+1
        return scores
