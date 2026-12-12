"""Rank freely chosen post-investment purchases and sales against their legal same-family alternatives."""
from collections import defaultdict

import check_normal_market_operator37 as market

torch, np, L = market.torch, market.np, market.L
nn = torch.nn


class CardTradeHead(nn.Module):
    """Start with exact inherited card order, then learn how it depends on other owned cards."""
    def __init__(self, relational):
        super().__init__()
        self.relational = relational
        self.item = nn.Linear(32,24)
        self.peers = nn.Linear(64,24)
        self.output = nn.Linear(48,2,bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, item, team, sell):
        # In the static control the two other-card summaries are replaced by item-local terms.
        peer_input = team if self.relational else torch.cat((item.abs(),item.square().clamp(max=16)),dim=-1)
        q = self.item(item).tanh()
        pair = self.peers(peer_input).tanh() * q
        scores = self.output(torch.cat((q,pair),dim=-1))
        return scores.gather(-1,sell[:,None,None].expand(-1,item.shape[1],1)).squeeze(-1)


class TradePolicy(market.MarketPolicy):
    def __init__(self, actors, donor, head, s, key, advance, draw):
        super().__init__(actors,donor,"early1536",s,key,None)
        self.trade_head = head
        self.early_course = advance
        self.draw = draw
        self.streams = [np.random.default_rng([1805537,s,key,lane,draw+1]) for lane in range(32)]
        self.forced = [None]*32
        self.card_trades = [[] for _ in range(32)]
        self.tape = defaultdict(list)

    def encoded(self, f, ids, name):
        start,end = L.C[name]
        offset = L.C["board"][0]
        card = ids[:,start-offset:end-offset].long()
        x = f[:,slice(*L.F[name])].reshape(len(f),end-start,-1)
        if name=="board": x = nn.functional.pad(x,(L.ITEM_F-L.MINION_F,0))
        donor = self.trader
        return donor.unit(torch.cat((torch.asinh(x),donor.card(card),donor.printed[card]),dim=-1))

    def features(self, f, ids, sell):
        board = self.encoded(f,ids,"board")
        hand = self.encoded(f,ids,"hand")
        shop = self.encoded(f,ids,"shop")
        board_rows = f[:,slice(*L.F["board"])].reshape(len(f),L.N_BOARD,-1)
        hand_rows = f[:,slice(*L.F["hand"])].reshape(len(f),L.N_HAND,-1)
        b = board_rows[:,:,0:1]>0
        h = hand_rows[:,:,0:1]>0
        owned = (board*b).sum(1)[:,None,:]
        held = (hand*h).sum(1)/h.sum(1).clamp_min(1)
        selling = sell.bool()[:,None,None]
        own_slots = nn.functional.pad(board*b,(0,0,0,L.N_SHOP-L.N_BOARD))
        included = nn.functional.pad(b,(0,0,0,L.N_SHOP-L.N_BOARD))
        other = (owned-selling*own_slots)/(b.sum(1)[:,None,:]-selling.long()*included.long()).clamp_min(1)
        item = torch.where(selling,own_slots,shop)
        return item,torch.cat((other,held[:,None,:].expand(-1,L.N_SHOP,-1)),dim=-1)

    def forward(self, f, ids, mask, hero):
        before = self.eligible.copy()
        result = super().forward(f,ids,mask,hero)
        shelves = f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
        shop_start = L.C["shop"][0]-L.C["board"][0]
        keys = ids[:,shop_start:shop_start+L.N_SHOP]
        ix,starting,original,sales,valid = [],[],[],[],[]
        for j,slot in enumerate(self.slots):
            h = slot//8
            t = self.turns[h]
            a = int(self.proposed[j])
            bought = L.A_BUY<=a<L.A_SELL
            if self.early_course and self.fees[h] is None and self.forced[h] is None and 2<=t<=9 and bought:
                fee = round(10*float(f[j,11]))
                cost = round(5*float(shelves[j,a-L.A_BUY,2]))
                if (mask[j,L.A_UPGRADE] and round(6*float(f[j,10]))==1 and shelves[j,a-L.A_BUY,1]>0
                        and fee>0 and cost>0 and fee+cost>round(10*float(f[j,7]))):
                    self.forced[h] = dict(at=int(self.at[h]),turn=t,fee=fee,original=a)
                    self.proposed[j] = L.A_UPGRADE
                    result[j].zero_()
                    result[j,L.A_UPGRADE] = 1.
                    continue
            if self.fees[h] is None or not 6<=t<=14 or self.eligible[h]==before[h]:
                continue
            if bought:
                at = a-L.A_BUY
                price = round(5*float(shelves[j,at,2]))
                if shelves[j,at,1]<=0 or price<=0: continue
                take = mask[j,L.A_BUY:L.A_SELL] & (shelves[j,:,1]>0) & ((5*shelves[j,:,2]).round()==price)
                card_ids = keys[j]
            elif L.A_SELL<=a<L.A_ACTIVATE:
                at = a-L.A_SELL
                take = nn.functional.pad(mask[j,L.A_SELL:L.A_ACTIVATE],(0,L.N_SHOP-L.N_BOARD))
                card_ids = nn.functional.pad(ids[j,:L.N_BOARD],(0,L.N_SHOP-L.N_BOARD))
            else: continue
            if len(card_ids[take].unique())<2: continue
            if not take[at]: raise ValueError("Selected trade is outside its legal replacement set")
            ix.append(j)
            starting.append(L.A_BUY if bought else L.A_SELL)
            original.append(at)
            sales.append(int(not bought))
            valid.append(take)
        if not ix: return result
        legal = torch.stack(valid)
        sale = torch.tensor(sales)
        row = torch.arange(len(ix))
        local = torch.tensor(original)
        raw = self.trader(f,ids,mask,hero)[ix]
        grid = torch.tensor(starting)[:,None]+torch.arange(L.N_SHOP)
        warm = raw.gather(1,grid)
        item,team = self.features(f[ix],ids[ix],sale)
        scores = (warm+self.trade_head(item,team,sale)).masked_fill(~legal,-torch.inf)
        if self.draw<0:
            best = scores.argmax(1)
            chosen = torch.where(scores[row,best]-scores[row,local]>1e-5,best,local)
        else:
            lp = sampling_logp(scores,legal)
            noise = torch.tensor(np.stack([self.streams[self.slots[j]//8].gumbel(size=L.N_SHOP) for j in ix]))
            chosen = (lp+noise).argmax(1)
            for k,v in dict(item=item,team=team,sell=sale,warm=warm,legal=legal,chosen=chosen,lp=lp[row,chosen],
                            lane=torch.tensor([self.slots[j]//8 for j in ix])).items():
                self.tape[k].append(v)
        for n,j in enumerate(ix):
            h = self.slots[j]//8
            a = int(starting[n]+chosen[n])
            if not mask[j,a]: raise ValueError("Illegal learned within-family choice")
            self.card_trades[h].append([int(self.at[h]),int(self.turns[h]),int(self.proposed[j]),a,int(legal[n].sum())])
            self.proposed[j] = a
            result[j].zero_()
            result[j,a] = 1.
        return result


def sampling_logp(scores,legal):
    p = .85*(scores.masked_fill(~legal,-torch.inf)/1.15).softmax(1) + .15*legal.float()/legal.sum(1,keepdim=True)
    return p.clamp_min(1e-30).log().masked_fill(~legal,-torch.inf)
