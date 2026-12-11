"""Public policy for carrying a visible shop across a recruitment boundary."""
import collect_goal_recruit37 as d

np, L = d.np, d.L
FIRST, LAST = 4, 10


class Market:
    def __init__(self, catalog):
        self.tiers = np.zeros(max(catalog.cards)+1)
        self.scaling = np.zeros_like(self.tiers)
        self.protection = np.zeros_like(self.tiers)
        for i, rec in catalog.cards.items():
            self.tiers[i] = rec["tier"]
            description = rec["text"].lower()
            self.scaling[i] = any(x in description for x in ("at the end of your turn","at the start of your turn",
                                     "after you", "whenever", "permanently", "double"))
            self.protection[i] = any(x in description for x in ("divine shield","reborn","venomous","deathrattle"))

    def context(self, f, ids, paid):
        board = f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
        shop = f[slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
        hand = f[slice(*L.F["hand"])].reshape(L.N_HAND,L.ITEM_F)
        present = shop[:,0] > 0
        offered = ids[slice(*L.C["shop"])][present]
        sh = shop[present]
        minion = sh[:,1] > 0
        owned = np.r_[ids[slice(*L.C["board"])][(board[:,0]>0)&(board[:,5]==0)],
                      ids[slice(*L.C["hand"])][(hand[:,1]>0)&(hand[:,14]==0)]]
        copies = (offered[:,None]==owned[None,:]).sum(1)*minion*(sh[:,14]==0)
        body = board[:,1:3].sum(1)*10
        turn = int(round(f[0]*20))
        simple = np.array([1.,(turn-7)/3,6*f[10]/5,f[5]+f[6]/2,f[7],float(paid),f[11],
                        board[:,0].sum()/7,hand[:,0].sum()/10,np.log1p(body.sum())/6,
                        np.log1p(body.max())/5,f[27],f[28]],float)
        tier = self.tiers[offered]
        value = np.maximum(0,sh[:,10]+sh[:,11])*minion
        rich = np.r_[simple, present.sum()/8, minion.mean(),(copies>=1).sum()/3,(copies>=2).any(),
                  (tier>=6*f[10]-.01).mean(),tier.max()/6,tier.mean()/6,np.log1p(10*value.max())/5,
                  self.scaling[offered].mean(),self.protection[offered].mean(),sh[:,2].min(),sh[:,2].mean(),
                  np.maximum(0,6*f[10]-tier.mean())/5]
        return simple,rich


def margin(weights, x):
    return float(np.asarray(weights) @ x)


class Policy:
    def __init__(self, expert, market, n, role="economic", weights=None):
        self.expert,self.market,self.role,self.weights = expert,market,role,weights
        self.paid = np.zeros(n,bool)
        self.pending_end = np.full(n,-1,int)
        self.last = np.full(n,-1,int)
        self.opportunities = np.zeros(n,int)
        self.freezes = np.zeros(n,int)
        self.kept_buys = np.zeros(n,int)
        self.last_freeze = np.full(n,-10,int)
        self.events = [[] for _ in range(n)]

    @staticmethod
    def eligible(ff, scores):
        turn = np.rint(20*ff[:,0]).astype(int)
        return ((turn >= FIRST) & (turn <= LAST) & (ff[:,L.F["pending"][0]]>0) &
                (ff[:,15] == 0) & (scores.argmax(1)==L.A_END) & np.isfinite(scores[:,L.A_FREEZE]) &
                (ff[:,slice(*L.F["shop"])].reshape(len(ff),L.N_SHOP,L.ITEM_F)[:,:,0].sum(1)>0))

    def __call__(self, f, ids, logits, lanes):
        return self.decide(f,ids,self.expert(f,ids,logits,lanes),lanes)

    def decide(self, f, ids, base, lanes):
        out = base.copy()
        turns = np.rint(20*f[:,0]).astype(int)
        must_end = (self.pending_end[lanes]==turns) & np.isfinite(out[:,L.A_END]) & (f[:,L.F["pending"][0]]>0)
        candidates = self.eligible(f,out) & (self.last[lanes]!=turns) & ~must_end
        for j in np.flatnonzero(candidates):
            lane,t = int(lanes[j]),int(turns[j])
            self.last[lane] = t
            self.opportunities[lane] += 1
            if self.weights is None:
                continue
            simple,rich = self.market.context(f[j],ids[j],self.paid[lane])
            x = simple if self.role == "summary" else rich
            estimate = margin(self.weights,x)
            choose = estimate > .05
            self.events[lane].append([t,round(estimate,5),bool(choose),bool(self.paid[lane])])
            if choose:
                out[j,L.A_FREEZE] = np.max(out[j])+1.
                self.pending_end[lane] = t
                self.last_freeze[lane] = t
                self.freezes[lane] += 1
        for j in np.flatnonzero(must_end):
            out[j,L.A_END] = np.max(out[j])+1.
            self.pending_end[lanes[j]] = -1
        acts = out.argmax(1)
        shops = f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
        for j in np.flatnonzero((acts>=L.A_BUY)&(acts<L.A_SELL)&(self.last_freeze[lanes]+1==turns)):
            self.kept_buys[lanes[j]] += int(shops[j,acts[j]-L.A_BUY,7]>0)
        self.paid[lanes] |= (acts==L.A_UPGRADE)&(f[:,11]>0)
        return out
