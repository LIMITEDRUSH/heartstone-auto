"""Public shop, hand and target operations for the bounded spell-allocation policy."""
from collections import Counter

import learn_recruit_retention37 as learn

np, L, c = learn.np, learn.L, learn.c
ROLES = ("economic", "target", "buy", "buy_body", "buy_retention")
# Native 37.2 printed effects; only whitelisted positive-stat resources belong
# to this offer regime. Transforming, selling and target-destroying spells do not.
BUFFS = ("BG28_897","BG37_890","BG37_891","BG37_892","BG37_893","BG36_624","BG35_149",
         "BG28_503","BG36_883","BG28_825","EBG_Spell_014","BG34_Treasure_905","BG20_GEM",
         "BG32_337","BG28_168","BG33_812","BG33_811","BG35_951","BG28_888")


class Supply:
    def __init__(self, catalog, retention, accounting):
        size = max(catalog.cards)+1
        self.retention = learn.Predictor(retention, size)
        records = {v["card"]:v for v in accounting["cards"] if v["operation"] == "cast_or_use_item"}
        self.gain = np.zeros(size)
        self.double = np.zeros(size, bool)
        self.elemental = np.zeros(size, bool)
        self.invocation = np.zeros(size, bool)
        for i, card in catalog.cards.items():
            name = card["id"]
            self.elemental[i] = bool(set(card["races"]) & {"ELEMENTAL","ALL"})
            self.invocation[i] = name in ("BG37_890","BG37_891","BG37_892","BG37_893")
            self.double[i] = name == "BG34_Treasure_905"
            if name in BUFFS and name in records:
                v = records[name]
                self.gain[i] = max(0., (16.+v["gain"]-v["loss"])/(4.+v["intervals"]))

    def offer(self, f, ids, z):
        old = int(z.argmax())
        if old not in (L.A_END,L.A_REFRESH) and not L.A_BUY <= old < L.A_SELL:
            return None
        shop = ids[slice(*L.C["shop"])]
        hand = ids[slice(*L.C["hand"])]
        if not np.any(hand == 0) or np.isfinite(z[L.A_MOVE]):
            return None
        items = f[slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
        costs = np.rint(5*items[:,2])
        valid = ((self.gain[shop] > 0) & np.isfinite(z[L.A_BUY:L.A_SELL]) & (items[:,1] == 0)
                 & ~np.isin(shop,hand) & (costs >= 1) & (costs <= round(10*float(f[7]))))
        if not valid.any():
            return None
        scores = self.gain[shop]/np.maximum(1.,costs)
        i = int(np.where(valid,scores,-np.inf).argmax())
        return dict(action=L.A_BUY+i, card=int(shop[i]), cost=int(costs[i]), value=float(scores[i]))

    def target(self, f, ids, z, rich):
        src = int(ids[L.C["pending_src"][0]])
        if f[L.F["pending"][0]+4] == 0 or self.gain[src] <= 0:
            return None
        board = ids[slice(*L.C["board"])]
        b = f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
        # Match the entire printed ID + public minion vector. A same-looking
        # hand/shop candidate can represent a different zone; leave it unresolved.
        items = f[slice(*L.F["choice"])].reshape(L.N_CHOICE,L.ITEM_F)
        choices = ids[slice(*L.C["choice"])]
        outside = np.r_[ids[slice(*L.C["shop"])],ids[slice(*L.C["hand"])]]
        other = np.concatenate([f[slice(*L.F[zone])].reshape(-1,L.ITEM_F) for zone in ("shop","hand")])
        poss = np.flatnonzero(np.isfinite(z[L.A_CHOOSE:L.A_PLAY]) & (choices > 0) & (items[:,1] > 0))
        slots, actions = [], []
        for q in poss:
            key = choices[q]
            match = np.flatnonzero(board == key)
            if len(match) != 1 or not np.array_equal(b[match[0]],items[q,9:]):
                continue
            external = (outside == key) & (other[:,1] > 0) & (other[:,9:] == items[q,9:]).all(1)
            if external.any():
                continue
            slots.append(int(match[0]))
            actions.append(L.A_CHOOSE+int(q))
        if not actions:
            return None
        body = b[slots]
        x = learn.features(body, np.full(len(slots),20*float(f[0])),np.full(len(slots),6*float(f[10])),True)
        persistence = self.retention.predict(x,board[slots])[:,int(rich)]
        # Extra attacks and shielding can leverage persistent stats; source and
        # recipient use only currently visible data in both matched targeting arms.
        leverage = 1.+.18*body[:,9]+.18*body[:,10]+.25*body[:,17]
        leverage += .30*self.invocation[src]*self.elemental[board[slots]]
        if self.double[src]:
            leverage *= 8.+10*(body[:,1]+body[:,2])
        values = persistence*leverage
        winners = np.flatnonzero(values >= values.max()-1.e-7)
        best = winners[np.argmax(z[np.asarray(actions)[winners]])]
        return dict(action=actions[best], card=src, receiver=int(board[slots[best]]), board_slot=slots[best],
                    predicted_retention=float(persistence[best]))


def selection(x, weights):
    scores = np.asarray(x) @ np.asarray(weights)
    return 1+int(scores.argmax()) if scores.max() > .08 else 0


class Policy:
    def __init__(self, expert, supply, n, role, weights=None):
        self.expert, self.supply, self.role, self.weights = expert, supply, role, weights
        self.root, self.pending = [None]*n, {}
        self.mode = np.full(n, -1, int)
        self.paid = np.zeros(n,bool)
        self.steps = np.zeros(n,int)
        self.last_buy = np.full(n,-1,int)
        self.tapes = [[] for _ in range(n)]
        self.counts = [Counter() for _ in range(n)]

    def decide(self, lane, t, f, ids, z):
        root = self.root[lane]
        ordinary = f[L.F["pending"][0]] > 0
        offer = None
        if root is None:
            if not self.paid[lane] or not 6 <= t <= 10 or not ordinary:
                return None
            offer = self.supply.offer(f,ids,z)
            if offer is None:
                return None
            b = f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
            x = [1.,float(f[0]),float(f[3]),float(f[5]),float(f[6]),float(f[7]),float(f[10]),float(f[11]),
                 float(np.log1p(10*b[:,1:3].sum())/5),float(b[:,0].sum()/7),offer["cost"]/5,
                 float(np.log1p(offer["value"])/4),float(z.argmax()==L.A_END),float(z.argmax()==offer["action"])]
            root = dict(turn=t, step=int(self.steps[lane]), x=x, card=offer["card"], obs=c.array_sha(f),
                        cards=c.array_sha(ids), legal=c.array_sha(np.isfinite(z)))
            self.root[lane] = root
            self.mode[lane] = selection(x,self.weights) if self.role == "learned" else ROLES.index(self.role)
        if t > root["turn"]+2:
            if lane in self.pending:
                self.counts[lane]["expired_purchase"] += 1
                del self.pending[lane]
            return None
        role = ROLES[self.mode[lane]]
        if role == "economic":
            return None
        if not ordinary:
            if role in ("target","buy_body","buy_retention"):
                event = self.supply.target(f,ids,z,role != "buy_body")
                if event:
                    self.counts[lane]["target"] += 1
                    return dict(event, op="target")
            return None
        if lane in self.pending:
            plan = self.pending.pop(lane)
            if plan["turn"] == t:
                loc = np.flatnonzero(ids[slice(*L.C["hand"])] == plan["card"])
                if len(loc) == 1:
                    start = L.A_PLAY+int(loc[0])*L.N_POS
                    options = z[start:start+L.N_POS]
                    if np.isfinite(options).any():
                        self.counts[lane]["observed_hand_and_cast"] += 1
                        return dict(op="cast",action=start+int(options.argmax()),card=plan["card"])
            self.counts[lane]["cast_fallback"] += 1
        if role not in ("buy","buy_body","buy_retention") or self.last_buy[lane] == t:
            return None
        offer = offer if offer is not None else self.supply.offer(f,ids,z)
        if offer:
            self.last_buy[lane] = t
            self.pending[lane] = dict(turn=t,card=offer["card"])
            self.counts[lane]["buy"] += 1
            return dict(offer,op="buy")
        return None

    def __call__(self,f,ids,logits,lanes):
        z = self.expert(f,ids,logits,lanes)
        old = z.argmax(1)
        turns = np.rint(20*f[:,0]).astype(int)
        for j in np.flatnonzero(self.paid[lanes] & (turns >= 6)):
            lane = int(lanes[j])
            event = self.decide(lane,int(turns[j]),f[j],ids[j],z[j])
            if event:
                a = event["action"]
                if not np.isfinite(z[j,a]):
                    raise ValueError("Invalid spell operation")
                change = a != old[j]
                self.counts[lane]["changed_"+event["op"]] += int(change)
                self.tapes[lane].append(dict(event, turn=int(turns[j]), step=int(self.steps[lane]),
                                             original=int(old[j]), changed=bool(change)))
                if change:
                    z[j,a] = z[j,old[j]]+1
        self.paid[lanes] |= (z.argmax(1) == L.A_UPGRADE) & (f[:,11] > 0)
        self.steps[lanes] += 1
        return z
