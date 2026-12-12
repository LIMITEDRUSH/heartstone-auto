"""Share the actual pre-purchase state, vary its cash decision, and operate to terminal."""
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import train_routed_market37 as routed
import learn_routed_stopping37 as timing
from check_menu_purchase_currency37 import wallet

market, torch, np, L = routed.market, routed.torch, routed.np, routed.market.L
base, mix, c, M = routed.base, routed.mix, routed.c, routed.M
OUT = market.OUT.parent / "matched-market-continuation-v1"
RUN = market.RUN.parent / OUT.name


class Controller(market.MarketPolicy):
    def __init__(self, actors, warm, learner, seed, key, route, noise, reference, decision):
        super().__init__(actors, warm, "early1536", seed, key, None)
        self.learner, self.route, self.reference_tape, self.decision = learner, route, reference, decision
        self.stochastic = noise is not None
        self.stream = ([np.random.default_rng([273145, seed, key, noise, h]) for h in range(32)]
                       if self.stochastic else [])
        self.nodes = [None]*32
        self.charges = [None]*32
        self.history = [{} for _ in range(32)]
        self.tape = defaultdict(list)
        self.after_count = np.zeros(32, dtype=int)

    def opportunity(self, f, ids, mask, j, a, core, warm):
        turn = round(20*float(f[j,0]))
        if not 5 <= turn <= 10 or self.previous[j] or not mask[j,L.A_END] or mask[j,L.A_CHOOSE:L.A_PLAY].any():
            return None
        if not mask[j,L.A_UPGRADE] or f[j,11]<=0:
            return None
        buy = a
        if a == L.A_UPGRADE:
            scores = core[j].clone()
            scores[L.A_UPGRADE] = -torch.inf
            best = int(scores.argmax())
            if best not in market.MARKET:
                return None
            buy = int(M[warm[j,M].masked_fill(~mask[j,M],-torch.inf).argmax()])
        if not L.A_BUY <= buy < L.A_SELL:
            return None
        pos = buy-L.A_BUY
        item = f[j,slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)[pos]
        fee, gold, price = round(10*float(f[j,11])), round(10*float(f[j,7])), round(5*float(item[2]))
        if item[1]<=0 or price<=0 or price+fee<=gold:
            return None
        if not mask[j,buy] or not 0<max(price,fee)<=gold:
            raise ValueError("Unfunded cash decision")
        h = self.slots[j]//8
        x = timing.features(f[j],mask[j],core[j],buy)
        x.extend([a==L.A_UPGRADE, self.fees[h] is not None, price/5, float(item[10]), float(item[11])])
        card = int(ids[j,L.C["shop"][0]-L.C["board"][0]+pos])
        return dict(at=int(self.at[h]), turn=turn, tier=round(6*float(f[j,10])), fee=fee, gold=gold,
                    price=price, card=card, buy=buy, original=a, features=list(map(float,x)))

    def forward(self, f, ids, mask, hero):
        was_eligible = self.eligible.copy()
        out = super().forward(f,ids,mask,hero)
        core = self.invest_scores.log_softmax(1)
        warm = None
        suffix = []
        for j,slot in enumerate(self.slots):
            h, a = slot//8, int(self.proposed[j])
            if self.nodes[h] is not None:
                if self.eligible[h]>was_eligible[h] and mask[j,M].sum()>1:
                    suffix.append(j)
                continue
            at = int(self.at[h])
            sig = market.fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()).hex()
            if self.reference_tape is not None:
                expected, a, node = self.reference_tape[h][at]
                if sig!=expected or not mask[j,a]:
                    raise ValueError("Different public input before the paired treatments")
            else:
                if a==L.A_UPGRADE and warm is None:
                    warm = self.trader(f,ids,mask,hero).log_softmax(1)
                node = self.opportunity(f,ids,mask,j,a,core,warm)
            self.history[h][at] = (sig,a,node)
            if node is not None:
                self.nodes[h] = dict(node)
                if self.route=="learned":
                    pay = self.decision(node)
                elif self.route=="natural":
                    pay = a==L.A_UPGRADE
                else:
                    pay = self.route=="pay"
                a = L.A_UPGRADE if pay else node["buy"]
                self.nodes[h]["executed"] = a
            if not mask[j,a]:
                raise ValueError("Illegal native funding choice")
            self.proposed[j] = a
            out[j].zero_()
            out[j,a] = 1.
        if suffix and self.learner is not None:
            ix = np.asarray(suffix)
            # Preserve full-batch geometry for greedy warm-equivalence checks.
            z = self.learner(f,ids,mask,hero)
            lp = z[ix][:,M].masked_fill(~mask[ix][:,M],-torch.inf).log_softmax(1)
            lanes = np.asarray(self.slots)[ix]//8
            if self.stochastic:
                noise = np.stack([self.stream[h].gumbel(size=len(M)) for h in lanes])
                local = (lp.numpy()+noise).argmax(1)
                value = (self.learner.value(f[ix]).softmax(1)@base.UTILITY).numpy()
                for k,v in dict(f=f[ix].numpy(),ids=ids[ix].numpy(),mask=mask[ix].numpy(),hero=hero[ix].numpy(),
                                lp=lp[np.arange(len(ix)),local].numpy(),local=local,v=value,lane=lanes,
                                post_fee=np.array([self.fees[h] is not None for h in lanes])).items():
                    self.tape[k].append(v)
            else:
                # The historical trader takes full-native log-softmax before restricting to market.
                local = z.log_softmax(1)[ix][:,M].masked_fill(~mask[ix][:,M],-torch.inf).argmax(1).numpy()
            chosen = M[local].numpy()
            if not mask[ix,chosen].all():
                raise ValueError("Illegal continuation trade")
            self.proposed[ix] = chosen
            out[ix] = 0
            out[ix,chosen] = 1.
            self.after_count[lanes] += 1
        return out

    def advance(self, orig, env, live, moves, obs):
        before = {}
        for slot in self.slots:
            h = slot//8
            n = self.nodes[h]
            if n and n["at"]==self.at[h] and moves[slot]==L.A_UPGRADE:
                before[h] = wallet(env,h,self.origins[h])
        done, info = super().advance(orig,env,live,moves,obs)
        for h, paid_before in before.items():
            paid_after = wallet(env,h,self.origins[h])
            if paid_before is None or paid_after is None or paid_after-paid_before!=self.nodes[h]["fee"]:
                raise ValueError("Assigned upgrade failed to debit its posted fee")
            self.charges[h] = paid_after-paid_before
        return done, info


def play(field, cat, actors, warm, learner, s, key, route, noise=None, reference=None, decision=None, evidence=False):
    ctl = Controller(actors,warm,learner,s,key,route,noise,reference,decision)
    original = market.exam.MenuPolicy.forward
    def record_investor(policy,*args):
        policy.invest_scores = original(policy,*args)
        return policy.invest_scores
    with ExitStack() as stack:
        if evidence:
            units = stack.enter_context(market.exam.assess.pay.track_deployments(cat))
            caps = stack.enter_context(market.exam.assess.assess.count_native_caps())
        stack.enter_context(patch.object(market.exam.MenuPolicy,"forward",record_investor))
        stack.enter_context(patch.object(c,"observation",partial(ctl.bind,c.observation)))
        stack.enter_context(patch.object(c,"step",partial(ctl.advance,c.step)))
        rows,cost,_ = base.play(market.order.study.engine,field,ctl,key,32,False,s)
    for h,g in enumerate(rows):
        g.update(node=ctl.nodes[h], branch_fee=ctl.charges[h], first_fee=ctl.fees[h], suffix_choices=int(ctl.after_count[h]))
        if evidence:
            g.update(acquisitions=list(units[h].values()),cap_closes=caps[h])
    data = {k:np.concatenate(v) for k,v in ctl.tape.items()}
    if data:
        data["rank"] = np.array([g["placement"]-1 for g in rows])[data["lane"]]
        data["adv"] = base.UTILITY.numpy()[data["rank"]]-data["v"]
    return rows,cost,data,ctl.history


def verify(left, right):
    base.source_parity({"left":[left],"right":[right]})
    for a,b in zip(left,right,strict=True):
        if a["native_seed"]!=b["native_seed"]:
            raise ValueError("Unpaired origin")
        n = a["node"]
        if n is None:
            if b["node"] is not None or a["actions"]!=b["actions"] or a["placement"]!=b["placement"]:
                raise ValueError("Untreated opening changed")
        else:
            m = b["node"]
            if m is None or {k:v for k,v in n.items() if k!="executed"}!={k:v for k,v in m.items() if k!="executed"}:
                raise ValueError("Different matched purchase or public features")
            i = n["at"]
            if a["actions"][:i]!=b["actions"][:i]:
                raise ValueError("Different accepted action before fork")
            for g in (a,b):
                node = g["node"]
                executed = g["actions"][i]
                if executed!=node["executed"] or executed not in (L.A_UPGRADE,node["buy"]):
                    raise ValueError("Cash decision did not execute")
                if g["branch_fee"]!=(node["fee"] if executed==L.A_UPGRADE else None):
                    raise ValueError("Branch fee provenance mismatch")
