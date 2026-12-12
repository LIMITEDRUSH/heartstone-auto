"""Before optimizer dispatch, measure attainable funding-decision coverage on old inputs only."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import train_matched_market37 as train

fork,market,torch,L,np = train.fork, train.market, train.torch, train.fork.L, train.np
OUT = train.OUT/"coverage"


def alternative(f,mask,j,action,warm,previous):
    turn = round(20*float(f[j,0]))
    if (not 5<=turn<=10 or previous or not mask[j,L.A_END] or mask[j,L.A_CHOOSE:L.A_PLAY].any()
            or not mask[j,L.A_UPGRADE] or f[j,11]<=0):
        return None
    shop = f[j,slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
    prices = (5*shop[:,2]).round()
    fee, gold = round(10*float(f[j,11])), round(10*float(f[j,7]))
    valid = mask[j,L.A_BUY:L.A_SELL] & (shop[:,1]>0) & (prices>0) & (prices<=gold)
    if action==L.A_UPGRADE and valid.any():
        pos = int(warm[j,L.A_BUY:L.A_SELL].masked_fill(~valid,-torch.inf).argmax())
        return L.A_BUY+pos
    if turn==10 and L.A_BUY<=action<L.A_SELL:
        pos = action-L.A_BUY
        if valid[pos] and fee+prices[pos]>gold:
            return action
    return None


def register():
    train.store.freeze(OUT/"protocol.json",dict(code=train.sha(Path(__file__)),
        original=train.sha(train.OUT/"protocol.json"), keys=market.KEYS[:16], seeds=market.SEEDS,
        reason="Warm engineering yielded no original fee at the selected pivot in either initial 64-game fixture (35 and 57 opportunities). The frozen joint test requires 16 real fee-to-buy reversals in each 1536-root held panel. Before expensive optimization check if both original choices are reasonably represented. First two of sixteen existing warm development blocks already exposed for fixture coverage. No model updated.",
        comparison="Original registered pivot versus one prospective alternative: first actual fee proposal T5..10 with any individually affordable normal positive-price minion; choose the mature donor's top-scoring legal such minion. If the warm policy has not supplied a fee pivot, its first T10 competing minion buy also qualifies. All cases require ordinary first-visit menus. T10 selected before reading these counts because prior T8-10 recorded-power comparison shows the midgame shortfall there. For actual fee proposals report whether both spends would fit the same wallet; this treatment may change order only. No future lookahead at deployment, no inhibition of either choice later.",
        rule="Count only pre-action enrollment and warm decisions. Verify actual warm actions, sources and origins against prior tapes. Neither ranks nor measured outcome differences enter enrollment selection. Check >=8 originally paid and >=32 originally bought pivots per seed out of 512 old openings, permitting the original 16/1536 reversal gate even with some learned decisions kept. Retain original if it meets coverage. Otherwise the alternative may be registered for new training only if it meets identical coverage; retain all original success thresholds. If neither has support retire this matched design before optimizer dispatch."))


class Coverage(fork.Controller):
    def __init__(self,*args):
        super().__init__(*args)
        self.matches = {k:[None]*32 for k in ("original","alternative")}

    def opportunity(self,f,ids,mask,j,a,core,warm):
        h = self.slots[j]//8
        if self.matches["original"][h] is None:
            n = super().opportunity(f,ids,mask,j,a,core,warm)
            if n:
                self.matches["original"][h] = (a==L.A_UPGRADE,n["turn"],True)
        if self.matches["alternative"][h] is None:
            buy = alternative(f,mask,j,a,warm,self.previous[j])
            if buy is not None:
                item = f[j,slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)[buy-L.A_BUY]
                exclusive = round(5*float(item[2]))+round(10*float(f[j,11]))>round(10*float(f[j,7]))
                self.matches["alternative"][h] = (a==L.A_UPGRADE,round(20*float(f[j,0])),exclusive)
        return None


def run():
    field,cat,_,_ = market.order.study.inputs()
    result, qualifies = {},{"original":True,"alternative":True}
    for s in market.SEEDS:
        actors = market.mid.actors(cat,s)
        warm = market.order.study.restore(cat,"ordinary",s,1536)[0].eval()
        counts = {k:Counter() for k in qualifies}
        for i,key in enumerate(market.KEYS[:16]):
            dest = OUT/str(s)/f"block-{i:03}.json"
            if train.base.paused():
                return
            if not dest.exists():
                ref = train.mix.read(market.OUT/str(s)/f"block-{i:03}.json")
                expected = market.archive(Path(ref["path"]),ref["sha256"])["early1536"]
                controller = []
                def create(*args):
                    ctl = Coverage(*args)
                    controller.append(ctl)
                    return ctl
                with patch.object(fork,"Controller",create):
                    rows,cost,_,_ = fork.play(field,cat,actors,warm,None,s,key,"natural")
                if any(any(a[k]!=b[k] for k in ("native_seed","actions","sources","first_fee"))
                       for a,b in zip(rows,expected,strict=True)):
                    raise ValueError("Public coverage diverged from original tape")
                train.store.freeze(dest,dict(key=key,old=ref["sha256"],roots=[r["native_seed"] for r in rows],
                    matches=controller[0].matches,cost=cost))
            for name,items in train.mix.read(dest)["matches"].items():
                for item in items:
                    counts[name]["origins"] += 1
                    if item is not None:
                        pay,_,exclusive = item
                        counts[name]["pay" if pay else "buy"] += 1
                        counts[name]["exclusive"] += bool(exclusive)
        result[s] = counts
        for k,v in counts.items():
            qualifies[k] &= v["origins"]==512 and v["pay"]>=8 and v["buy"]>=32
    selected = next((k for k in qualifies if qualifies[k]),None)
    train.store.freeze(OUT/"results.json",dict(counts=result,coverage=qualifies,selected=selected,
        optimization_steps=0,terminal_ranks_used=0,new_origins=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with train.mix.research.run_lock(OUT),train.base.p.replay.recover.deferred_opponent_discover(),market.order.native_support():
        register()
        if mode=="run":
            run()
