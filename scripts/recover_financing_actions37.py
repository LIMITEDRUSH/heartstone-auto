"""Repair numerical tie divergence before a sale, retaining the kept arm and original frozen fit."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import recover_common_prefix37 as recovery


sale, paid = recovery.sale, recovery.paid
OUT = sale.OUT / "recovery-124"


@contextmanager
def align():
    play, forward, menu = sale.play, sale.Financer.forward, sale.exam.MenuPolicy.forward
    reference, fixes = {}, []
    def score(ctl,*args):
        ctl.pre_sale_scores = menu(ctl,*args)
        return ctl.pre_sale_scores
    def choices(ctl,f,ids,mask,hero):
        out = forward(ctl,f,ids,mask,hero)
        for j,slot in enumerate(ctl.slots):
            h = slot//8
            if ctl.pivots[h] is not None:
                continue
            at = int(ctl.at[h])
            key = (ctl.origins[h],at)
            sig = sale.fit.signature(f[j].numpy(),ids[j].numpy(),sale.np.packbits(mask[j].numpy()),hero[j].numpy())
            chosen = int(ctl.proposed[j])
            if ctl.arm == "keep":
                reference[key] = sig,chosen
                continue
            expected,action = reference[key]
            if sig != expected or not mask[j,action]:
                raise ValueError("Unmatched pre-sale public state")
            if chosen != action:
                gap = float(ctl.pre_sale_scores[j,chosen]-ctl.pre_sale_scores[j,action])
                if not abs(gap) <= recovery.TOL:
                    raise ValueError("Non-numerical pre-sale action discrepancy")
                ctl.proposed[j] = action
                out[j].zero_()
                out[j,action] = 1.
                fixes.append(dict(root=key[0],step=at,role=ctl.arm,original=chosen,common=action,gap=gap))
        return out
    def run_pair(field,cat,weights,enum,arm,s,key):
        if arm=="keep":
            reference.clear()
            fixes.clear()
        result = play(field,cat,weights,enum,arm,s,key)
        if arm=="trade" and fixes:
            recovery.frozen(sale.OUT/"recovery-124"/f"adjustments-{s}-{key}.json",fixes)
        return result
    with patch.object(sale,"play",run_pair),patch.object(sale.Financer,"forward",choices),patch.object(sale.exam.MenuPolicy,"forward",score):
        yield


def main(mode):
    recovery.frozen(OUT/"amendment.json",dict(code=recovery.digest(Path(__file__)),original=recovery.digest(sale.OUT/"protocol.json"),
        models=recovery.digest(sale.OUT/"models.json"),incident=recovery.digest(OUT/"diagnosis.json"),
        repair="Before any pivot, preserve the keep arm's actual action only on identical complete public input, "
               "native legal choice and priority difference <=2e-6. A no-pivot opening therefore reproduces the "
               "same unchanged actions and terminal in all arms. Strict original assertions and sale identity tests "
               "remain active. All fixed roots kept; no terminal rank entered the repair or the already locked fit."))
    field,cat,_,_ = paid.order.study.inputs()
    with paid.base.p.replay.recover.deferred_opponent_discover(),paid.order.native_support(),paid.mix.research.run_lock(sale.OUT):
        if mode=="verify":
            s,i=29003,124
            weights=sale.mid.actors(cat,s)
            canonical=sale.history.catalog()
            tiers=paid.np.zeros(len(canonical),int)
            for k,x in cat.cards.items(): tiers[k]=x["tier"] or 0
            with patch.multiple(sale,OUT=OUT/"fixture",RUN=sale.RUN/"recovery-124/fixture"),recovery.sale_recovery(),align():
                sale.batch(field,cat,weights,(canonical,tiers),s,i,sale.KEYS[i],False)
                ref=recovery.read(sale.OUT/str(s)/f"block-{i:03}.json")
                fixes=recovery.read(sale.OUT/"recovery-124"/f"adjustments-{s}-{sale.KEYS[i]}.json")
            recovery.frozen(OUT/"verified.json",dict(seed=s,block=i,unchanged_models=recovery.digest(sale.OUT/"models.json"),
                fixes=fixes,engineering_cost=ref["costs"],scored=0))
        else:
            if not (OUT/"verified.json").exists():
                raise ValueError("Original financing block has not passed")
            with recovery.sale_recovery(),align():
                sale.protocol()
                sale.run()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("verify","run"))
    paid.torch.set_num_threads(1)
    main(p.parse_args().mode)
