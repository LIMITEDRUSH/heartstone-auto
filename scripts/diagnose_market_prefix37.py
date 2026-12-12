"""Reproduce two failed common-prefix checks without updating any model or admitting a result."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import learn_sale_financing37 as sale
import train_postpayment_ppo37 as paid
from describe_reverse_warbands37 import frozen


def compare(repo, name, data, traces, costs, destination="recovery"):
    first = next(iter(data))
    differences = []
    for role, rows in data.items():
        if role == first:
            continue
        for h, (x, y) in enumerate(zip(data[first], rows, strict=True)):
            if name == "sale":
                pivot = x["pivot"]
                end = pivot["at"] if pivot else len(x["actions"])
                fields = [k for k in ("prefix_hash", "pivot", "fee") if x[k] != y[k]]
            else:
                fee = x["first_fee"]
                end = fee["at"] + 1 if fee else len(x["actions"])
                fields = [k for k in ("prefix_hash", "first_fee") if x[k] != y[k]]
            a, b = x["actions"][:end], y["actions"][:end]
            if a != b:
                fields.append("actions")
            if not fields:
                continue
            left, right = traces[first][h], traces[role][h]
            all_steps = sorted(set(left) | set(right))
            action_at = next((j for j,(p,q) in enumerate(zip(a,b)) if p != q), None)
            state_at = next((j for j in all_steps if j < end and
                             left.get(j,{}).get("sig") != right.get(j,{}).get("sig")), None)
            mark = action_at if action_at is not None else state_at
            info = dict(lane=h, native_seed=x["native_seed"], other=role, fields=fields,
                        action_at=action_at, state_at=state_at, end=end)
            if name == "sale":
                info.update(reference_pivot=pivot, other_pivot=y["pivot"])
            if mark is not None:
                info["before"] = [t.get(mark) for t in (left, right)]
            differences.append(info)
    frozen(repo / destination / "diagnosis.json", dict(case=name, mismatches=differences,
            unscored_engineering_cost=costs, block_roles=list(data)))


def main(name, block=32):
    paid.torch.set_num_threads(1)
    field, cat, _, _ = paid.order.study.inputs()
    rows, traces, costs = {}, {}, {}
    ordinary_forward = paid.exam.MenuPolicy.forward
    def inspect(ctl, f, ids, mask, hero):
        scores = ordinary_forward(ctl, f, ids, mask, hero)
        for j, slot in enumerate(ctl.slots):
            h = slot//8
            if (name == "sale" and ctl.pivots[h] is not None) or (name == "paid" and ctl.fees[h] is not None):
                continue
            top = scores[j].topk(3)
            trace[h][int(ctl.at[h])] = dict(sig=paid.fit.signature(f[j].numpy(),ids[j].numpy(),
                paid.np.packbits(mask[j].numpy()),hero[j].numpy()).hex(),
                order=top.indices.tolist(), z=top.values.tolist(), row=j, batch=len(f))
        return scores
    with ExitStack() as stack:
        stack.enter_context(paid.base.p.replay.recover.deferred_opponent_discover())
        stack.enter_context(paid.order.native_support())
        stack.enter_context(patch.object(paid.exam.MenuPolicy,"forward",inspect))
        if name == "sale":
            seed, key = 29003, sale.KEYS[block]
            models = sale.mid.actors(cat,seed)
            canonical = sale.history.catalog()
            tiers = paid.np.zeros(len(canonical),int)
            for cid, x in cat.cards.items():
                tiers[cid] = x["tier"] or 0
            for role in sale.ARMS:
                trace = traces[role] = [{} for _ in range(32)]
                rows[role], costs[role] = sale.play(field,cat,models,(canonical,tiers),role,seed,key)
            compare(sale.OUT,name,rows,traces,costs,"recovery" if block==32 else f"recovery-{block}")
        else:
            seed, key = 19001, paid.KEYS[19001]+128*80
            net,head,_ = paid.restore(cat,seed,"public",79)
            for role in range(4):
                trace = traces[role] = [{} for _ in range(32)]
                rows[role], costs[role], _ = paid.play(field,cat,net,head,seed,key,role,True)
            compare(paid.OUT,name,rows,traces,costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("paid","sale"))
    parser.add_argument("--sale-block",type=int,default=32)
    args = parser.parse_args()
    main(args.case,args.sale_block)
