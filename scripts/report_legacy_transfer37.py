"""Check handoffs and describe all reached prefixes on the locked native transfer tapes."""
from collections import Counter
from pathlib import Path

import evaluate_legacy_operations37 as trial

c, np, L = trial.c, trial.np, trial.L
OUT=trial.OUT


def first_paid(row):
    return next((x for x in row["upgrades"] if x["price"]>0),None)


def range_summary(rows):
    cadence=Counter()
    change=Counter()
    paid_then_actions=Counter()
    for row in rows:
        paid=first_paid(row)
        if paid:
            cadence[(paid["turn"],paid["from_tier"])]+=1
            after=row["actions"][paid["decision"]+1:]
            kinds=dict(buy=any(L.A_BUY<=a<L.A_SELL for a in after),
                       deploy=any(L.A_PLAY<=a<L.A_MOVE for a in after),
                       sell=any(L.A_SELL<=a<L.A_ACTIVATE for a in after),
                       roll=L.A_REFRESH in after)
            for k,v in kinds.items():paid_then_actions[k]+=int(v)
            paid_then_actions["buy_deploy_and_sell"]+=all(kinds[k] for k in ("buy","deploy","sell"))
        if row["paid_legal"]:change["ever_legal_positive_fee"]+=1
        if row["paid_declined"]:change["ever_chose_other_at_positive_fee"]+=1
    ends={}
    for turn in (3,6,9,12,15):
        played=[e for row in rows for e in row["end_turn"] if e["turn"]==turn]
        if played:
            ends[turn]=dict(observed=len(played),mean_tier=float(np.mean([e["tier"] for e in played])),
                mean_size=float(np.mean([e["size"] for e in played])),
                median_atk_plus_hp=float(np.median([e["total_atk_hp"] for e in played])))
    return dict(origins=len(rows),paid_first_turn_and_previous_tier=[[t,k,n] for (t,k),n in sorted(cadence.items())],
                positive_fee_opportunities=dict(change),postpayment_game_counts=dict(paid_then_actions),
                end_turn_conditioned_on_ending_that_recruit=ends)


def main():
    if not (OUT/"normal/results.json").exists():
        raise ValueError("Finish all prespecified paired roots before comparing behavior")
    runs={k:sum([c.read_gz(OUT/"normal"/k/f"{key}.json.gz") for key in trial.KEYS],[]) for k in trial.ROLES}
    all_rows={}
    for s in trial.SEEDS:
        verification=[]
        for eco,suffix in zip(runs[f"{s}-economic"],runs[f"{s}-suffix"],strict=True):
            if eco["native_seed"]!=suffix["native_seed"] or first_paid(eco)!=first_paid(suffix):
                raise ValueError("Different origin or different first actual paid choice")
            payment=first_paid(eco)
            cut=payment["decision"]+1 if payment else len(eco["actions"])
            if eco["actions"][:cut]!=suffix["actions"][:cut]:
                raise ValueError("Prefix changed before the declared handoff")
            if not payment and any(eco[k]!=suffix[k] for k in ("actions","placement","sources","end_turn")):
                raise ValueError("Never-paid control diverged")
            a,b=eco["actions"],suffix["actions"]
            first=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
            if first is None and len(a)!=len(b):raise ValueError("One equal action history stopped prematurely")
            verification.append(dict(native=eco["native_seed"],cut=cut,payment=payment,
                first_changed=first,rank_change=eco["placement"]-suffix["placement"]))
        c.gzip_write(OUT/f"prefix-{s}.json.gz",verification)
        all_rows[s]=dict(identical_through_payment=len(verification),actual_handoff=sum(bool(x["payment"]) for x in verification),
            changed_after_handoff=sum(x["first_changed"] is not None for x in verification))
    trial.store.freeze(OUT/"behavior.json",dict(source=trial.r.train.sha(OUT/"normal/results.json"),
        code=trial.r.train.sha(Path(__file__)),handoff=all_rows,absolute={k:range_summary(v) for k,v in runs.items()},
        caveat="Buy/play/sell counts describe operations after natural spending; these raw families need not refer to the same entity. Warband statistics condition on reaching and explicitly ending the named recruit. Neither establishes counterfactual upgrade value."))


if __name__=="__main__":main()
