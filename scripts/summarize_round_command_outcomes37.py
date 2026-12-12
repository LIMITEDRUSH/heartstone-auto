"""Summarize completed randomized recruitment commands without using hindsight as a training label."""
from pathlib import Path

import evaluate_native_round_options37 as check

OUT=check.OUT/"terminal-coverage"


def run():
    store,np,c = check.store,check.np,check.c
    path=OUT/"results.json"
    if path.exists():
        return
    store.freeze(OUT/"definition.json",dict(code=check.r.train.sha(Path(__file__)),
        completed=check.r.train.sha(check.OUT/"results.json"),
        scope="Exploratory reanalysis of all completed execution roots. Outcomes already exposed. "
              "Paired factorial effects concern the assigned whole-round controller and all its ensuing actions. "
              "They do not estimate the causal effect of actually paying among compliers. Best realized rank across "
              "the five branches uses end results and is an unattainable per-sample oracle, informative only about "
              "this single round and these recorded futures. The multi-round training and cold-start criteria are "
              "already frozen, and no oracle decision or winner identity enters any model."))
    result={}
    for seed in check.fit.dataset.SEEDS:
        rows={a:sum((c.read_gz(check.OUT/str(seed)/str(a)/f"{k}.json.gz")["rows"] for k in check.KEYS),[]) for a in check.ROLES}
        for a in check.ROLES:
            check.parity(rows[-1],rows[a])
        rank=np.array([[r["placement"] for r in rows[a]] for a in check.ROLES])
        if rank.shape!=(5,256):raise ValueError("Missing paired terminal")
        turn=np.array([r["assigned_turn"] for r in rows[-1]])
        clone,a,b,d,e=rank
        pay=((a+b)-(d+e))*.5
        trade=((a+d)-(b+e))*.5
        anywin=rank.min(0)==1
        result[str(seed)] = dict(roots=256,first_in_some_branch=int(anywin.sum()),first_with_clone=int((clone==1).sum()),
            first_only_with_intervention=int((anywin & (clone!=1)).sum()),first_in_two_or_more=int(((rank==1).sum(0)>=2).sum()),
            hindsight_best_rank=float(rank.min(0).mean()),hindsight_gain_over_unchanged=check.estimate(clone-rank.min(0)),
            rank_gain_assigned_payment=check.estimate(pay),rank_gain_assigned_trade=check.estimate(trade),
            by_assigned_turn={label:dict(n=int(use.sum()),payment=check.estimate(pay[use]),trade=check.estimate(trade[use]))
                              for label,use in (("3-5",turn<=5),("6-8",(turn>=6)&(turn<=8)),("9-10",turn>8))})
    store.freeze(path,result)


if __name__=="__main__":
    run()
