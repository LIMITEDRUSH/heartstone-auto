"""Describe paired raw outcomes and realized Blood Gem growth across disjoint practice/consolidation windows."""
import argparse
from pathlib import Path

import train_gem_economy37 as fit

np, r, mix, c, store = fit.np, fit.r, fit.mix, fit.c, fit.store
OUT = fit.OUT/"learning"
WINDOWS = {16:1, 64:17, 128:65}
COLUMNS = ("negative_raw_placement","first","top4","eighth","paid_game","T10_observed","T10_tier5_or_more",
           "positive_permanent_gem_bonus","retained_any_gem_stats","both_bonus_and_retention","mean_achieved",
           "T10_gem_stats_per_opening","T10_total_atk_hp_per_opening")


def metrics(g):
    t=g["gem_landmarks"].get("10", {})
    marks=list(g["gem_landmarks"].values())
    return [-g["placement"],g["placement"]==1,g["placement"]<=4,g["placement"]==8,
            any(u["price"]>0 for u in g["upgrades"]),bool(t),t.get("tier",0)>=5,
            any(z["extra"]>0 for z in marks),any(z["assigned"]>0 for z in marks),
            any(z["score"]>0 for z in marks),sum(z["score"] for z in marks)/len(fit.TURNS),
            t.get("assigned",0),t.get("body",0)]


def run(stop):
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),training=r.train.sha(fit.OUT/"protocol.json"),
        windows=WINDOWS,columns=COLUMNS,description="Use every stored original, both arms, exact shared native seed "
        "per pair, all origins including early losses with absent landmarks equal zero. Raw measure includes the "
        "fixed chance of exercise; logged conditional shift groups separately. Aggregate within update then over "
        "the declared window. Equal-seed interval resamples paired full update blocks independently within seed. "
        "Difference between these two particular evolving policies, not an interval over independent model fits. "
        "No new normal games or parameter updates. No change to the endpoint or held gate."))
    if not stop:
        return
    seeds,values,boots={},{},{}
    rng=np.random.default_rng(7318261)
    for seed in fit.SEEDS:
        arms={k:[] for k in fit.ROLES}
        for i in range(WINDOWS[stop],stop+1):
            keys=None
            for role in fit.ROLES:
                rec=mix.read(fit.receipt(seed,role,i))["tape"]
                path=Path(rec["path"])
                r.train.old.expect_sha(path,rec["sha256"])
                rows=c.read_gz(path)
                now=[(g["native_seed"],g["training_shift"],g["gem_exploration"]) for g in rows]
                if len(set(now))!=32 or (keys is not None and keys!=now):
                    raise ValueError("Opening or exploration assignment does not match")
                keys=now
                groups=[rows] if i>fit.PRACTICE else [rows,
                    [g for g in rows if g["gem_exploration"]==0],[g for g in rows if g["gem_exploration"]>0]]
                arms[role].append([np.mean([metrics(g) for g in group],axis=0) for group in groups])
        arrays={k:np.array(v) for k,v in arms.items()}
        seeds[seed]={k:v.mean(0).tolist() for k,v in arrays.items()}
        diff=arrays["practice"][:,0,:]-arrays["rank"][:,0,:]
        values[seed]=diff.mean(0)
        boots[seed]=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(1)
        seeds[seed]["paired_difference"]=values[seed].tolist()
    store.freeze(OUT/f"updates-{WINDOWS[stop]:03}-{stop:03}.json",dict(columns=COLUMNS,
        groups=["all"] if stop>fit.PRACTICE else ["all","no_gem_shift","positive_gem_shift"],seeds=seeds,
        origins_per_seed_arm=32*(stop-WINDOWS[stop]+1),difference=np.mean(list(values.values()),axis=0).tolist(),
        interval=np.quantile(np.mean(list(boots.values()),axis=0),[.025,.975],axis=0).T.tolist()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stop",type=int,choices=(0,*WINDOWS))
    run(cli.parse_args().stop)
