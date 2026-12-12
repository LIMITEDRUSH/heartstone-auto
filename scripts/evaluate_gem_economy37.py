"""Compare locked normal-game recruit policies after specialized practice and raw-rank consolidation."""
import argparse
from pathlib import Path

import train_gem_economy37 as fit
import evaluate_sequential_payment37 as pay

base, c, mix, np, r, store = fit.base, fit.c, fit.mix, fit.np, fit.r, fit.store
OUT = fit.OUT / "evaluation"
KEYS = tuple(751735037 + 64*j for j in range(8))


def register():
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)), parent=r.train.sha(fit.OUT/"protocol.json"),
        keys=KEYS,roles=("inherited",*fit.ROLES),observer=r.train.sha(Path(pay.__file__)),
        analysis="Complete cold starts, all roles both training seeds same eight x 32 root identifiers, greedy "
        "with both exploration shifts zero. Original signed rank gain and first/top4/eighth differences. Resample "
        "jointly by root across roles and training seeds in the fixed 185-source library. Starting actor is the "
        "unchanged update 96 with zero-initialized practice scaffold. Exact postpayment entity criterion from "
        "sequential-payment study. Score achieved averaged over ALL openings, absences zero, raw numerator and "
        "conditional populations separate. Diagnostic milestone 64 comes only from existing on-policy training "
        "tapes; held evaluation is at 128 after 64 further purely terminal-reward updates."))


def measure(runs):
    base.source_parity(runs)
    absolute, paired, deltas, gates = {}, {}, [], {}
    for seed in fit.SEEDS:
        achieved = {}
        for role in ("inherited",*fit.ROLES):
            blocks = runs[seed,role]
            rows = sum(blocks, [])
            if len({g["native_seed"] for g in rows})!=256 or any(g["gem_exploration"]!=0 or g["training_shift"]!=0 for g in rows):
                raise ValueError("Incomplete or non-greedy held origins")
            q = absolute[f"{seed}-{role}"] = pay.baseline.summarize(blocks)
            metrics = fit.rewards(rows)
            q.update(reached=[sum(str(t) in g["gem_landmarks"] for g in rows) for t in fit.TURNS],
                     retained_gem_stats=[sum(g["gem_landmarks"].get(str(t),{}).get("assigned",0) for g in rows)
                                         for t in fit.TURNS],
                     joint_positive_games=int((metrics.max(1)>0).sum()), achieved=metrics.mean(0).tolist(),
                     payment=fit.fit.coverage(rows),
                     higher_tier_deployment_games=sum(
                         any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1 for e in g["acquisitions"])
                         for g in rows))
            achieved[role] = metrics.mean(1)
        p = absolute[f"{seed}-practice"]
        passed = p["first"]>=1 and p["higher_tier_deployment_games"]>=16
        for role in ("inherited","rank"):
            d = r.compare.compare(runs[seed,"practice"],runs[seed,role],False)
            stat = paired[f"{seed}-vs-{role}"] = r.compare.interval(d)
            gain, _, top, eighth = stat["estimate"]
            passed &= gain>0
            if role=="rank":
                deltas.append(d)
                passed &= top>=-.02 and eighth<=.02 and float((achieved["practice"]-achieved[role]).mean())>0
            stat["mean_joint_score_difference"] = float((achieved["practice"]-achieved[role]).mean())
        gates[str(seed)] = bool(passed)
    equal = r.compare.interval(np.mean(deltas,axis=0))
    gates["equal"] = equal["estimate"][0]>=.10 and equal["interval"][0][0]>0
    return dict(absolute=absolute,paired=paired,equal=equal,gates=gates,qualifies=all(gates.values()))


def run():
    locks = mix.read(fit.OUT/"locked.json")
    if locks!={f"{s}-{role}":mix.read(fit.receipt(s,role,fit.END))["checkpoint"] for s in fit.SEEDS for role in fit.ROLES}:
        raise ValueError("Unexpected checkpoint identities")
    store.freeze(OUT/"lock.json",dict(endpoints=locks,design=r.train.sha(OUT/"protocol.json"),
                                       inherited=mix.read(fit.OUT/"protocol.json")["starts"]))
    if (OUT/"results.json").exists():
        return
    field,cat,_,_=fit.study.inputs()
    runs={}
    for s in fit.SEEDS:
        for role in ("inherited",*fit.ROLES):
            model=fit.restore(cat,s,"rank" if role=="inherited" else role,0 if role=="inherited" else fit.END)[0]
            blocks=runs[s,role]=[]
            for key in KEYS:
                if base.paused():
                    return
                path=OUT/str(s)/role/f"{key}.json.gz"
                if not path.exists():
                    with pay.track_deployments(cat) as units, pay.baseline.count_native_caps() as caps:
                        rows,cost,_=fit.play(field,model,s,key,"learned")
                    for g,u,k in zip(rows,units,caps,strict=True):
                        g.update(acquisitions=list(u.values()),cap_closes=k)
                    c.gzip_write(path,dict(rows=rows,cost=cost))
                blocks.append(c.read_gz(path)["rows"])
    store.freeze(OUT/"results.json",measure(runs))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","run"))
    mode=parser.parse_args().mode
    register()
    if mode=="run":
        fit.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),fit.train.native_support():
            run()
