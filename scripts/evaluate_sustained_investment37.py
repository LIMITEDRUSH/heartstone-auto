"""Measure what each trained actor does with the same early funding and when left to decide for itself."""
import argparse
from pathlib import Path

import train_sustained_investment37 as fit
import evaluate_sequential_payment37 as pay

base, c, mix, r, store, np = fit.base, fit.c, fit.mix, fit.r, fit.store, fit.np
ROLES = ("initial", "matched", "sustained")
FUNDING = {"autonomous":None, "high":.70, "low":.15}


def plan():
    store.freeze(fit.OUT/"evaluation-protocol.json",dict(code=r.train.sha(Path(__file__)),
        training=r.train.sha(fit.OUT/"protocol.json"),deployment_observer=r.train.sha(Path(pay.__file__)),
        comparisons="Principal continuation contrast is raw placement matched-high minus sustained-high. "
        "Use identical root/turn random coin and real legal affordability in each arm. A different shop or "
        "eligibility may result from different earlier economic decisions. Decompose scheduled first-gate payments "
        "from later autonomous payments (free recorded separately). A deployment in the high arm is a response "
        "to a funding regime, not proof of timing competence. Compare same-weight low and high regimes and neutral "
        "in full, and each trained role to unchanged initial for all three funding modes. Root-bootstrap paired "
        "across all roles AND seeds on the shared panel, 95% descriptive for the fixed training library only. "
        "Source identity indexed at all rounds; restored raw-rank, first/top4/eighth and paid-to-field evidence. "
        "The absolute numerical gates and disjoint interim/final key families are in the parent protocol."))


def exposure(seed, i):
    numerator={k:0 for k in (-1,1)}
    counts={k:0 for k in numerator}
    for step in range(fit.START+17,i+1):
        groups=mix.read(fit.receipt(seed,step))["groups"]
        for k in counts:
            numerator[k]+=groups[str(k)]["tier5_by10"]
            counts[k]+=groups[str(k)]["origins"]
    return dict(high=numerator[1],low=numerator[-1],high_n=counts[1],low_n=counts[-1],
                rate_difference=numerator[1]/counts[1]-numerator[-1]/counts[-1])


def summarize(blocks, mode):
    result=pay.baseline.summarize(blocks)
    rows=sum(blocks,[])
    result["first_menu"]=fit.prior.coverage(rows)
    assigned=sum(sum(e["action"]==fit.L.A_UPGRADE for e in g["gate_events"]) for g in rows) if mode!="autonomous" else 0
    result["assigned_paid_actions"]=assigned
    result["unassigned_paid_actions"]=result["paid"]-assigned
    result["higher_tier_fielded_games"]=sum(
        any(e["board"] and e["board"][1]<=e["paid"]["turn"]+1 for e in g["acquisitions"]) for g in rows)
    return result


def run(stage):
    interim=stage=="interim"
    i=fit.FIRST if interim else fit.END
    keys=[(761735037 if interim else 771735037)+64*j for j in range(6 if interim else 12)]
    if not interim and not mix.read(fit.OUT/"interim/results.json")["qualifies"]:
        raise ValueError("No further evaluation after failed interim")
    out=fit.OUT/stage
    locked=mix.read(fit.OUT/("interim-locked.json" if interim else "locked.json"))
    if locked!={str(s):mix.read(fit.receipt(s,i))["checkpoint"] for s in fit.train.KEYS}:
        raise ValueError("Weights do not match the stage lock")
    store.freeze(out/"inputs.json",dict(models=locked,matched={s:mix.read(fit.prior.receipt(s,i))["checkpoint"]
        for s in fit.train.KEYS},initial=fit.prior.START, keys=keys,protocol=r.train.sha(fit.OUT/"evaluation-protocol.json")))
    if (out/"results.json").exists():
        return
    field,cat,_,_=fit.study.inputs()
    runs,absolute={},{}
    for s in fit.train.KEYS:
        for role in ROLES:
            model,_=fit.restore(cat,s,fit.START if role=="initial" else i,original=role!="sustained")
            for mode,prob in FUNDING.items():
                blocks=runs[s,role,mode]=[]
                for key in keys:
                    if base.paused():
                        return
                    path=out/str(s)/role/mode/f"{key}.json.gz"
                    if not path.exists():
                        with pay.track_deployments(cat) as events,pay.baseline.count_native_caps() as caps:
                            if prob is None:
                                rows,cost,_=fit.prior.play(field,model,s,key,"learned")
                            else:
                                rows,cost=fit.funding_test(field,model,s,key,prob)
                        for g,u,ends in zip(rows,events,caps,strict=True):
                            g.update(acquisitions=list(u.values()),cap_closes=ends,funding_mode=mode)
                        c.gzip_write(path,dict(rows=rows,cost=cost))
                    blocks.append(c.read_gz(path)["rows"])
                absolute[f"{s}-{role}-{mode}"]=summarize(blocks,mode)
    base.source_parity(runs)
    for blocks in runs.values():
        if len({g["native_seed"] for g in sum(blocks,[])})!=len(keys)*32:
            raise ValueError("Missing independent shared origins")
    comparisons,combined,check,cover={},{},{},{}
    for s in fit.train.KEYS:
        cover[s]=exposure(s,i)
        for mode in FUNDING:
            for role in ("matched","initial"):
                d=r.compare.compare(runs[s,"sustained",mode],runs[s,role,mode],False)
                comparisons[f"{s}-{mode}-vs-{role}"]=r.compare.interval(d)
                combined.setdefault(f"{mode}-vs-{role}",[]).append(d)
        for role in ROLES:
            d=r.compare.compare(runs[s,role,"high"],runs[s,role,"low"],False)
            comparisons[f"{s}-{role}-high-vs-low"]=r.compare.interval(d)
        benefit=comparisons[f"{s}-high-vs-matched"]["estimate"][0]
        neutral,_,top,eighth=comparisons[f"{s}-autonomous-vs-matched"]["estimate"]
        high=absolute[f"{s}-sustained-high"]
        auto=absolute[f"{s}-sustained-autonomous"]
        check[str(s)]=bool(cover[s]["rate_difference"]>=.20 and benefit>0 and neutral>=-.20 and high["higher_tier_fielded_games"]>=8)
        if not interim:
            check[str(s)] &= (neutral>0 and comparisons[f"{s}-autonomous-vs-initial"]["estimate"][0]>0 and
                              auto["higher_tier_fielded_games"]>=16 and auto["paid_games"]>0 and auto["first"]>=1
                              and top>=-.02 and eighth<=.02)
    pooled={k:r.compare.interval(np.mean(v,axis=0)) for k,v in combined.items()}
    high,auto=pooled["high-vs-matched"],pooled["autonomous-vs-matched"]
    check["continuation"]=high["estimate"][0]>=.10 and high["interval"][0][0]>0
    if not interim:
        check["neutral"]=auto["estimate"][0]>=.20 and auto["interval"][0][0]>0
    store.freeze(out/"results.json",dict(absolute=absolute,paired=comparisons,equal=pooled,
        training_coverage=cover,gates=check,qualifies=all(check.values())))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","interim","endpoint"))
    mode=cli.parse_args().mode
    plan()
    if mode!="register":
        fit.torch.set_num_threads(1)
        with mix.research.run_lock(fit.OUT/mode),base.p.replay.recover.deferred_opponent_discover(),fit.train.native_support():
            run(mode)
