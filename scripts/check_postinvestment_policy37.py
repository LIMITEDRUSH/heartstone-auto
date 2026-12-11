"""Prospective normal-start test of the learned recruit policy after voluntary payment."""
import argparse
from pathlib import Path

import compare_economic_components37 as parts
import evaluate_operating_donor37 as metrics

mix, c, np, donor, opening = parts.mix, parts.c, parts.np, parts.donor, parts.opening
OUT = mix.research.OUT/"economic-postpayment-24"
STARTS = tuple(727_100_000+64*i for i in range(6))


class AfterPayment:
    def __init__(self, expert, count):
        self.before = parts.controller(expert,True,False)
        self.after = parts.controller(expert,True,True)
        self.paid = np.zeros(count,bool)

    def __call__(self,f,cards,logits,lanes):
        before = ~self.paid[lanes]
        out = logits.copy()
        if before.any():
            idx = np.flatnonzero(before)
            scores = self.before(f[idx],cards[idx],logits[idx],lanes[idx])
            out[idx] = scores
            took = (scores.argmax(1)==opening.econ.L.A_UPGRADE) & (f[idx,11]>0)
            self.paid[lanes[idx[took]]] = True
        if not before.all():
            idx = np.flatnonzero(~before)
            out[idx] = self.after(f[idx],cards[idx],logits[idx],lanes[idx])
        return out


def verify(a,b):
    if a["native_seed"]!=b["native_seed"]:
        raise ValueError("Different native start")
    def first(r):
        return next((u for u in r["upgrades"] if u["price"]>0), None)
    u,v = first(a),first(b)
    if u!=v:
        raise ValueError("The first actual payment must be identical in both arms")
    if u is None:
        if a["actions"]!=b["actions"] or a["placement"]!=b["placement"]:
            raise ValueError("Difference in a game with no actual positive-fee decision")
    else:
        cut = u["decision"]+1
        if a["actions"][:cut]!=b["actions"][:cut] or a["actions"][cut-1]!=opening.econ.L.A_UPGRADE:
            raise ValueError("Pre-payment behavior differs")
    return u is not None


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=opening.train.field.inputs()
        trigger=mix.read(parts.OUT/"results.json")
        gains=[trigger["by_seed"][str(s)]["operations_on_specialist"]["gain"] for s in parents]
        if min(gains)<=0 or trigger["equal_seeds"]["operations_on_specialist"]["fixed_bank_95"][0]<=0:
            raise ValueError("No prospective operational signal from the preceding experiment")
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field,order=mix.fields(bank,raw)[0][0]
        prior=donor.war.Composition(catalog,raw)
        h=mix.read(donor.HEAD);anchor=mix.read(donor.ANCHOR)["weights"]
        timing_file=opening.OUT/"training-source-timing.json"
        timing=mix.read(timing_file)["median_first_observed_turn"]
        fitfiles={s:opening.OUT/str(s)/"gen-024.json" for s in parents}
        experts={s:opening.econ.Economy(prior,anchor,timing,mix.read(f)["params"]) for s,f in fitfiles.items()}
        spec=dict(trigger=opening.train.sha(parts.OUT/"results.json"),divergence=opening.train.sha(parts.OUT/"first-divergence.json"),
            starts=STARTS,halls_per_block=32,separate_normal_openings=192,total_terminal_games=1344,
            training_bank=ref["replay_banks"]["warmstart"],native=engine.build_info()["source_hash"],
            parents={s:d for s,(_,d) in parents.items()},head=h,anchor=opening.train.sha(donor.ANCHOR),
            timing=opening.train.sha(timing_file),economic_weights={s:opening.train.sha(f) for s,f in fitfiles.items()},
            programs={p.name:opening.train.sha(p) for p in (Path(__file__),Path(parts.__file__),Path(mix.games.__file__),
                     Path(opening.econ.__file__),Path(donor.war.__file__),Path(metrics.__file__))},
            hypothesis="An independently trained Gen24 normal recruit policy, enabled only after the first actually executed positive-cost upgrade, improves normal-start terminal placement relative to keeping donor operations for the full game under the same investment model. First payment must be identical, and unpaid games must be identical through terminal.",
            deployment="Before and including the first voluntary positive-price action both arms use the Gen24 decision of whether to pay and the donor's other actions. After payment A keeps this rule; B uses the entire same Gen24 policy. Subsequent investment may differ through altered observations. Native, free and passive tier changes never switch the controller.",
            controls="Both original 6M parents plus shared composition donor. Seven policies on identical native and training opponent draw keys. Primary contrast uses all 192 prescheduled roots including nonpayers. Seed-equal and seed-specific matched fixed-bank lobby bootstrap, positive raw rank benefit, first/top4/eighth deltas.",
            decision="Local post-payment effect supported for future training allocation only if both rank estimates are positive, equal-seed point estimate >=0.10 and its paired 95% lower bound >0. This selected development comparison cannot establish that investment timing is optimal or qualify a policy for sealed sources. No checkpoint or threshold search.")
        opening.store.freeze(OUT/"protocol.json",spec)
        if register or (OUT/"results.json").exists():
            return
        donor.torch.set_num_threads(1);donor.torch.cuda.set_per_process_memory_fraction(.22)
        labels={f"parent-{s}":(str(w),d,None,None) for s,(w,d) in parents.items()}
        labels["donor"]=(h["path"],h["sha256"],None,19001)
        for s in parents:
            for name in ("keep","switch"):
                labels[f"{name}-{s}"]=(h["path"],h["sha256"],name,s)
        records={}
        for label,(path,digest,name,s) in labels.items():
            opening.train.old.expect_sha(Path(path),digest)
            model=c.load_policy(path,"cuda")
            rr=[]
            for key in STARTS:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                dest=OUT/label/f"{key}.json.gz"
                if not dest.exists():
                    rule=None
                    if s is not None:
                        rule=AfterPayment(experts[s],32) if name=="switch" else parts.controller(experts[s],name=="keep",False)
                    _,_,rows=mix.games.rollout(engine,field,model,key,32,rule,trace=True,source_order=order)
                    if name=="switch" and [any(u["price"]>0 for u in r["upgrades"]) for r in rows]!=rule.paid.tolist():
                        raise ValueError("Predicted switch and accepted positive-fee action differ")
                    c.gzip_write(dest,rows)
                rr.extend(c.read_gz(dest))
            if len({r["native_seed"] for r in rr})!=192 or any(not r["sources"] for r in rr):
                raise ValueError("Incomplete native development panel")
            records[label]=rr
            print(label,"completed",len(rr),flush=True)
        out={};units=[]
        for s in parents:
            a,b=records[f"keep-{s}"],records[f"switch-{s}"]
            paid=[verify(v,w) for v,w in zip(a,b,strict=True)]
            comparison={}
            for name in [f"keep-{s}","donor",*[f"parent-{p}" for p in parents]]:
                u=metrics.compare([b],[records[name]],False)
                comparison[name]=metrics.interval(u)
                if name==f"keep-{s}":
                    units.append(u)
            out[s]=dict(comparisons=comparison,verified_shared_paid=sum(paid),
                identical_without_paid=len(a)-sum(paid),changed_after_paid=sum(x["actions"]!=y["actions"] for x,y in zip(a,b)))
        pooled=metrics.interval(np.mean(units,axis=0))
        passed=all(u[:,0].mean()>0 for u in units) and pooled["estimate"][0]>=.10 and pooled["interval"][0][0]>0
        opening.store.freeze(OUT/"results.json",dict(absolute={k:donor.dev.score(v) for k,v in records.items()},
            by_seed=out,both_after_vs_keep=pooled,passed_local=bool(passed),
            columns=["rank_gain","first_delta","top4_delta","eighth_delta"],terminal_games=1344,unique_starts=192))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
