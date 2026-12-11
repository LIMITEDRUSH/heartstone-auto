"""Factor the two learned economic policies on fresh normal training-bank lobbies."""
import argparse
from pathlib import Path

import train_opening_economy37 as opening

mix, donor, c, np = opening.mix, opening.donor, opening.c, opening.np
OUT = mix.research.OUT/"opening-economy-24-components"
BLOCKS = tuple(718_200_000 + 64*i for i in range(4))
LEVEL = 24


def controller(expert, learned_pay, learned_ops):
    u = opening.econ.L.A_UPGRADE
    def score(f, ids, logits, lanes):
        base = expert.prior.project(f,ids,logits,np.broadcast_to(expert.anchor,(len(f),len(expert.anchor))))
        if not learned_pay and not learned_ops:
            return base
        other = expert(f,ids,logits,lanes)
        if learned_pay and learned_ops:
            return other
        payment, operating = (other,base) if learned_pay else (base,other)
        chosen = operating.argmax(1)
        paid = (f[:,11]>0) & np.isfinite(logits[:,u])
        pay_now = paid & (payment.argmax(1)==u)
        decline = paid & ~pay_now & (chosen==u)
        if decline.any():
            alternatives = operating[decline].copy()
            alternatives[:,u] = -np.inf
            if not np.isfinite(alternatives).any(1).all():
                raise ValueError("Declined paid upgrade without a legal alternative")
            chosen[decline] = alternatives.argmax(1)
        chosen[pay_now] = u
        z = operating.copy()
        j = np.arange(len(f))
        z[j,chosen] = operating.max(1)+1.
        return z
    return score


def interval(diff):
    draws = np.random.default_rng(718300000).choice(diff, (10000,len(diff))).mean(1)
    return dict(gain=float(np.mean(diff)),fixed_bank_95=np.quantile(draws,[.025,.975]).tolist())


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,_,ref=opening.train.field.inputs()
        head=mix.read(donor.HEAD)
        parents=opening.BASE
        evidence={s:opening.OUT/"dev"/f"{LEVEL}-{s}"/"metrics.json" for s in parents}
        params={s:opening.OUT/str(s)/f"gen-{LEVEL:03d}.json" for s in parents}
        hashes=lambda paths:{s:opening.train.sha(p) for s,p in paths.items()}
        opening.store.freeze(OUT/"protocol.json",dict(
            blocks=BLOCKS,normal_lobbies_per_block=32,all_policies=7,terminal_games=896,
            scope="Training-side mechanism study, 185 previously seen sources; all native lobby and opponent draws fresh. No ground truth for optimal timing or new human sources.",
            preset="Gen24 dual positive original-parent normal screening already observed. Diagnose its active components; no checkpoint or mixed arm is promoted from this study.",
            prior_observed=hashes(evidence),candidates=hashes(params),head=head,
            anchor=opening.train.sha(donor.ANCHOR),timing=opening.train.sha(opening.OUT/"training-source-timing.json"),
            bank=ref["replay_banks"]["warmstart"],native=engine.build_info()["source_hash"],
            code={p.name:opening.train.sha(p) for p in (Path(__file__),Path(opening.econ.__file__),Path(mix.games.__file__),Path(donor.war.__file__))},
            intervention="At every ordinary decision with a legal positive-price upgrade, the designated investment expert decides whether to take it versus all its own legal alternatives. When it declines, take the operating expert's highest-scoring legal alternative. Free upgrades and all other actions are entirely the operating expert's responsibility. All action masks, tie breaking, opponents, rewards and full rules are shared.",
            contrasts=["donor minus investment only","operations only minus both","donor minus operations only",
                       "investment only minus both","interaction: timing gain with learned operations minus timing gain with donor operations",
                       "donor minus both"],
            statistics="Raw terminal placement, positive means benefit of the named addition. Per-seed and equal-seed paired lobby bootstrap 95%, conditional on the fixed training bank; no independent source or formal test. No selection of a winning component or optimality label."))
        if register or (OUT/"results.json").exists():
            return
        opening.train.old.expect_sha(Path(head["path"]),head["sha256"])
        donor.torch.set_num_threads(1);donor.torch.cuda.set_per_process_memory_fraction(.22)
        net=c.load_policy(head["path"],"cuda")
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        (field,order)=mix.fields(bank,raw)[0][0]
        prior=donor.war.Composition(catalog,raw)
        scores={}
        for s,p in params.items():
            expert=opening.econ.Economy(prior,mix.read(donor.ANCHOR)["weights"],
                mix.read(opening.OUT/"training-source-timing.json")["median_first_observed_turn"],mix.read(p)["params"])
            if not scores:
                scores["donor"]=controller(expert,False,False)
            for tag,payment,operations in (("investment",True,False),("operations",False,True),("both",True,True)):
                scores[f"{s}-{tag}"]=controller(expert,payment,operations)
        measures={};ranks={};identity=None
        for label,rule in scores.items():
            rows=[]
            for key in BLOCKS:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                path=OUT/label/f"{key}.json.gz"
                if not path.exists():
                    _,_,rr=mix.games.rollout(engine,field,net,key,32,rule,trace=True,source_order=order)
                    c.gzip_write(path,rr)
                rows.extend(c.read_gz(path))
            roots=[r["native_seed"] for r in rows]
            if len(set(roots))!=128 or any(not r["sources"] for r in rows) or (identity is not None and identity!=roots):
                raise ValueError("Incomplete or unmatched cold starts")
            identity=roots
            measures[label]=donor.dev.score(rows)
            ranks[label]=np.array([r["placement"] for r in rows])
            print(label,"normal rank",measures[label]["rank"],flush=True)
        delta={}
        for s in parents:
            dd=ranks["donor"];ed=ranks[f"{s}-investment"];de=ranks[f"{s}-operations"];ee=ranks[f"{s}-both"]
            delta[s]=dict(timing_on_donor=dd-ed,timing_on_specialist=de-ee,
                          operations_on_donor=dd-de,operations_on_specialist=ed-ee,
                          interaction=(de-ee)-(dd-ed),combined=dd-ee)
        pooled={k:interval(np.mean([v[k] for v in delta.values()],axis=0)) for k in delta[19001]}
        opening.store.freeze(OUT/"results.json",dict(absolute=measures,by_seed={s:{k:interval(a) for k,a in v.items()}
            for s,v in delta.items()},equal_seeds=pooled,independent_native_starts=128,terminal_games=896))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
