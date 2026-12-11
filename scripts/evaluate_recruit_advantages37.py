"""Play probability-adjusted decisions over whole ordinary games with the learned stochastic policy."""
import argparse
from pathlib import Path

import train_recruit_advantages37 as fit

data,np,r,mix,c,store,L=fit.data,fit.np,fit.r,fit.mix,fit.c,fit.store,fit.L
OUT=fit.OUT/"normal"
KEYS=tuple(489_739_000+i*64 for i in range(8))


class Policy:
    def __init__(self,economic,weights,key,n,side=0):
        self.economic=economic;self.weights=weights
        self.random=[np.random.default_rng(np.random.SeedSequence([key,i,side,193])) for i in range(n)]
        self.seen=np.zeros((n,len(fit.TURNS)),bool)
        self.changed=np.zeros(n,int)

    def __call__(self,f,ids,original,lanes):
        reference=self.economic(f,ids,original,lanes).astype(float)/.5
        noisy=reference+np.stack([self.random[i].gumbel(size=L.N_ACTIONS) for i in lanes])
        turns=np.rint(f[:,0]*20).astype(int)
        for k,t in enumerate(fit.TURNS):
            ix=np.flatnonzero((turns==t)&~self.seen[lanes,k])
            if not len(ix):continue
            families,p=fit.distribution(f[ix],reference[ix]);use=fit.eligible(p)
            ix=ix[use];families=families[use]
            if not len(ix):continue
            self.seen[lanes[ix],k]=True
            before=noisy[ix].argmax(1)
            delta=fit.scores(fit.context(f[ix]),self.weights)
            noisy[ix]+=np.take_along_axis(delta,families,axis=1)
            self.changed[lanes[ix]]+=noisy[ix].argmax(1)!=before
        return noisy


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");fields=mix.fields(bank,raw)[0]
        head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),fit=r.train.sha(fit.OUT/"protocol.json"),
            parents={k:v[1] for k,v in parents.items()},head=head,keys=KEYS,bank=ref["replay_banks"]["warmstart"],
            policy="Exactly the fitted stochastic policy: use the fixed economic logits at temperature .5 and independent Gumbel choices at every native learner action. At up to four publicly identified contested decisions, tilt family odds with the fitted coefficients before choosing. Use identical learner noise keys across stochastic arms, separate from all native and opponent draws. Retain every game, even if its actual choices were unmodified. Compare with zero coefficients (original sampled economic policy), context-free intercepts, original greedy economics, and both original greedy six-million parents.",
            gate="On 256 fresh full-bank starts, both context-aware seeds must improve rank vs own greedy parent, greedy economic, stochastic economic and state-blind controls, show at least one changed choice and paid-followed-by-operation, and mean own-parent gain must be >=.10. Only then proceed to 40-source development. Deployment includes explicit policy randomness; each interval conditions on these fixed source opponents."))
        if register:return
        decision=mix.read(fit.OUT/"held.json")
        if not decision["eligible_for_normal"]:
            store.freeze(OUT/"skipped.json",dict(reason="The held regular-turn probability adjustment failed its prespecified gate",held=r.train.sha(fit.OUT/"held.json")));return
        locks=mix.read(fit.OUT/"locked.json");store.freeze(OUT/"locked.json",locks)
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.22)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);net=c.load_policy(head["path"],"cuda").eval()
        experts=data.controls.experts(catalog,raw);zeros=np.zeros((len(fit.FEATURES),len(fit.NAMES)))
        runs={}
        for seed in data.SEEDS:
            file=fit.OUT/str(seed)/"weights.json";r.train.old.expect_sha(file,locks[str(seed)])
            weights=mix.read(file)["weights"]
            for role in ("parent","economic","stochastic","state_blind","context"):
                model=net;name=f"{seed}-{role}";runs[name]=[]
                if role=="parent":
                    path,h=parents[seed];r.train.old.expect_sha(path,h);model=c.load_policy(path,"cuda").eval()
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    record=OUT/name/f"{key}.json.gz"
                    if not record.exists():
                        pol=None if role=="parent" else experts[seed] if role=="economic" else Policy(
                            experts[seed],np.array(weights[role]) if role in weights else zeros,key,32)
                        *_,rows=mix.games.rollout(engine,fields[0][0],model,key,32,pol,trace=True,source_order=fields[0][1])
                        if isinstance(pol,Policy):
                            for j,row in enumerate(rows):row.update(eligible_turns=pol.seen[j].tolist(),changed=int(pol.changed[j]))
                            if role=="stochastic" and pol.changed.any():raise ValueError("Zero tilt changed an action")
                        c.gzip_write(record,rows)
                    runs[name].append(c.read_gz(record))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};paired={};support={};passed=[];gains=[]
        for seed in data.SEEDS:
            label=f"{seed}-context"
            keys=[f"{k}-parent" for k in data.SEEDS]+[f"{seed}-{role}" for role in ("economic","stochastic","state_blind")]
            paired[seed]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in keys}
            flat=sum(runs[label],[])
            support[seed]=dict(eligible=sum(sum(x["eligible_turns"]) for x in flat),actual_changes=sum(x["changed"] for x in flat),
                changed_halls=sum(x["changed"]>0 for x in flat))
            gains.append(paired[seed][f"{seed}-parent"]["estimate"][0])
            passed.append(absolute[label]["paid_then_buy_and_play_or_magnetize"]>0 and support[seed]["changed_halls"]>0 and
                min(paired[seed][f"{seed}-{k}"]["estimate"][0] for k in ("parent","economic","stochastic","state_blind"))>0)
        store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,interventions=support,
            eligible_for_40=bool(all(passed) and np.mean(gains)>=.10)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--register",action="store_true")
    main(p.parse_args().register)
