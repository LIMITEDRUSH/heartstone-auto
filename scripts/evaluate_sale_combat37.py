"""Test whether learned individual combat contributions improve already-decided sales."""
from pathlib import Path
import argparse

import train_sale_combat37 as learner

np,L,mix,c,donor=learner.np,learner.L,learner.mix,learner.c,learner.donor


class SalePolicy:
    def __init__(self, prior, weights, model, n):
        self.prior,self.weights,self.model=prior,np.asarray(weights),model
        self.eligible=np.zeros(n,int)
        self.changed=np.zeros(n,int)
        self.higher_tier_changes=np.zeros(n,int)

    def __call__(self,f,cards,logits,lanes):
        out=self.prior.project(f,cards,logits,np.broadcast_to(self.weights,(len(f),len(self.weights))))
        picks=out.argmax(1)
        turns=np.rint(f[:,0]*20).astype(int)
        for j in np.flatnonzero((turns>=5)&(picks>=L.A_SELL)&(picks<L.A_ACTIVATE)):
            board=f[j,slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
            present=np.flatnonzero(board[:,0])
            if len(present)<3:
                continue
            lane=lanes[j];self.eligible[lane]+=1
            keys=cards[j,slice(*L.C["board"])][present]
            values=learner.predict(learner.features(board,turns[j]),keys,self.model)
            options=out[j,L.A_SELL+present].copy()
            # Keep the donor's family decision and the economic protection of
            # any minion whose sale logit is more than .75 below the best sale.
            options[options<options.max()-.75]=-np.inf
            best=L.A_SELL+present[(options-3*values).argmax()]
            if best!=picks[j]:
                out[j,best]=out[j,picks[j]]+1
                self.changed[lane]+=1
                self.higher_tier_changes[lane]+=int(round(f[j,10]*6)>=3)
        return out


def evaluate(level):
    out=learner.OUT
    donor.torch.set_num_threads(1)
    donor.torch.cuda.set_per_process_memory_fraction(.19)
    engine,bank,catalog,parents,ref=donor.train.field.inputs()
    prior=donor.war.Composition(catalog,mix.read(c.direct.pilot.DATA/"banks/train.json"))
    head=mix.read(donor.HEAD)
    donor.train.old.expect_sha(Path(head["path"]),head["sha256"])
    net=c.load_policy(head["path"],"cuda")
    weights=mix.read(donor.ANCHOR)["weights"]
    spec=out/"transfer-protocol.json"
    learner.store.freeze(spec,dict(controls={s:h for s,(_,h) in parents.items()},head=head,
        code=donor.train.sha(Path(__file__)),fit_code=donor.train.sha(Path(learner.__file__)),
        donor_composition=donor.train.sha(donor.ANCHOR),normal_bank=ref["replay_banks"]["warmstart"],blocks=mix.DEV_BLOCKS,
        rule="Turn >=5, at least three minions, donor has selected sale. Compete only sales no more than .75 donor logits below best. Subtract 3 times the fitted individual combat contribution, then retain original sale family. All other actions remain under donor control. No combat previews or actual opponent features at deployment.",
        gate="Both independent fits must qualify in the task-specific held subset. For continuation into 40-source development, both must actually change sales and improve normal mean rank vs the common starting donor, as well as old positive paid/parent and mean .10 screen."))
    if level==0:
        return
    models={s:mix.read(out/str(s)/f"fit-{level:03d}.json") for s in learner.KEYS}
    if not all(v["eligible"] for v in models.values()):
        raise ValueError("Both combat learners must first qualify")
    for s,v in models.items():
        root=out/"dev"/f"{level}-{s}"
        if (root/"metrics.json").exists():
            continue
        traces=[]
        for key in mix.DEV_BLOCKS:
            if (mix.research.RUN/"pause.requested").exists():
                return
            f=root/f"{key}.json.gz"
            if not f.exists():
                policy=SalePolicy(prior,weights,v["model"],32)
                *_,rows=mix.games.rollout(engine,bank,net,key,32,policy,trace=True)
                for j,row in enumerate(rows):
                    row.update(eligible_sales=int(policy.eligible[j]),changed_sales=int(policy.changed[j]),
                               changed_at_tier3_plus=int(policy.higher_tier_changes[j]))
                c.gzip_write(f,rows)
            traces.extend(c.read_gz(f))
        stats=donor.dev.score(traces)
        stats.update({k:sum(r[k] for r in traces) for k in ("eligible_sales","changed_sales","changed_at_tier3_plus")})
        stats["vs_parent"]={}
        refs={f"parent-{j}":mix.OUT/"dev"/f"parent-{j}" for j in learner.KEYS}
        refs["donor"]=donor.INITIAL
        for tag,path in refs.items():
            rr=sum((c.read_gz(path/f"{t}.json.gz") for t in mix.DEV_BLOCKS),[])
            if [r["native_seed"] for r in rr]!=[r["native_seed"] for r in traces]:
                raise ValueError("Unpaired native lobbies")
            d=np.array([a["placement"]-b["placement"] for a,b in zip(rr,traces,strict=True)])
            ci=np.quantile(np.random.default_rng(85129).choice(d,(10000,len(d))).mean(1),[.025,.975])
            stats["vs_parent"][tag]=dict(gain=float(d.mean()),fixed_bank_95=ci.tolist())
        learner.store.freeze(root/"metrics.json",stats)
        print(s,level,"rank",stats["rank"],"changed sales",stats["changed_sales"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=(0,*learner.MILESTONES))
    evaluate(parser.parse_args().level)
