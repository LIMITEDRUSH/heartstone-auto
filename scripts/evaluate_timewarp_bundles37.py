"""Replicate a qualified two-visit spending policy in fresh ordinary native games."""
import argparse
from pathlib import Path

import train_timewarp_bundles37 as fit

d,r,c,mix,np,torch,store,L=fit.d,fit.r,fit.c,fit.mix,fit.np,fit.torch,fit.store,fit.L
OUT=fit.OUT/"normal"
KEYS=tuple(384_739_000+64*i for i in range(8))


class Spending:
    def __init__(self,expert,enc,model,role,n):
        self.expert,self.enc,self.model,self.role=expert,enc,model,role
        self.calls=np.zeros(n,int);self.changes=np.zeros(n,int)

    @torch.inference_mode()
    def __call__(self,f,ids,logits,lanes):
        value=self.expert(f,ids,logits,lanes)/.5
        ix=np.flatnonzero(np.isin(np.rint(20*f[:,0]),[6,9])&(f[:,L.F["pending"][0]+8]>0)&(np.isfinite(value).sum(1)>1))
        if len(ix):
            ff,ii=d.public(f[ix],ids[ix]);x,p,b=self.enc.encode(ff,ii,value[ix]);before=b.argmax(1)
            after=self.model(*(torch.from_numpy(v) for v in (x,p,b)),self.role).numpy()
            self.calls[lanes[ix]]+=1;self.changes[lanes[ix]]+=after.argmax(1)!=before
            value[ix,L.A_CHOOSE:L.A_PLAY]=after
        return value


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD);enc=fit.Menu(catalog)
        store.freeze(OUT/"protocol.json",dict(keys=KEYS,code=r.train.sha(Path(__file__)),training=r.train.sha(fit.OUT/"protocol.json"),
            bank=ref["replay_banks"]["warmstart"],screen="Only eligible locked epoch-eight spending policies enter 256 shared fresh ordinary training-library openings. Compare raw native ranks and behavior on all assigned games against both original parents, own economic start and single-offer control. For 40-source development require active bundle improves vs own parent, economic and single in both, mean own-parent gain >=.10 and actual changed spending with subsequent paid recruitment. No importance weighting in this normal native evaluation."))
        if register:return
        result=mix.read(fit.OUT/"offline-results.json")
        if not result["eligible_for_normal"]:
            store.freeze(OUT/"skipped.json",dict(reason="Failed prespecified paired held policy-value or overlap gate"));return
        locks={f"{s}-{role}":mix.read(fit.OUT/str(s)/role/f"epoch-{fit.EPOCHS}.json") for s in parents for role in fit.ROLES}
        store.freeze(OUT/"locked.json",locks);experts=d.controls.experts(catalog,raw);runs={}
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.22)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);fixed=c.load_policy(head["path"],"cuda")
        for s in parents:
            for role in ("parent","economic",*fit.ROLES):
                name=f"{s}-{role}";model=fixed;net=None;runs[name]=[]
                if role=="parent":
                    p,h=parents[s];r.train.old.expect_sha(Path(p),h);model=c.load_policy(p,"cuda")
                elif role in fit.ROLES:
                    rec=locks[name];p=Path(rec["path"]);r.train.old.expect_sha(p,rec["sha256"])
                    state=torch.load(p,weights_only=True)["model"]
                    # Local numeric + printed tags + nine context fields; pair width is
                    # inferred from the matched frozen layer, not the observed winner.
                    width=enc.tags.shape[1]+9+9
                    net=fit.Policy(width,state["network.0.weight"].shape[1]-width).eval();net.load_state_dict(state)
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    path=OUT/name/f"{key}.json.gz"
                    if not path.exists():
                        rule=Spending(experts[s],enc,net,role,32) if net is not None else experts[s] if role=="economic" else None
                        *_,rows=mix.games.rollout(engine,field[0],model,key,32,rule,trace=True,source_order=field[1])
                        if net is not None:
                            for lane,row in enumerate(rows):row.update(spending_choices=int(rule.calls[lane]),rewrites=int(rule.changes[lane]))
                        c.gzip_write(path,rows)
                    runs[name].append(c.read_gz(path))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};paired={};flags=[];own=[]
        for s in parents:
            name=f"{s}-bundle";paired[s]={k:r.compare.interval(r.compare.compare(runs[name],runs[k],False))
                for k in [f"{p}-parent" for p in parents]+[f"{s}-single",f"{s}-economic"]}
            flags.append(any(x["rewrites"] for x in sum(runs[name],[])) and absolute[name]["paid_then_buy_and_play_or_magnetize"]>0 and
                min(paired[s][f"{s}-{k}"]["estimate"][0] for k in ("parent","economic","single"))>0)
            own.append(paired[s][f"{s}-parent"]["estimate"][0])
        store.freeze(OUT/"results.json",dict(paired=paired,absolute=absolute,eligible_for_40=bool(all(flags) and np.mean(own)>=.10)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
