"""Compare selected posttraining candidates with the identical frozen donor on the exposed 40-source field."""
from pathlib import Path

import evaluate_operating_validation37 as val
import train_full_board37 as donor

np,c,mix=donor.np,donor.c,donor.mix
OUT=val.OUT/"controls"/"composition-29003-generation48"


def compare(a,b,grouped):
    parts=[]
    for aa,bb in zip(a,b,strict=True):
        if [r["native_seed"] for r in aa]!=[r["native_seed"] for r in bb]:
            raise ValueError("Donor and candidate cold starts differ")
        x=np.array([r["placement"] for r in aa])
        y=np.array([r["placement"] for r in bb])
        parts.append(val.delta_metrics(x,y))
    return np.stack(parts).mean(1) if grouped else np.concatenate(parts)


def interval(units):
    rng=np.random.default_rng(1492050000)
    boot=units[rng.integers(0,len(units),(10000,len(units)))].mean(1)
    return dict(estimate=units.mean(0).tolist(),interval=np.quantile(boot,[.025,.975],axis=0).T.tolist())


def main(candidate,register=False):
    known=mix.read(val.OUT/"grouped-50000/protocol.json")
    head=mix.read(donor.HEAD)
    if not candidate.startswith(("full-board-","late-conversion-","anchored-recruit-")):
        raise ValueError("This supplementary control must match the shared donor")
    drop=val.OUT/candidate
    OUT.mkdir(parents=True,exist_ok=True)
    val.store.freeze(OUT/"design.json",dict(head=head,composition=mix.train.sha(donor.ANCHOR),
        bank=known["validation_bank"],groups=known["groups"],start=val.START,primary_experiment="unchanged candidate vs original parents",
        purpose="separate a shared pretrained donor from incremental posttraining returns on already exposed development sources",
        comparison="use the exact same 16 ordinary/source-disjoint blocks and resampling as the primary development field; no new human sources, no additional candidate or original-parent games, no holdout",
        code=mix.train.sha(Path(__file__)),field_code=mix.train.sha(Path(val.__file__))))
    if register:
        return
    if not (drop/"eligibility.json").exists() or not (drop/"results.json").exists():
        raise ValueError("Complete the qualifying development assessment first")
    official=mix.read(drop/"protocol.json")
    if any(official[k]!=known[k] for k in ("validation_bank","groups","start","block_size")):
        raise ValueError("Different primary assessment field")
    with mix.research.run_lock(OUT):
        engine,_,catalog,_,ref=mix.train.field.inputs()
        bank,rows,sources=val.validation_field(engine,ref)
        donor_prior=donor.war.Composition(catalog,mix.read(c.direct.pilot.DATA/"banks/train.json"))
        weights=np.asarray(mix.read(donor.ANCHOR)["weights"])
        def score(f,ids,logits,lanes):
            return donor_prior.project(f,ids,logits,np.broadcast_to(weights,(len(f),len(weights))))
        mix.train.old.expect_sha(Path(head["path"]),head["sha256"])
        mix.torch.set_num_threads(1)
        mix.torch.cuda.set_per_process_memory_fraction(.2)
        model=c.load_policy(head["path"],"cuda")
        data=[]
        for i in range(16):
            if (mix.research.RUN/"pause.requested").exists():
                return
            use=sources if i<8 else set(known["groups"][i-8])
            sub,order={},{}
            for turn,members in rows.items():
                indices=[j for j,(_,r) in enumerate(members) if r["game"] in use]
                if indices:
                    sub[turn]=[bank[turn][j] for j in indices]
                    order[turn]=[members[j][1]["game"] for j in indices]
            f=OUT/f"block-{i:02d}.json.gz"
            if not f.exists():
                _,_,rr=mix.games.rollout(engine,sub,model,val.START+i*64,32,score,trace=True,source_order=order)
                c.gzip_write(f,rr)
            rr=c.read_gz(f)
            if len(rr)!=32 or any(not r["sources"] or any(v[2] not in use for v in r["sources"]) for r in rr):
                raise ValueError("Shared donor field exposure mismatch")
            data.append(rr)
        result={}
        for label,start,stop in (("full_bank",0,8),("source_disjoint",8,16)):
            d=data[start:stop]
            result[label]=dict(donor=val.dev.score(sum(d,[])),comparisons={})
            paired=[]
            for s in donor.BASE:
                def blocks(path):
                    return [c.read_gz(path/f"block-{i:02d}.json.gz") for i in range(start,stop)]
                delta=compare(blocks(drop/f"candidate-{s}"),d,start==8)
                paired.append(delta)
                comp=result[label]["comparisons"]
                comp[f"candidate-{s}_vs_donor"]=interval(delta)
                comp[f"donor_vs_parent-{s}"]=interval(compare(d,blocks(val.OUT/"controls"/f"parent-{s}"),start==8))
            comp["two_seeds_vs_donor"]=interval(np.mean(paired,axis=0))
        val.store.freeze(drop/"shared-donor.json",dict(fields=result,columns=known["comparisons"],design=mix.train.sha(OUT/"design.json")))
        print(candidate,"increment over donor",result["full_bank"]["comparisons"]["two_seeds_vs_donor"]["estimate"][0],flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate")
    p.add_argument("--register",action="store_true")
    args=p.parse_args()
    main(args.candidate,args.register)
