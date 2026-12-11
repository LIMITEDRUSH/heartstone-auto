"""Run fresh, normal seven-recorded-opponent comparisons of the locked trajectory-trained heads."""
from pathlib import Path
import argparse

import train_trajectory_preferences37 as fit

r,c,mix,OUT=fit.r,fit.c,fit.mix,fit.OUT
KEYS=tuple(728_240_000+i*64 for i in range(6))


def actor(role,s,fixed,catalog,raw,head):
    if role=="economic":
        return r.build(catalog,raw,s,fixed).eval()
    metadata=mix.read(OUT/str(s)/role/f"epoch-{fit.EPOCHS}.json")
    path=Path(metadata["path"])
    r.train.old.expect_sha(path,metadata["sha256"])
    archive=r.torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    net=r.build(catalog,raw,s,fixed,head["path"])
    if set(archive["weights"])!=set(fit.LEARN):
        raise ValueError("Unexpected learned parameter inventory")
    for name,weights in archive["weights"].items():
        getattr(net.backbone,name).load_state_dict(weights)
    return net.eval()


def main(register):
    dest=OUT/"normal"
    dest.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(dest):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        r.store.freeze(dest/"protocol.json",dict(keys=KEYS,bank=ref["replay_banks"]["warmstart"],engine=engine.build_info()["source_hash"],
            train=r.train.sha(OUT/"training-protocol.json"),evaluator=r.train.sha(Path(__file__)),rollout=r.train.sha(Path(mix.games.__file__)),
            original={s:h for s,(_,h) in parents.items()},economic_start=r.train.sha(r.OUT/"protocol.json"),head=head,
            design="192 fresh normal openings from the 185-source library. Same openings and indexed opponent streams for eight policies. Raw terminal ranks, all games. Both true heads and equal-data/optimizer-budget sham, both actual Gen24 economic initializations and both historical parents. Fit uses fixed last epoch; no historical 40 or sealed sources used at this stage."))
        if register:
            return
        weights=mix.read(OUT/"trained.json")
        r.store.freeze(dest/"locked-actors.json",weights)
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.22)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        runs={}
        for role in ("parent","economic","sham","outcome"):
            for s in parents:
                if role=="parent":
                    p,h=parents[s];r.train.old.expect_sha(Path(p),h);net=c.load_policy(p,"cuda")
                else:
                    net=actor(role,s,fixed,catalog,raw,head)
                name=f"{role}-{s}";runs[name]=[]
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    file=dest/name/f"{key}.json.gz"
                    if not file.exists():
                        *_,rows=mix.games.rollout(engine,field[0],net,key,32,trace=True,source_order=field[1])
                        c.gzip_write(file,rows)
                    runs[name].append(c.read_gz(file))
                print(name,"192 complete normal starts",flush=True)
                del net
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
        paired={};changed={}
        for s in parents:
            key=f"outcome-{s}"
            paired[s]={role:r.compare.interval(r.compare.compare(runs[key],runs[role],False))
                       for role in ("parent-19001","parent-29003",f"economic-{s}",f"sham-{s}")}
            changed[s]=sum(a["actions"]!=b["actions"] for a,b in zip(sum(runs[key],[]),sum(runs[f"economic-{s}"],[]),strict=True))
        own=[paired[s][f"parent-{s}"]["estimate"][0] for s in parents]
        eligible=all(changed[s] and absolute[f"outcome-{s}"]["paid_games"] and min(
            paired[s][f"{role}-{s}"]["estimate"][0] for role in ("parent","economic","sham"))>0 for s in parents) and fit.np.mean(own)>=.10
        r.store.freeze(dest/"results.json",dict(absolute=absolute,paired=paired,changed_native_tapes=changed,
            columns=["rank_gain","first_delta","top4_delta","eighth_delta"],eligible_for_40=bool(eligible)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
