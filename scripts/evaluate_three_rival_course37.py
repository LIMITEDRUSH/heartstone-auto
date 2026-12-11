"""Fresh seven-opponent normal starts for qualifying three-rival curriculum endpoints."""
from pathlib import Path
import argparse
import train_three_rival_course37 as fit

r, c, mix, OUT=fit.r,fit.c,fit.mix,fit.OUT


def main(register):
    dest=OUT/"fresh";dest.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(dest):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        r.store.freeze(dest/"protocol.json",dict(driver=r.train.sha(Path(__file__)),
            learning=r.train.sha(OUT/"training-protocol.json"),keys=fit.FRESH,
            field=ref["replay_banks"]["warmstart"],source_links=True,
            design="Triggered only when at least one preassigned method passes the exposed normal screen in both seeds. For the same 256 new ordinary native openings, evaluate both original parents, both actual Gen24 starts, both equal-budget seven-recorded PPO controls and both seed-specific ends of BOTH mixed curricula for direct matched comparisons. Never run the 40 development or 39 sealed set here. Eligibility for 40 is the intersection of the original and fresh two-seed screen, with paired intervals conditional on this fixed training source library. Rank-only may qualify separately from the recorded-rival objective."))
        if register:
            return
        screen=mix.read(OUT/"screen.json")
        if not any(screen["eligible_for_fresh"].values()):
            r.store.freeze(dest/"skipped.json",dict(screen=r.train.sha(OUT/"screen.json"),reason="No two-seed normal eligibility"))
            return
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.25)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval().requires_grad_(False)
        identities={};records={};absolute={}
        for role in ("parent","economic","ordinary",*fit.ROLES):
            for s in parents:
                if role=="parent":
                    path,sha=parents[s];r.train.old.expect_sha(Path(path),sha)
                    net=c.load_policy(path,"cuda").eval();identities[f"{s}-{role}"]=sha
                elif role=="economic":
                    net=r.build(catalog,raw,s,fixed).eval()
                    identities[f"{s}-{role}"]=r.train.sha(r.opening.OUT/str(s)/"gen-024.json")
                else:
                    data=r.OUT/f"weight-{s}-{2*fit.EACH}.json" if role=="ordinary" else OUT/f"{s}-{role}"/"weight.json"
                    weight=mix.read(data)
                    r.train.old.expect_sha(Path(weight["path"]),weight["sha256"])
                    net=r.build(catalog,raw,s,fixed,weight["path"]).eval()
                    identities[f"{s}-{role}"]=weight["sha256"]
                blocks=[]
                for key in fit.FRESH:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    path=dest/f"{s}-{role}"/f"{key}.json.gz"
                    if not path.exists():
                        *_,rows=mix.games.rollout(engine,field[0],net,key,32,trace=True,source_order=field[1])
                        c.gzip_write(path,rows)
                    blocks.append(c.read_gz(path))
                records[s,role]=blocks;absolute[f"{s}-{role}"]=mix.dev.score(sum(blocks,[]))
                del net
        paired={};eligible={}
        for role in fit.ROLES:
            own=[];other=next(k for k in fit.ROLES if k!=role)
            ok=screen["eligible_for_fresh"][role]
            for s in parents:
                refids=[(ss,"parent") for ss in parents]+[(s,k) for k in ("economic","ordinary",other)]
                v={f"{ss}-{k}":r.compare.interval(r.compare.compare(records[s,role],records[ss,k],False)) for ss,k in refids}
                paired[f"{s}-{role}"]=v
                own.append(v[f"{s}-parent"]["estimate"][0])
                ok=ok and absolute[f"{s}-{role}"]["paid_games"]>0 and all(v[f"{s}-{k}"]["estimate"][0]>0 for k in ("parent","economic","ordinary"))
            eligible[role]=bool(ok and mix.np.mean(own)>=.10)
        r.store.freeze(dest/"results.json",dict(weights=identities,absolute=absolute,paired=paired,eligible_for_40=eligible))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
