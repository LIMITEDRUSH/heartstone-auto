"""Compare delayed route commitment with an equal-data stage choice on fresh normal starts."""
import argparse
from pathlib import Path

import evaluate_operating_donor37 as summary
import train_deferred_economy37 as run

mix,study,c,route,np = run.mix,run.study,run.c,run.route,run.np


def upfront(s,level):
    rows={k:[] for k in range(4)}
    for i in range(1,level+1):
        if i%5:
            b=c.read_gz(study.OUT/str(s)/f"block-{i:03d}.json.gz")
            rows[b["stage"]].extend(r for r in b["cases"] if r["reached"])
    return {str(k):route.stage.fit_stage(v) for k,v in rows.items()}


def main(level):
    out=run.OUT/f"normal-{level}"
    out.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(out):
        engine,bank,catalog,parents,ref=study.train.field.inputs()
        held={s:mix.read(run.OUT/str(s)/f"held-{level:03d}.json") for s in study.KEYS}
        if not all(v["changed"] and v["gain"]>=0 for v in held.values()):
            raise ValueError("Held route gate has not passed")
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        stage_comp={s:upfront(s,level) for s in parents}
        fits={s:run.OUT/str(s)/f"fit-{level:03d}.json" for s in parents}
        head=mix.read(study.donor.HEAD)
        expert={s:study.expert(catalog,s) for s in parents}
        def scorer(label,s):
            if label=="parent":
                return None
            if label=="candidate":
                return route.Policy(expert[s],catalog.growth,mix.read(fits[s])["model"],32)
            if label=="upfront":
                return route.stage.Policy(expert[s],stage_comp[s],32)
            if label=="donor":
                def fixed(f,ids,logits,lanes):
                    w=np.broadcast_to(expert[s].anchor,(len(lanes),len(expert[s].anchor)))
                    return expert[s].prior.project(f,ids,logits,w)
                return fixed
            raise ValueError(label)
        specs=[("parent",s) for s in parents]+[("donor",19001)]+[
            (label,s) for label in ("upfront","candidate") for s in parents]
        study.store.freeze(out/"protocol.json",dict(code=study.train.sha(Path(__file__)),
            initial=study.train.sha(run.OUT/"protocol.json"),fits={s:study.train.sha(p) for s,p in fits.items()},
            data=ref["replay_banks"]["warmstart"],keys=run.DEV,backbone=head,
            upfront=stage_comp,weights={s:h for s,(_,h) in parents.items()},held=held,
            comparison="Fresh fixed training-library normal openings, jointly paired by native lobby. Delayed chooser versus both originals, the common donor, and its same-seed same-data fixed upfront-stage route learner. Normal learner unassisted, ordinary native opponent closure. Intervals conditional on current 185-source field. This is development."))
        study.donor.torch.set_num_threads(1)
        study.donor.torch.cuda.set_per_process_memory_fraction(.18)
        records={}
        for label,s in specs:
            name=f"{label}-{s}"
            weight,h=parents[s] if label=="parent" else (Path(head["path"]),head["sha256"])
            study.train.old.expect_sha(Path(weight),h)
            model=c.load_policy(weight,"cuda")
            rows=[]
            for key in run.DEV:
                if (mix.research.RUN/"pause.requested").exists():
                    return
                directory=run.OUT/"normal-references" if label in ("parent","donor") else out
                if directory!=out:
                    study.store.freeze(directory/name/"identity.json",dict(weight=h,keys=run.DEV,bank=ref["replay_banks"]["warmstart"],
                        rollout=study.train.sha(Path(mix.games.__file__)),manifest=study.train.sha(run.OUT/"protocol.json")))
                path=directory/name/f"{key}.json.gz"
                if not path.exists():
                    policy=scorer(label,s)
                    _,_,r=mix.games.rollout(engine,field[0],model,key,32,policy,trace=True,source_order=field[1])
                    if label=="candidate":
                        for item,log in zip(r,policy.forks,strict=True):
                            item["forks"]=log
                    c.gzip_write(path,r)
                rows.append(c.read_gz(path))
            records[name]=rows
        raw_result={k:mix.dev.score(sum(v,[])) for k,v in records.items()}
        contrasts={}
        moved={}
        for s in parents:
            a=f"candidate-{s}"
            moved[s]=sum(any(f["chosen"]!=f["default_was"] for f in r["forks"]) for r in sum(records[a],[]))
            contrasts[a]={k:summary.interval(summary.compare(records[a],records[k],False))
                          for k in (f"upfront-{s}","donor-19001",*[f"parent-{r}" for r in parents])}
        own=[contrasts[f"candidate-{s}"][f"parent-{s}"]["estimate"][0] for s in parents]
        forty=all(moved[s] and raw_result[f"candidate-{s}"]["paid_games"] and
                  contrasts[f"candidate-{s}"][f"upfront-{s}"]["estimate"][0]>0 for s in parents) and min(own)>0 and np.mean(own)>=.10
        study.store.freeze(out/"results.json",dict(absolute=raw_result,paired=contrasts,lobbies_with_real_switch=moved,
            eligible_for_40=bool(forty),columns=["rank_gain","first","top4","eighth"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",type=int,choices=run.CHECK)
    main(parser.parse_args().level)
