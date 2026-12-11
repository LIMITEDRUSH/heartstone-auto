"""Check whether a final-pair training course transfers to ordinary eight-seat starts."""
import argparse
from pathlib import Path

import train_final_duel37 as course

r,mix,c,store=course.r,course.mix,course.c,course.store
OUT=course.OUT/"normal-replication"
KEYS=tuple(469_739_000+64*i for i in range(8))


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(keys=KEYS,per_key=32,train=r.train.sha(course.OUT/"training-protocol.json"),
            evaluator=r.train.sha(Path(__file__)),parents={s:x[1] for s,x in parents.items()},bank=ref["replay_banks"]["warmstart"],
            comparison="All runs start with eight normal seats and seven ordinary training-bank rivals. Lock the two original parents, the two starting economic policies and the six fixed 200k endpoints before opening new results. Compare the duel-trained actor to both original parents, its own economic start, all-normal PPO and unmodified-suffix PPO on identical new native openings and opponent draws. Paired bootstrap by opening within fixed source bank. Report rank, first, top four, eighth, autonomous payment and subsequent operating.",
            gate="Both seeds must exhibit voluntary paid investment and subsequent operation and have a positive rank gain over each of the three own training controls and own original parent; mean own-parent gain >=0.10 for exposure to 40-source development. This is an entry test, not formal promotion."))
        if register:return
        if not mix.read(course.OUT/"screen.json")["eligible_for_fresh"]:
            store.freeze(OUT/"skipped.json",dict(screen=r.train.sha(course.OUT/"screen.json"),reason="Initial two-seed development screen failed"))
            return
        r.torch.set_num_threads(2);r.torch.cuda.set_per_process_memory_fraction(.25)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda").eval()
        locks={}
        for seed in course.KEYS:
            for role in ("parent","economic",*course.ROLES):
                if role=="parent":item=dict(path=str(parents[seed][0]),sha256=parents[seed][1])
                elif role=="economic":item=head
                else:item=mix.read(course.OUT/str(seed)/role/"weight.json")
                locks[f"{seed}-{role}"]=item
        store.freeze(OUT/"locked.json",dict(weights=locks,economic_protocol=r.train.sha(r.OUT/"protocol.json")))
        runs={}
        for name,rec in locks.items():
            seed,role=name.split("-",1);seed=int(seed)
            r.train.old.expect_sha(Path(rec["path"]),rec["sha256"])
            scoring=None
            if role=="parent":model=c.load_policy(rec["path"],"cuda").eval()
            elif role=="economic":model=fixed;scoring=r.build(catalog,raw,seed,fixed).expert
            else:model=r.build(catalog,raw,seed,fixed,rec["path"]).eval()
            runs[name]=[]
            for key in KEYS:
                if (mix.research.RUN/"pause.requested").exists():return
                path=OUT/name/f"{key}.json.gz"
                if not path.exists():
                    *_,rows=mix.games.rollout(engine,field[0],model,key,32,scoring,trace=True,source_order=field[1])
                    c.gzip_write(path,rows)
                runs[name].append(c.read_gz(path))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};paired={};paid=[];gains=[]
        for s in course.KEYS:
            name=f"{s}-duel"
            references=[f"{t}-parent" for t in course.KEYS]+[f"{s}-{k}" for k in ("economic","natural_suffix","cold")]
            paired[s]={k:r.compare.interval(r.compare.compare(runs[name],runs[k],False)) for k in references}
            paid.append(absolute[name]["paid_then_buy_and_play_or_magnetize"]>0 and all(
                paired[s][f"{s}-{k}"]["estimate"][0]>0 for k in ("parent","economic","natural_suffix","cold")))
            gains.append(paired[s][f"{s}-parent"]["estimate"][0])
        store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,eligible_for_40=bool(all(paid) and sum(gains)/2>=.10)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
