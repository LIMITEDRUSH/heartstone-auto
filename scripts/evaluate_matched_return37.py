"""Describe the locked intermediate learning curve and run gated fresh normal replication."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_matched_return37 as m

r,mix,c,np,store=m.r,m.mix,m.c,m.np,m.store
OUT=m.OUT
KEYS=tuple(364_739_000+64*i for i in range(8))


def main(mode):
    dest=OUT/"normal-replication"
    dest.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(dest):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        head=mix.read(m.base.donor.HEAD)
        store.freeze(dest/"protocol.json",dict(keys=KEYS,code=r.train.sha(Path(__file__)),main=r.train.sha(OUT/"training-protocol.json"),
            curve="At the fixed 100k weights report the exposed canonical 192 natural cold starts for each arm and seed. These descriptive data never select checkpoints or shorten the precommitted 400k course.",
            fresh="After the prespecified 400k ordinary screen passes, lock identities for 256 new shared normal openings, both original parents, both economic starts, ordinary 400k PPO, paired and unrelated-lobby 400k PPO. Require voluntary payment and subsequent deployment, positive matched-baseline gain over own parent, own initial, equal-budget ordinary and unrelated-lobby control for both seeds and mean own-parent gain >=.10 before 40-source development. Resample paired opening, conditional on the 185-source bank."))
        if mode=="register":return
        r.torch.set_num_threads(2);r.torch.cuda.set_per_process_memory_fraction(.23)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);fixed=c.load_policy(head["path"],"cuda").eval()
        def load(p,sha,s):
            r.train.old.expect_sha(Path(p),sha);net=r.build(catalog,raw,s,fixed,p);return net.eval()
        if mode=="curve":
            for s in m.SEEDS:
                for role in m.ROLES:
                    rec=mix.read(OUT/str(s)/role/"weight-100000.json")
                    model=load(rec["path"],rec["sha256"],s)
                    with patch.object(r,"OUT",OUT/role):
                        if not r.evaluate(engine,bank,model,s,100000):return
            store.freeze(OUT/"curve-100000.json",dict(complete=True,selection=False));return
        screen=mix.read(OUT/"screen.json")
        if not screen["eligible_for_fresh"]:
            store.freeze(dest/"skipped.json",dict(screen=r.train.sha(OUT/"screen.json"),reason="No two-seed 400k eligibility"));return
        runs={};locks={}
        for s in m.SEEDS:
            for role in ("parent","economic","ordinary",*m.ROLES):
                rec=(dict(path=str(parents[s][0]),sha256=parents[s][1]) if role=="parent" else
                     head if role=="economic" else mix.read(r.OUT/f"weight-{s}-400000.json") if role=="ordinary" else
                     mix.read(OUT/str(s)/role/"weight-400000.json"))
                locks[f"{s}-{role}"]=rec
        store.freeze(dest/"locked.json",dict(models=locks,economic=r.train.sha(r.OUT/"protocol.json")))
        for name,rec in locks.items():
            seed,role=name.split("-",1);s=int(seed)
            model=fixed;scoring=None
            if role=="parent":
                r.train.old.expect_sha(Path(rec["path"]),rec["sha256"]);model=c.load_policy(rec["path"],"cuda")
            elif role=="economic":
                scoring=r.build(catalog,raw,s,fixed,None).expert
            else:model=load(rec["path"],rec["sha256"],s)
            runs[name]=[]
            for key in KEYS:
                if (mix.research.RUN/"pause.requested").exists():return
                file=dest/name/f"{key}.json.gz"
                if not file.exists():
                    *_,rows=mix.games.rollout(engine,field[0],model,key,32,scoring,trace=True,source_order=field[1]);c.gzip_write(file,rows)
                runs[name].append(c.read_gz(file))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};paired={};flags=[];own=[]
        for s in m.SEEDS:
            key=f"{s}-sibling"
            comparisons=[f"{p}-parent" for p in m.SEEDS]+[f"{s}-{k}" for k in ("economic","ordinary","other_lobby")]
            paired[s]={k:r.compare.interval(r.compare.compare(runs[key],runs[k],False)) for k in comparisons}
            flags.append(absolute[key]["paid_then_buy_and_play_or_magnetize"]>0 and
                min(paired[s][f"{s}-{k}"]["estimate"][0] for k in ("parent","economic","ordinary","other_lobby"))>0)
            own.append(paired[s][f"{s}-parent"]["estimate"][0])
        store.freeze(dest/"results.json",dict(absolute=absolute,paired=paired,eligible_for_40=bool(all(flags) and np.mean(own)>=.10)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["register","curve","fresh"])
    main(parser.parse_args().mode)
