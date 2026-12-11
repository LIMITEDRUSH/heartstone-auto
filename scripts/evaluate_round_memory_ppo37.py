"""Evaluate the fixed recurrent PPO checkpoints on full normal recruitment from cold starts."""
import argparse
from pathlib import Path

import train_round_memory_ppo37 as train

OUT, r, c, mix, np, torch, store = train.OUT, train.r, train.c, train.mix, train.np, train.torch, train.store
FRESH = tuple(207_417_000+64*i for i in range(8))


def main(which):
    with mix.research.run_lock(OUT):
        engine,bank,cat,parents,ref=r.train.field.inputs()
        store.freeze(OUT/"normal-protocol.json",dict(code=r.train.sha(Path(__file__)),trainer=r.train.sha(OUT/"protocol.json"),
            dev_keys=mix.DEV_BLOCKS, new_keys=FRESH, baseline={s:v[1] for s,v in parents.items()}, bank=ref["replay_banks"]["warmstart"],
            gate="Preassigned canonical 192 for 32-update futility and fixed 96-update development. Abort entire paired route at 32 only if all four comparisons have economic-minus-candidate rank gain <=-.20 and candidate never improves over own 6M. For the fixed 96 endpoint, require both seeds improve vs own 6M and respective economic baseline, own-parent mean >=.10, >=16 changed halls and actually observed paid plus later economic operations. Recurrent additionally must beat the same-budget current-only policy in both seeds. Verify any eligible role again on 256 new ordinary openings vs both original parents and both economic starts before considering the 40 sources. Same thresholds, all roots and actual rank. These are exposure-tracked development criteria, not the formal promotion thresholds."))
        if which=="register":
            return
        fresh=which=="fresh"
        i=train.CHECK[-1] if fresh else int(which)
        entry=mix.read(OUT/f"screen-{i:03d}.json")["eligible"] if fresh else dict.fromkeys(train.ROLES,True)
        if fresh and not any(entry.values()):
            store.freeze(OUT/"normal"/"skipped.json",dict(reason="No qualifying fixed normal checkpoint"))
            return
        folder=OUT/("normal" if fresh else f"dev-{i:03d}")
        keys=FRESH if fresh else mix.DEV_BLOCKS
        locked=mix.read(OUT/f"lock-{i:03d}.json")
        store.freeze(folder/"locked.json",dict(models=locked,entry=entry))
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        experts=train.d.controls.experts(cat,mix.read(c.direct.pilot.DATA/"banks/train.json"))
        head=mix.read(r.base.donor.HEAD)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.28)
        fixed=c.load_policy(head["path"],"cuda")
        runs={}
        for s,(p,sha) in parents.items():
            r.train.old.expect_sha(p,sha)
            parent=c.load_policy(p,"cuda")
            for role in ("parent","economic",*train.ROLES):
                label=f"{s}-{role}"
                runs[label]=[]
                if role in train.ROLES:
                    rec=locked[label]
                    src=Path(rec["path"])
                    r.train.old.expect_sha(src,rec["sha256"])
                    state=torch.load(src,map_location="cuda",weights_only=True)
                    if (state["i"],state["s"],state["role"])!=(i,s,role):
                        raise ValueError("Stale memory checkpoint")
                    model,_=train.agent(cat,s,role)
                    model.load_state_dict(state["model"])
                    model.eval()
                for key in keys:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    dest=folder/label/f"{key}.json.gz"
                    if not fresh and role in ("economic","parent"):
                        loc=r.opening.OUT/"dev"/f"24-{s}" if role=="economic" else mix.OUT/"dev"/f"parent-{s}"
                        dest=loc/f"{key}.json.gz"
                    if not dest.exists():
                        if role in train.ROLES:
                            actor=train.Controller(experts[s],model,32,key)
                            *_,rows=mix.games.rollout(engine,field[0],fixed,key,32,actor,trace=True,source_order=field[1])
                            for lane,row in enumerate(rows):
                                row["changed_vs_economic_at_same_observation"]=int(actor.changed[lane])
                        else:
                            *_,rows=mix.games.rollout(engine,field[0],parent if role=="parent" else fixed,key,32,
                                None if role=="parent" else experts[s],trace=True,source_order=field[1])
                        c.gzip_write(dest,rows)
                    runs[label].append(c.read_gz(dest))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
        paired, coverage, allowed, futility={},{},{},[]
        for role in train.ROLES:
            own=[]; checks=[]
            for s in parents:
                label=f"{s}-{role}"
                refs=[f"{p}-parent" for p in parents]+[f"{p}-economic" for p in parents]+[f"{s}-{next(k for k in train.ROLES if k!=role)}"]
                paired[label]={j:r.compare.interval(r.compare.compare(runs[label],runs[j],False)) for j in refs}
                tests=paired[label]
                changes=[v["changed_vs_economic_at_same_observation"] for v in sum(runs[label],[])]
                coverage[label]=dict(changed_halls=sum(v>0 for v in changes),changed_decisions=sum(changes))
                gain=tests[f"{s}-parent"]["estimate"][0]
                econ=tests[f"{s}-economic"]["estimate"][0]
                own.append(gain)
                checks.append(gain>0 and econ>0 and coverage[label]["changed_halls"]>=16 and
                    absolute[label]["paid_then_buy_and_play_or_magnetize"]>0 and (role=="current" or tests[f"{s}-current"]["estimate"][0]>0))
                futility.append(econ<=-.20 and gain<=0)
            allowed[role]=bool(entry[role] and all(checks) and np.mean(own)>=.10)
        result=dict(absolute=absolute,paired=paired,coverage=coverage,eligible=allowed)
        if i==train.CHECK[0] and not fresh and all(futility):
            store.freeze(OUT/"retired.json",dict(reason="All four fixed 32-update policies triggered prespecified futility",results=result))
        store.freeze(OUT/"normal"/"results.json" if fresh else OUT/f"screen-{i:03d}.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","32","96","fresh"))
    main(parser.parse_args().mode)
