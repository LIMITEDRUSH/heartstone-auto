"""Verify the rank effect of learned acquisition, deployment, and board-space choices in fresh normal games."""
import argparse
from pathlib import Path

import train_effect_operations37 as study

r,d,np,c,mix,store=study.r,study.d,study.np,study.c,study.mix,study.store
OUT=study.OUT/"normal"
KEYS=tuple(562_739_000+64*i for i in range(8))


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs();raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0];head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),training=r.train.sha(study.OUT/"protocol.json"),
            keys=KEYS,parents={s:p[1] for s,p in parents.items()},roles=study.ROLES,bank=ref["replay_banks"]["warmstart"],
            decision="After the fixed 20-generation canonical screen, freeze both actual-forecast operating policies and compare with both 6M parents, own Gen24 initial and each other in 256 new ordinary shared native openings per policy. A role keeps its original screen eligibility. Both seed-specific candidates must still pay and operate, rewrite actual decisions in ordinary play, and improve rank vs their own economic and own historical parent, mean own-parent gain >=.10. For CONTEXT also require improvements over same-budget BASIC in both seeds. If BASIC alone succeeds, report that scope and keep the richer context claim unverified. This only opens 40-source development."))
        if register:return
        screen=mix.read(study.OUT/"screen.json")
        if not screen["eligible_for_fresh"]:
            store.freeze(OUT/"skipped.json",dict(screen=r.train.sha(study.OUT/"screen.json"),reason="Two-seed ordinary entry gate failed"));return
        fit=study.effects
        locks={f"{s}-{role}":r.train.sha(study.OUT/str(s)/role/f"gen-{study.GEN:03d}.json") for s in study.KEYS for role in study.ROLES}
        store.freeze(OUT/"locked.json",dict(operating=locks,forecast=mix.read(fit.OUT/"locked.json")))
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.24)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);fixed=c.load_policy(head["path"],"cuda").eval()
        experts=d.controls.experts(catalog,raw);enc=fit.Encoder(catalog);runs={}
        for s in study.KEYS:
            src=fit.OUT/str(s)/"weights.json";r.train.old.expect_sha(src,mix.read(fit.OUT/"locked.json")[str(s)]);w=mix.read(src)
            for role in ("parent","economic",*study.ROLES):
                label=f"{s}-{role}";runs[label]=[];net=fixed
                if role=="parent":
                    p,sha=parents[s];r.train.old.expect_sha(p,sha);net=c.load_policy(p,"cuda").eval()
                if role in study.ROLES:
                    finder=study.Forecast(enc,w,role);path=study.OUT/str(s)/role/f"gen-{study.GEN:03d}.json"
                    r.train.old.expect_sha(path,locks[label]);weights=mix.read(path)["params"]
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    dest=OUT/label/f"{key}.json.gz"
                    if not dest.exists():
                        actor=None if role=="parent" else experts[s] if role=="economic" else study.Policy(experts[s],finder,weights,32)
                        *_,rows=mix.games.rollout(engine,field[0],net,key,32,actor,trace=True,source_order=field[1])
                        if isinstance(actor,study.Policy):
                            for i,row in enumerate(rows):row.update(changed=int(actor.changed[i]),eligible=int(actor.support[i]),family=actor.families[i].tolist())
                        c.gzip_write(dest,rows)
                    runs[label].append(c.read_gz(dest))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};paired={};support={};safe={}
        for role in study.ROLES:
            gates=[];gains=[]
            for s in study.KEYS:
                name=f"{s}-{role}";rows=sum(runs[name],[])
                support[name]=dict(altered_halls=sum(q["changed"]>0 for q in rows),altered=sum(q["changed"] for q in rows),
                    families=np.sum([q["family"] for q in rows],axis=0).tolist())
                refs=[f"{p}-parent" for p in study.KEYS]+[f"{s}-{k}" for k in ("economic",*study.ROLES) if k!=role]
                diff={k:r.compare.interval(r.compare.compare(runs[name],runs[k],False)) for k in refs};paired[name]=diff
                gain=diff[f"{s}-parent"]["estimate"][0];gains.append(gain)
                gates.append(gain>0 and diff[f"{s}-economic"]["estimate"][0]>0 and absolute[name]["paid_then_buy_and_play_or_magnetize"]>0 and
                    support[name]["altered_halls"]>0 and (role=="basic" or diff[f"{s}-basic"]["estimate"][0]>0))
            safe[role]=bool(screen["eligible"][role] and all(gates) and np.mean(gains)>=.10)
        store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,support=support,eligible_for_40=safe))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
