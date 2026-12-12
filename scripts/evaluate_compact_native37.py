"""Replicate a development-qualified compact native actor on unused ordinary training-bank starts."""
import argparse
from pathlib import Path

import train_contextual_shop37 as context

compact = context.compact
mix, r, c, store = compact.mix, compact.r, compact.c, compact.store
FAMILIES = {"compact":(compact.OUT, 221_735_000), "context":(context.OUT, 231_735_000)}


def qualifying_lock(family, base):
    if family == "context":
        screen = base/"dev/results.json"
        if screen.exists() and mix.read(screen)["qualifies"]:
            return context.END, base/"locked.json", screen
    else:
        lock = base/"online/closed.json"
        if lock.exists():
            decision = mix.read(lock)
            i = decision["i"]
            screen = base/"online"/f"screen-{i:03d}.json"
            if decision["reason"] == "new_normal_replication" and mix.read(screen)["qualifies"]:
                r.train.old.expect_sha(screen, decision["screen"])
                return i, lock, screen
    raise ValueError("Development admission not satisfied")


def evaluate(family, register=False):
    base, start = FAMILIES[family]
    dest = base/"normal"
    keys = [start+64*i for i in range(8)]
    controls = ["parent","economic","start"] + (["matched"] if family=="context" else [])
    store.freeze(dest/"protocol.json",dict(driver=r.train.sha(Path(__file__)),family=family, keys=keys,
        roles=controls+["candidate"],origins=256,block=32,
        training=r.train.sha(base/("online-protocol.json" if family=="compact" else "protocol.json")),
        deployment="All roles greedy, full ordinary native rules, original training field, independent reserved native keys. Candidate chosen only at its allowed earlier screen. All compact weights fixed, same native build, trim applied by the shared training action filter. All accepted actions, fees, ranks and opponent source streams kept. Count a paid game only after an observed positive price on actual upgrade.",
        analysis="Paired rank gain = control minus candidate; candidate minus control first/top4/eighth. Root-equal estimates and descriptive paired 95% bootstrap intervals, cross-seed shared resampling. Conditioned on the existing training bank. Require both candidates' mean rank above own initialization, own economic and BOTH original parents; the contextual version also must beat its same-budget separable control. Own-parent mean gain at least .10, >=1 actual first and >=16 paid followed by buy and play or magnetize per seed. Only then admit to the exposed 40-source development field. Final .20, uncertainty, safety and one-time sealed gate remain separate."))
    if register:
        return
    i, locked, screen = qualifying_lock(family, base)
    with mix.research.run_lock(dest), compact.p.replay.recover.deferred_opponent_discover():
        eng, bank, cat, parents, fieldinfo = r.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        field = mix.fields(bank, raw)[0][0]
        head = mix.read(r.base.donor.HEAD)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        experts = compact.d.controls.experts(cat,raw)
        compact.torch.set_num_threads(1)
        compact.torch.cuda.set_per_process_memory_fraction(.28)
        net = c.load_policy(head["path"],"cuda")
        lock = mix.read(locked)
        candidates = {s:(context.read_step(s,i,True) if family=="context" else mix.read(base/str(s)/f"online-{i:03d}.json"))["checkpoint"] for s in parents}
        for s, rec in candidates.items():
            known = lock[f"{s}-context"] if family=="context" else lock["endpoints"][str(s)]
            if rec != known:
                raise ValueError("Selected candidate differs from model lock")
            if family=="context" and context.read_step(s,i,False)["checkpoint"] != lock[f"{s}-matched"]:
                raise ValueError("Same-budget control differs from model lock")
        store.freeze(dest/"input-lock.json",dict(i=i,decision=r.train.sha(screen),lock=r.train.sha(locked),
            candidates=candidates,distilled=mix.read(compact.OUT/"student-lock.json"),head=head,
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in parents},
            parents={s:h for s,(_,h) in parents.items()},bank=fieldinfo["replay_banks"]["warmstart"],
            native=eng.build_info()["source_hash"],action_filter=compact.p.FILTER))
        runs = {}
        for s,(path,h) in parents.items():
            r.train.old.expect_sha(path,h)
            parent = c.load_policy(path,"cuda")
            for role in [*controls,"candidate"]:
                actor = None
                if role == "candidate":
                    actor = context.load(cat,s,i)[0] if family=="context" else compact.restore(cat,s,i)[0]
                elif role == "matched":
                    actor = context.load(cat,s,i,False)[0]
                elif role == "start":
                    actor = compact.restore(cat,s,0)[0]
                label=f"{s}-{role}"
                runs[label]=[]
                for key in keys:
                    if compact.paused():
                        return
                    file = dest/label/f"{key}.json.gz"
                    if not file.exists():
                        if actor is not None:
                            rows = compact.play(eng,field,actor,key,32,False,s)[0]
                        else:
                            rows = mix.games.rollout(eng,field[0],parent if role=="parent" else net,key,32,
                                None if role=="parent" else experts[s],trace=True,source_order=field[1])[2]
                        c.gzip_write(file,rows)
                    runs[label].append(c.read_gz(file))
        compact.source_parity(runs)
        for blocks in runs.values():
            rows=sum(blocks,[])
            if len(rows)!=256 or len({g["native_seed"] for g in rows})!=256 or not all(
                    g["sources"] and g["placement"] in range(1,9) for g in rows):
                raise ValueError("Inconsistent fresh normal terminal denominator")
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
        paired, own, admitted = {}, [], []
        for s in parents:
            label=f"{s}-candidate"
            refs=[f"{t}-parent" for t in parents]+[f"{s}-{t}" for t in controls if t!="parent"]
            pairs={k:r.compare.compare(runs[label],runs[k],False) for k in refs}
            paired[label]={k:r.compare.interval(v) for k,v in pairs.items()}
            own.append(pairs[f"{s}-parent"])
            admitted.append(all(v[:,0].mean()>0 for v in pairs.values()) and absolute[label]["first"]>=1
                            and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
        both=r.compare.interval(compact.np.mean(own,axis=0))
        store.freeze(dest/"results.json",dict(absolute=absolute,paired=paired,equal_seed_own_parent=both,
                     qualifies=bool(all(admitted) and both["estimate"][0]>=.10)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=FAMILIES)
    parser.add_argument("mode",choices=("register","run"))
    args=parser.parse_args()
    evaluate(args.family,args.mode=="register")
