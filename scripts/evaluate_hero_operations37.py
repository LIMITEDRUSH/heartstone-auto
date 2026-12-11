"""Independently replay the learned hero and economic rules on fresh ordinary native lobbies."""
import argparse
from pathlib import Path

import train_hero_operations37 as h

r,mix,c,np,store=h.r,h.mix,h.c,h.np,h.store
OUT=h.OUT/"normal"
KEYS=tuple(531_739_000+64*i for i in range(8))


def main(register):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json");field=mix.fields(bank,raw)[0][0]
        head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(train=r.train.sha(h.OUT/"protocol.json"),code=r.train.sha(Path(__file__)),
            parents={s:v[1] for s,v in parents.items()},keys=KEYS,bank=ref["replay_banks"]["warmstart"],
            frozen="Only after the prespecified held entry trigger: live public learned hero and operating choices, no counterfactual lookup or search at deployment. Eight policies per seed run on the same 256 new full-bank normal starts: two deployed components together and separately, both ordinary fixed continuations under original and learned hero, true original Gen72 with its own full prefix and the six-million parent. Compare candidates to both historical parents. Match new environment and rival streams without considering earlier outcomes.",
            gate="Retain an independently reproduced hero-selection component for further operating research if both HERO_ONLY improve on BASE24 with average >=.10 rank under fresh live play. To enter 40-source development as a joint operating candidate require actual hero and post-T5 plan choices, paid-followed-by-operation, positive rank gains in both seeds against own original parent, both ordinary default-hero suffix choices, own full Gen72, and both fixed learned-hero continuations. Mean own-parent gain >=.10. Report every contrast, including initial-hero-only and operating-only effects. Requires later matched causal checks of paid and stay decisions for formal promotion."))
        if register:return
        if not mix.read(h.OUT/"held.json")["eligible_for_normal"]:
            store.freeze(OUT/"skipped.json",dict(reason="Neither held component gate cleared",held=r.train.sha(h.OUT/"held.json")));return
        locks=mix.read(h.OUT/"locked.json");store.freeze(OUT/"locked.json",locks)
        r.torch.set_num_threads(1);r.torch.cuda.set_per_process_memory_fraction(.24)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"]);fixed=c.load_policy(head["path"],"cuda").eval()
        runs={}
        for s in h.KEYS:
            model,params=h.expert(catalog,raw,s,32)
            path=h.OUT/str(s)/"weights.json";r.train.old.expect_sha(path,locks[str(s)]);w=mix.read(path)
            for role in ("parent","full72",*h.POLICIES):
                name=f"{s}-{role}";network=fixed;runs[name]=[]
                if role=="parent":
                    path,expected=parents[s];r.train.old.expect_sha(path,expected);network=c.load_policy(path,"cuda").eval()
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():return
                    dest=OUT/name/f"{key}.json.gz"
                    if not dest.exists():
                        if role=="parent":pol=None
                        elif role=="full72":model.params=np.repeat(params[1:],32,axis=0);pol=model
                        else:pol=h.Policy(model,params,32,*h.POLICIES[role],weights=w)
                        *_,rows=mix.games.rollout(engine,field[0],network,key,32,pol,trace=True,source_order=field[1])
                        if isinstance(pol,h.Policy):
                            for i,b in enumerate(rows):b.update(hero=pol.opening[i],operating_handoff=pol.nodes[i])
                        c.gzip_write(dest,rows)
                    runs[name].append(c.read_gz(dest))
        absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};paired={};evidence={};gains=[];heroes=[];pass_joint=[]
        for s in h.KEYS:
            paired[s]={}
            for role in ("hero_only","operations_only","joint"):
                label=f"{s}-{role}"
                checks=[f"{k}-parent" for k in h.KEYS]+[f"{s}-{k}" for k in ("full72",*h.POLICIES) if k!=role]
                paired[s][role]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in checks}
            joint=paired[s]["joint"];rows=sum(runs[f"{s}-joint"],[])
            switched=sum(bool(v["operating_handoff"] and v["operating_handoff"]["route"]==1) for v in rows)
            stayed=sum(bool(v["operating_handoff"] and v["operating_handoff"]["route"]==0) for v in rows)
            changed=sum(v["hero"]["chosen"]!=v["hero"]["default"] for v in rows)
            evidence[s]=dict(changed_hero=changed,selected_24=stayed,selected_72=switched)
            heroes.append(paired[s]["hero_only"][f"{s}-base24"]["estimate"][0])
            gains.append(joint[f"{s}-parent"]["estimate"][0])
            pass_joint.append(min(changed,switched,stayed)>0 and absolute[f"{s}-joint"]["paid_then_buy_and_play_or_magnetize"]>0 and
                all(joint[f"{s}-{v}"]["estimate"][0]>0 for v in ("parent","base24","base72_suffix","full72","hero_only","hero_fixed72")))
        store.freeze(OUT/"results.json",dict(absolute=absolute,paired=paired,evidence=evidence,
            hero_only_replicated=bool(min(heroes)>0 and np.mean(heroes)>=.10),
            joint_eligible_for_40=bool(all(pass_joint) and np.mean(gains)>=.10)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--register",action="store_true")
    main(p.parse_args().register)
