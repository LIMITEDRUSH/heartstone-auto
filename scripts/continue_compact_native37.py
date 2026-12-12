"""Extend two improving full-recruit policies from their exact fixed 384-update endpoints."""
import argparse
import time
from pathlib import Path

import train_compact_native37 as base


c, mix, r, store, torch, np = base.c, base.mix, base.r, base.store, base.torch, base.np
OUT = base.OUT.parent / "compact-long-recruit-v1"
RUN = base.RUN.parent / OUT.name
START = 384
STAGES = (768, 1536)
FRESH = tuple(491_735_021 + 64*i for i in range(16))


def receipt(s, i):
    return OUT / str(s) / f"update-{i:04}.json"


def state_at(s, i):
    if i == START:
        return mix.read(base.OUT / "online/closed.json")["endpoints"][str(s)]
    return mix.read(receipt(s,i))["checkpoint"]


def restore(cat, s, i):
    model, opt = base.restore(cat,s,START)
    ck = state_at(s,i)
    path = Path(ck["path"])
    r.train.old.expect_sha(path,ck["sha256"])
    state = torch.load(path,map_location="cpu",weights_only=True)
    if (state["s"],state["i"],state["next_key"]) != (s,i,base.KEYS[s]+128*(i+1)):
        raise ValueError("Wrong model, optimizer or next normal-opening seed")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    if not opt.state or not any(v["step"].item()>0 for v in opt.state.values()):
        raise ValueError("Missing inherited optimizer steps")
    return model,opt


def protocol():
    closed = mix.read(base.OUT/"online/closed.json")
    if (closed["reason"],closed["i"]) != ("fixed_endpoint", START):
        raise ValueError("Original fixed study did not close at its expected endpoint")
    r.train.old.expect_sha(base.OUT/"online/screen-384.json",closed["screen"])
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)), original=r.train.sha(Path(base.__file__)),
        original_protocol=r.train.sha(base.OUT/"online-protocol.json"), original_screen=closed["screen"],
        actual_training=r.train.sha(base.OUT/"online/training-curve-384.json"), starts=closed["endpoints"],
        milestones=STAGES, fresh_keys=FRESH, development=mix.DEV_BLOCKS,
        justification="The preceding study did not pass its first-per-seed gate and remains closed. Both independently "
                      "trained endpoints nevertheless improved raw mean rank versus both parents, own economic policy and "
                      "own initializer; all eight paired development intervals excluded zero. Both stochastic training "
                      "means also improved from the first to the last 3072 cold starts. This evidence supports a distinct "
                      "longer training study with the old fixed endpoints retained as mandatory controls.",
        learning="Restore both independent update-384 optimizers, actors and next unopened sampling keys. Identical "
                 "native 37.2 sampler, original 185-source field, public actor and exact base.play/base.update functions. "
                 "Every update uses 32 new normal games per seed; no action bonus, extra observation, seed search, replay "
                 "of old optimization data or curriculum. All receipts and endpoint weights retained.",
        selection="At cumulative 768 and 1536, use the existing 192 development roots, never the 40 or sealed 39. Both "
                  "seeds must beat BOTH original parents, their own Gen24, distilled initialization and frozen update 384 "
                  "on mean rank; mean own-parent gain >=.10, >=1 first and >=16 paid then bought and played per seed. "
                  "Lock first joint pass; no mixing checkpoints across seeds. Stop at 768 for severe joint regression "
                  "only when both lose >=.50 ranks to 384 with no gain vs own original. Otherwise fixed 1536 close.",
        independent="Only after eligible lock, 512 previously unused normal training-bank starts shared across the two "
                    "seeds and all five comparators. Same winning thresholds as development, common-root paired "
                    "bootstrap and seed-equal own-parent gain. No look at these starts before weights lock. Only then "
                    "consider the 40-source checks. Formal practical gain, uncertainty, crown and safety gates, "
                    "attribution for payment/operations, and one sealed-source check remain additional requirements."))


def summarize(runs):
    base.source_parity(runs)
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={}; own=[]; qualifies=[]; declines=[]
    for s in base.KEYS:
        label=f"{s}-candidate"
        names=[f"{t}-parent" for t in base.KEYS]+[f"{s}-{k}" for k in ("economic","initial","start384")]
        comps={name:r.compare.compare(runs[label],runs[name],False) for name in names}
        paired[label]={k:r.compare.interval(v) for k,v in comps.items()}
        gain=comps[f"{s}-parent"][:,0].mean()
        own.append(comps[f"{s}-parent"])
        qualifies.append(all(v[:,0].mean()>0 for v in comps.values()) and absolute[label]["first"]>=1
                         and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
        declines.append(gain<=0 and comps[f"{s}-start384"][:,0].mean()<=-.50)
    avg=r.compare.interval(np.mean(own,axis=0))
    return dict(absolute=absolute,paired=paired,equal_seed_own_parent=avg,
                qualifies=bool(all(qualifies) and avg["estimate"][0]>=.10),joint_regression=bool(all(declines)))


def assess(eng,field,cat,parents,i,fresh):
    folder=OUT/("normal" if fresh else f"development-{i:04}")
    controls=mix.research.OUT/"recorded-close-v1/matched-field/original"
    seeds=FRESH if fresh else mix.DEV_BLOCKS
    runs={}
    if fresh:
        head=mix.read(r.base.donor.HEAD)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        torch.cuda.set_per_process_memory_fraction(.28)
        net=c.load_policy(head["path"],"cuda")
        experts=base.d.controls.experts(cat,mix.read(c.direct.pilot.DATA/"banks/train.json"))
    for s,(parent_path,parent_sha) in parents.items():
        if fresh:
            r.train.old.expect_sha(parent_path,parent_sha)
            parent=c.load_policy(parent_path,"cuda")
        for role in ("parent","economic","initial","start384","candidate"):
            label=f"{s}-{role}"
            blocks=runs[label]=[]
            if not fresh and role in ("parent","economic","initial","start384"):
                if role in ("parent","economic"):
                    orig=controls/f"{role}-{s}"
                else:
                    orig=base.OUT/f"dev-{0 if role=='initial' else START:03}"/str(s)
                blocks.extend(c.read_gz(orig/f"{key}.json.gz") for key in seeds)
                continue
            model=None
            if role in ("initial","start384","candidate"):
                model=(base.restore(cat,s,0)[0] if role=="initial" else restore(cat,s,i if role=="candidate" else START)[0])
            for key in seeds:
                if base.paused():return None
                dest=folder/label/f"{key}.json.gz"
                if not dest.exists():
                    if model is None:
                        rows=mix.games.rollout(eng,field[0],parent if role=="parent" else net,key,32,
                            None if role=="parent" else experts[s],trace=True,source_order=field[1])[2]
                    else:
                        rows=base.play(eng,field,model,key,32,False,s)[0]
                    c.gzip_write(dest,rows)
                blocks.append(c.read_gz(dest))
    roots=None
    for blocks in runs.values():
        native=[g["native_seed"] for g in sum(blocks,[])]
        if len(native)!=32*len(seeds) or len(set(native))!=len(native) or (roots is not None and native!=roots):
            raise ValueError("Incomplete or mispaired normal benchmark")
        roots=native
    result=summarize(runs)
    store.freeze(folder/"results.json",result)
    return result


def train(eng,field,cat,parents):
    agents={}
    for i in range(START+1,STAGES[-1]+1):
        for s in base.KEYS:
            if base.paused():return
            dest=receipt(s,i)
            if dest.exists():continue
            if s not in agents:agents[s]=restore(cat,s,i-1)
            model,opt=agents[s]
            key=base.KEYS[s]+128*i
            started=time.monotonic()
            rows,cost,data=base.play(eng,field,model,key,32,True,s)
            metrics=base.update(model,opt,data,key,32)
            del data
            path=RUN/str(s)/f"update-{i:04}.pt"
            store.durable(path,lambda fd:torch.save(dict(s=s,i=i,next_key=key+128,model=model.state_dict(),
                                                         optimizer=opt.state_dict()),fd))
            tape=c.gzip_write(dest.with_suffix(".json.gz"),rows)
            store.freeze(dest,dict(s=s,i=i,key=key,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),
                                   tape=tape,seconds=time.monotonic()-started,cost=cost,absolute=mix.dev.score(rows),**metrics))
            print(s,i,metrics["decisions"],metrics["preupdate_max"],flush=True)
        if i in STAGES:
            dest=OUT/f"development-{i:04}/results.json"
            result=mix.read(dest) if dest.exists() else assess(eng,field,cat,parents,i,False)
            if result is None:return
            reason=("fresh_normal" if result["qualifies"] else "joint_regression" if result["joint_regression"]
                    else "fixed_endpoint" if i==STAGES[-1] else None)
            if reason:
                store.freeze(OUT/"closed.json",dict(i=i,reason=reason,development=r.train.sha(dest),
                                                    endpoints={s:state_at(s,i) for s in base.KEYS}))
                return


def main(mode):
    protocol()
    if mode=="register":return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover():
        eng,bank,cat,parents,ref=r.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        store.freeze(OUT/"inputs.json",dict(engine=eng.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],
            parents={s:h for s,(_,h) in parents.items()},original= mix.read(base.OUT/"online/inputs.json"),filter=base.p.FILTER))
        if mode=="train" and not (OUT/"closed.json").exists():
            train(eng,field,cat,parents)
        if mode=="fresh":
            lock=mix.read(OUT/"closed.json")
            if lock["reason"]!="fresh_normal" or any(state_at(s,lock["i"])!=lock["endpoints"][str(s)] for s in parents):
                raise ValueError("No eligible frozen pair")
            if not (OUT/"normal/results.json").exists():assess(eng,field,cat,parents,lock["i"],True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","train","fresh"))
    main(cli.parse_args().mode)
