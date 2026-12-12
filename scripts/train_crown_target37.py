"""Adapt the terminal first-place premium to observed training wins under full normal rules."""
import argparse
import time
from pathlib import Path
from unittest.mock import patch

import continue_compact_native37 as control


base, c, r, mix, store, np, torch = control.base, control.c, control.r, control.mix, control.store, control.np, control.torch
OUT=control.OUT.parent/"compact-crown-target-v1"
RUN=control.RUN.parent/OUT.name
START,END=control.START,control.STAGES[0]
PERIOD=32
FIRST_TARGET=.025


def file(s,i):
    return OUT/str(s)/f"update-{i:04}.json"


def bonus(previous, wins, n):
    if n!=1024 or not 0<=wins<=n:raise ValueError("Incorrect completed training window")
    return float(np.clip(previous+100*(FIRST_TARGET-wins/n),2.1,16.1))


def funding(s):
    rows=[mix.read(base.OUT/str(s)/f"online-{i:03}.json")["absolute"] for i in range(START-PERIOD+1,START+1)]
    n=sum(a["games"] for a in rows); wins=sum(a["first"] for a in rows)
    return dict(initial_bonus=bonus(2.1,wins,n),previous_wins=wins,previous_starts=n)


def utility(premium):
    return torch.tensor([(4.5-rank+premium*(rank==1))/4 for rank in range(1,9)],dtype=torch.float32)


def load(cat,s,i):
    model,opt=control.restore(cat,s,START)
    if i>START:
        info=mix.read(file(s,i));ckpt=info["checkpoint"];p=Path(ckpt["path"])
        r.train.old.expect_sha(p,ckpt["sha256"])
        state=torch.load(p,map_location="cpu",weights_only=True)
        if (state["s"],state["i"],state["next_key"],state["next_bonus"])!=(s,i,base.KEYS[s]+128*(i+1),info["next_bonus"]):
            raise ValueError("Inconsistent model, optimizer, bonus or sampler")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
    return model,opt


def protocol():
    if not torch.equal(utility(2.1),base.UTILITY):raise ValueError("Rank utility differs at original multiplier")
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)), matched=r.train.sha(control.OUT/"protocol.json"),
        start=START, end=END, sha_start={s:control.state_at(s,START) for s in base.KEYS},
        first_window={s:funding(s) for s in base.KEYS}, fresh_keys=[501_735_021+64*i for i in range(16)],
        evidence="In two ordinary 384-update runs the final training window had only 13 and 11 wins out of 3072, "
                 "even as both seeds' actual mean rank improved. The normal greedy development endpoints beat both "
                 "parents, the economic controller and their own initializer on rank but won only 1 and 0 of 192 each.",
        learning="Compare the ongoing exact fixed-premium continuation to adaptive first-place utility. Identical own "
                 "update-384 weights, full AdamW state, native sampler, public actor, critic CE, ordinary rules, "
                 "all 32 roots/update, previous-key schedule and PPO algorithm. No extra outcome branch, course or "
                 "extra probability on paid upgrades. Terminal utility (4.5-rank+b*first)/4; the public distributional "
                 "baseline uses the same current b. Hold b fixed during each 32-update window. Before each window "
                 "b=clip(b_previous+100*(.025-firsts/1024),2.1,16.1) using only the preceding actual categorical "
                 "training window. For update 385 use the original last 1024 training games and previous b=2.1. "
                 "The training win target is a controller setpoint, not a change in final acceptance or a guarantee "
                 "about greedy deployment. Report unchanged raw placement, first, top4, eighth and action coverage.",
        evaluation="Only cumulative 768 eligible; same number of complete roots and same PPO pass/KL rule, report "
                   "actual effective decisions and optimizer draws in both policies. All 192 ordinary development "
                   "roots and all existing long-run controls. Each seed must beat own 384, own initializer, own Gen24, "
                   "both original parents and equal-origin fixed-premium 768 on raw mean rank, have >=1 first, >=16 paid "
                   "then bought and played/magnetized, no fewer firsts than matched per seed, and >=2 additional firsts "
                   "over matched total. Mean own-parent gain >=.10. Only if met run a separate 512 fresh full-field "
                   "paired replication with frozen controls; same thresholds there. Raw formal gates remain additional."))


def screen(engine,field,cat):
    runs={}
    old=mix.research.OUT/"recorded-close-v1/matched-field/original"
    for s in base.KEYS:
        dirs=dict(parent=old/f"parent-{s}", economic=old/f"economic-{s}",initial=base.OUT/"dev-000"/str(s),
                  start384=base.OUT/"dev-384"/str(s),matched=control.OUT/f"development-{END:04}"/f"{s}-candidate")
        for role,directory in dirs.items():
            runs[f"{s}-{role}"]=[c.read_gz(directory/f"{key}.json.gz") for key in mix.DEV_BLOCKS]
        model,_=load(cat,s,END);blocks=runs[f"{s}-candidate"]=[]
        for key in mix.DEV_BLOCKS:
            if base.paused():return
            dest=OUT/"development"/f"{s}-candidate"/f"{key}.json.gz"
            if not dest.exists():c.gzip_write(dest,base.play(engine,field,model,key,32,False,s)[0])
            blocks.append(c.read_gz(dest))
    result=control.summarize(runs)
    first_gain=0; ok=[]
    for s in base.KEYS:
        k=f"{s}-candidate";m=f"{s}-matched"
        diff=r.compare.interval(r.compare.compare(runs[k],runs[m],False))
        result["paired"][k][m]=diff
        wins=result["absolute"][k]["first"]-result["absolute"][m]["first"]
        first_gain+=wins;ok.append(diff["estimate"][0]>0 and wins>=0)
    result["qualifies"]=bool(result["qualifies"] and all(ok) and first_gain>=2)
    result["additional_firsts_vs_matched"]=first_gain
    store.freeze(OUT/"development/results.json",result)


def main(mode):
    protocol()
    if mode=="register":return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover():
        engine,bank,cat,_,info=r.train.field.inputs()
        field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
        store.freeze(OUT/"inputs.json",dict(engine=engine.build_info()["source_hash"],bank=info["replay_banks"]["warmstart"],
                     filter=base.p.FILTER))
        agents={}
        for i in range(START+1,END+1):
            for s in base.KEYS:
                if base.paused():return
                dest=file(s,i)
                if dest.exists():continue
                if s not in agents:agents[s]=load(cat,s,i-1)
                model,opt=agents[s];key=base.KEYS[s]+128*i
                previous=mix.read(file(s,i-1)) if i>START+1 else None
                b=previous["next_bonus"] if previous else funding(s)["initial_bonus"]
                started=time.monotonic()
                with patch.object(base,"UTILITY",utility(b)):
                    rows,cost,data=base.play(engine,field,model,key,32,True,s)
                    if i==START+1:
                        counterpart=control.receipt(s,i).with_suffix(".json.gz")
                        if rows!=c.read_gz(counterpart):raise ValueError("Initial source, action or terminal differs from matched PPO")
                    metric=base.update(model,opt,data,key,32)
                del data
                score=mix.dev.score(rows)
                window_start=(i-START-1)%PERIOD==0
                wins=score["first"]+(0 if window_start else previous["window_firsts"])
                origins=32+(0 if window_start else previous["window_origins"])
                new_b=bonus(b,wins,origins) if origins==1024 else b
                fn=RUN/str(s)/f"update-{i:04}.pt"
                store.durable(fn,lambda fd:torch.save(dict(s=s,i=i,next_key=key+128,next_bonus=new_b,
                                     model=model.state_dict(),optimizer=opt.state_dict()),fd))
                tape=c.gzip_write(dest.with_suffix(".json.gz"),rows)
                store.freeze(dest,dict(i=i,s=s,bonus=b,next_bonus=new_b,window_firsts=wins,window_origins=origins,
                    checkpoint=dict(path=str(fn),sha256=r.train.sha(fn)),seconds=time.monotonic()-started,key=key,
                    tape=tape,cost=cost,absolute=score,**metric))
                print(s,i,b,score["first"],metric["decisions"],flush=True)
        store.freeze(OUT/"locked.json",{s:mix.read(file(s,END))["checkpoint"] for s in base.KEYS})
        if (control.OUT/f"development-{END:04}/results.json").exists() and not (OUT/"development/results.json").exists():
            screen(engine,field,cat)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","train"))
    main(cli.parse_args().mode)
