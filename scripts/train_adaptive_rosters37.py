"""Train native operators across recorded-roster difficulties, then return to unrestricted normal play."""
import argparse
import time
from pathlib import Path

import qualify_recorded_strength_course37 as rosters
import train_stratified_recruit37 as ordinary


core, pathsim, c, r, mix, store = ordinary.core, ordinary.paths, ordinary.c, ordinary.r, ordinary.mix, ordinary.store
torch, np, KEYS = core.torch, core.np, ordinary.KEYS
OUT=ordinary.OUT.parent/"adaptive-recorded-training-v1"
RUN=ordinary.RUN.parent/OUT.name
GRADES=(.25,.40,.55,.70,.85,1.)
END=384


def adapted(i):
    if i<=128:return i%4!=0
    if i<=256:return i%2==1
    return False


def plan(i,previous,role):
    level=previous["next_level"];count=previous["window_origins"]
    win=previous["window_win_mass"];top=previous["window_top4_mass"]
    return dict(quantile=GRADES[level] if role=="course" and adapted(i) else 1.,
                curriculum_batch=(role=="course" and adapted(i)),level=level,next_level=level,
                window_origins=count,window_win_mass=win,window_top4_mass=top)


def update_grade(state,panel):
    if not state["curriculum_batch"]:return
    rank=np.asarray(panel["root_rank_probabilities"])
    state["window_origins"]+=len(rank)
    state["window_win_mass"]+=float(rank[:,0].sum())
    state["window_top4_mass"]+=float(rank[:,:4].sum())
    n=state["window_origins"]
    if n!=512:return
    win=state["window_win_mass"]/n;top=state["window_top4_mass"]/n
    level=state["level"]
    if win>=.04 and top>=.50:level=min(level+1,len(GRADES)-1)
    elif win<.015:level=max(0,level-1)
    state.update(next_level=level,completed_window=[n,win,top],window_origins=0,window_win_mass=0.,window_top4_mass=0.)


def file(s,role,i):
    return OUT/str(s)/role/f"update-{i:03d}.json"


def reference(s,i):
    return ordinary.OUT/str(s)/"stratified"/f"update-{i:03d}.json"


def load(cat,s,role,i):
    if role=="normal" and i<=ordinary.END:
        return ordinary.load(cat,s,"stratified",i)
    model,opt=ordinary.load(cat,s,"stratified",0)
    if i:
        rec=mix.read(file(s,role,i))["checkpoint"]
        path=Path(rec["path"]);r.train.old.expect_sha(path,rec["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["role"],state["i"],state["next_key"])!=(s,role,i,KEYS[s]+128*(i+1)):
            raise ValueError("Different training role or resume key")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
    return model,opt


def initialize(engine,field,grades,cat):
    proof={}
    for s in KEYS:
        key=KEYS[s]-384
        normal,_=load(cat,s,"normal",0)
        course,_=load(cat,s,"course",0)
        if any(not torch.equal(x,y) for x,y in zip(normal.parameters(),course.parameters(),strict=True)):
            raise ValueError("Arm initialization diverges")
        originals=core.play(engine,field,normal,key,16,True,s)[0]
        easier=core.play(engine,grades[.4],course,key,16,True,s)[0]
        sources=0
        for full,low in zip(originals,easier,strict=True):
            if full["native_seed"]!=low["native_seed"]:
                raise ValueError("Different normal opening")
            aa,bb=[[e for e in row["sources"] if e[0]<7] for row in (full,low)]
            if aa!=bb:raise ValueError("Changed source before course starts")
            sources+=len(aa)
        # The full-strength grade must reproduce the paired archived control algorithm.
        a,old=pathsim.collect(engine,field,normal,key,8,True)
        b,new=pathsim.collect(engine,grades[1.],course,key,8,True)
        if old!=new or any(not np.array_equal(a[k],b[k]) for k in a):
            raise ValueError("Full-strength grade changed native trees or optimization inputs")
        proof[s]=dict(prefix_origins=16,pre_t7_equal_source_entries=sources,
                      exact_full_grade_origins=8,exact_full_grade_terminal_paths=new["terminals"])
    store.freeze(OUT/"engineering.json",proof)


def train_step(engine,fields,cat,s,role,i):
    dest=file(s,role,i)
    if dest.exists():return
    started=time.monotonic()
    prevpath=file(s,role,i-1)
    previous=mix.read(prevpath)["course"] if prevpath.exists() else dict(next_level=1,window_origins=0,
                                                                         window_win_mass=0.,window_top4_mass=0.)
    if role=="course" and i>1 and not prevpath.exists():raise ValueError("Missing curriculum history")
    level=plan(i,previous,role)
    key=KEYS[s]+128*i
    model,opt=load(cat,s,role,i-1);model.eval()
    data,panel=pathsim.collect(engine,fields[level["quantile"]],model,key,ordinary.N,True)
    metrics=ordinary.update(model,opt,data,key,ordinary.N);del data
    update_grade(level,panel)
    path=RUN/str(s)/role/f"update-{i:03d}.pt"
    store.durable(path,lambda fd:torch.save(dict(i=i,s=s,role=role,next_key=key+128,
                         model=model.state_dict(),optimizer=opt.state_dict()),fd))
    tape=c.gzip_write(dest.with_suffix(".json.gz"),panel)
    rank=np.array(panel["root_rank_probabilities"])
    store.freeze(dest,dict(i=i,key=key,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),tape=tape,
        seconds=time.monotonic()-started,origins=ordinary.N,terminals=panel["terminals"],forks=panel["forks"],
        win_mass=float(rank[:,0].sum()),top4_mass=float(rank[:,:4].sum()),cost=panel["cost"],course=level,**metrics))
    print(i,s,role,level["quantile"],panel["terminals"],metrics["raw_nontrivial_decisions"],flush=True)


def screen(engine,field,cat,i):
    controls=mix.research.OUT/"recorded-close-v1/matched-field/original"
    runs={}
    for s in KEYS:
        for role in ("parent","economic","start"):
            folder=core.OUT/"dev-064"/str(s) if role=="start" else controls/f"{role}-{s}"
            runs[f"{s}-{role}"]=[c.read_gz(folder/f"{key}.json.gz") for key in mix.DEV_BLOCKS]
        for role in ("course","normal"):
            model,_=load(cat,s,role,i);runs[f"{s}-{role}"]=blocks=[]
            for key in mix.DEV_BLOCKS:
                if core.paused():return
                dest=OUT/f"dev-{i:03d}"/f"{s}-{role}"/f"{key}.json.gz"
                cached=ordinary.OUT/"dev"/f"{s}-stratified"/dest.name
                if role=="normal" and i==ordinary.END and cached.exists():dest=cached
                if not dest.exists():c.gzip_write(dest,core.play(engine,field,model,key,32,False,s)[0])
                blocks.append(c.read_gz(dest))
    core.source_parity(runs)
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()}
    paired={};gains=[];ok=[]
    for s in KEYS:
        label=f"{s}-course";refs=[f"{t}-parent" for t in KEYS]+[f"{s}-{x}" for x in ("start","economic","normal")]
        paired[label]={k:r.compare.interval(r.compare.compare(runs[label],runs[k],False)) for k in refs}
        gains.append(paired[label][f"{s}-parent"]["estimate"][0])
        ok.append(all(v["estimate"][0]>0 for v in paired[label].values()) and absolute[label]["first"]>=1
                  and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
    store.freeze(OUT/f"dev-{i:03d}/results.json",dict(absolute=absolute,paired=paired,descriptive=i!=END,
                 qualifies=bool(i==END and all(ok) and np.mean(gains)>=.1)))


def main(mode):
    store.freeze(OUT/"protocol.json",dict(driver=r.train.sha(Path(__file__)),training=r.train.sha(ordinary.OUT/"protocol.json"),
        prior_coverage=r.train.sha(rosters.OUT/"qualified.json"),quantiles=GRADES,seeds=list(KEYS),updates=END,
        rationale="The former fixed .40/.70 qualification for the economic actor failed as predeclared. At .40 both seeds did generate eight distinct paid-and-operated winning origins but the second had only one at .70. Keep that result. Instead train a different independent complete compact actor, integrate alternative investment and redraw outcomes into full-game gradients, and adapt the late opponent distribution to realized training returns while retaining ordinary full-strength batches throughout. Gradual learned exposure and a final all-normal consolidation are the treatment.",
        environment="All opponents remain intact independently drawn real training-bank rosters, turn 1..6 unrestricted. T7 onward when graded: retain records at or below ceil(q*n) quantile of same-turn board atk+hp, including ties. Never scale units, alter rules or reward. Start q=.40. Every 512 curriculum roots per seed use their probability-weighted first/top4 rate. If first>=.04 & top4>=.50 go one grade up; if first<.015 go one down; otherwise stay. Limits .25..1. No evaluation result enters this rule. Updates 1..128 three of each four use the current grade; 129..256 every odd update; 257..384 exclusively ordinary unrestricted field. No grade, hidden source, evaluation statistic or future is a policy feature.",
        control="Both arms start from compact-064 with identical zero interaction, empty optimizer, 32 cold origins, unchanged stratified actor/critic collector, sampling keys and 6144 optimizer draws/update. Reuse exact immutable ongoing stratified unrestricted comparator through update 128; after that continue its locked optimizer through 384 with same unrestricted field, in this study only. Thus 2,359,296 optimizer draws per seed and arm, differing actual unique decisions, branches and terminal counts reported; no duplicate run of an existing control.",
        endpoints="Update 128 is descriptive training-bank development only whenever both matched controls exist. Use fixed 384 as the only eligible endpoint. Test on the unrestricted 192 development openings. Both treatment seeds must improve mean rank vs both original parents and their own economic, matched normal and starting controllers, mean own-parent gain >=.10, >=1 first and >=16 paid then bought and played/magnetized per seed. Only then go to new unrestricted 256 starts and all controls, then the original 40-source development/causal/formal and single sealed confirmation gates. A win on a graded field does not establish normal play."))
    if mode=="register":return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),core.p.replay.recover.deferred_opponent_discover():
        eng,bank,cat,_,ref=r.train.field.inputs();raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        full=mix.fields(bank,raw)[0][0];fields={};indices={}
        for q in GRADES:fields[q],indices[str(q)]=rosters.graded(full,q)
        historical=mix.read(rosters.OUT/"training-rosters.json")
        for q in rosters.GRADES:
            for t,row in indices[str(q)].items():
                if row!=historical[str(q)][str(t)]:raise ValueError("Changed historical grade or indices")
        store.freeze(OUT/"grade-indices.json",indices)
        store.freeze(OUT/"inputs.json",dict(build=eng.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],
            grades=r.train.sha(OUT/"grade-indices.json"),starting_weights=mix.read(ordinary.OUT/"inputs.json")["starting_weights"],
            projected_normal=ordinary.END,field_code=r.train.sha(Path(rosters.__file__))))
        if not (OUT/"engineering.json").exists():initialize(eng,full,fields,cat)
        for i in range(1,END+1):
            for s in KEYS:
                if core.paused():return
                train_step(eng,fields,cat,s,"course",i)
            if i>=ordinary.END and not (OUT/f"dev-{ordinary.END:03d}/results.json").exists() and all(
                    reference(s,ordinary.END).exists() for s in KEYS):
                screen(eng,full,cat,ordinary.END)
        if not all(reference(s,ordinary.END).exists() for s in KEYS):return
        store.freeze(OUT/"normal-handoff.json",{s:dict(receipt=r.train.sha(reference(s,ordinary.END)),
                           checkpoint=mix.read(reference(s,ordinary.END))["checkpoint"]) for s in KEYS})
        for i in range(ordinary.END+1,END+1):
            for s in KEYS:
                if core.paused():return
                train_step(eng,fields,cat,s,"normal",i)
        store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(file(s,role,END))["checkpoint"]
                     for s in KEYS for role in ("course","normal")})
        screen(eng,full,cat,END)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","train"))
    main(cli.parse_args().mode)
