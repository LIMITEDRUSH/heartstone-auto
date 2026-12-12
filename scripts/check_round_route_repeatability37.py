"""Do observed full-round option payoffs persist under two independently reassigned native futures?"""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import collect_native_option_values37 as trial

np,c,store,r,mix=trial.np,trial.c,trial.store,trial.r,trial.mix
OUT=trial.OUT/"future-check"
RUN=trial.RUN/"future-check"
BLOCKS=(1,3,5,7)
INITIAL_CODE="bedeb886a63880fb77edc79f4a2e6ba931c78dba6bd544305be599ec43a5c95b"


def protocol():
    store.freeze(OUT/"protocol.json",dict(code=INITIAL_CODE,collection=r.train.sha(trial.OUT/"collection-protocol.json"),
        upper=r.train.sha(trial.OUT/"upper-protocol.json"),lower=mix.read(trial.fit.OUT/"locked.json"),
        sample="All 128 scheduled openings per seed in fitting blocks 1,3,5,7, including unreached and identical arms. "
               "Original outcomes for this fitting pool already exist and the aggregate 32-block coverage was exposed. "
               "No winning-state selection, protected sources or changes to the ongoing router fit.",
        futures="For each reached first elective nominated-round decision run each of five locked options with two "
                "fresh keyed futures. Preserve prefix, current offers, native state (including any opponent lineups "
                "already installed in this round) and first visible decision. Replace remaining native RNG, not-yet "
                "drawn source assignments and all future turns' background commands with independently indexed draws, "
                "common across options within a future. Unreached roots retain their original identical paths. "
                "Reject any prefix, original visible summary, round or aligned source mismatch. Predicted repeatability "
                "is conditional on this exact decision state, not new human recordings or deployment access to RNG.",
        analysis="Give the best observed original raw rank option (uniform over ties) another two futures and compare "
                 "its actual rank to equal mass over the five options and to the neutral option. A potentially useful "
                 "value signal for further multiple-future training requires positive best-vs-uniform in each seed, "
                 "equal-seed gain >=.20 and 95% lower>0. Independently bootstrap openings within each seed; those seeds "
                 "use distinct native openings. Also report repeatable firsts, disagreement and finite denominators. "
                 "Original best-of-five consumes the realized result; never use it at deployment. This is separate "
                 "from the already locked autonomous 128-block normal screen and cannot change it."))
    store.freeze(OUT/"serialization-amendment.json",dict(original=INITIAL_CODE,current=r.train.sha(Path(__file__)),
        design=r.train.sha(OUT/"protocol.json"),reason="Engineering block zero stopped before applying a new future: "
        "the native BatchEnv.load binding accepts JSON text, whereas orjson.dumps returns bytes. Decode the same "
        "serialization as UTF-8 before calling load. Original protocol and strict post-load equality retained. "
        "No statistical root, new continuation outcome, threshold or other operative behavior changed."))


def key(*parts):
    raw="/".join(map(str,parts)).encode()
    return int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),"little")


def simulate(field,model,seed,block,arm,future,original,reference):
    start=trial.key_for(seed,block)
    schedule=trial.assignment(seed,start)
    turns=2+(np.arange(32)+32*block)%13
    cuts=[next((q for q in row["option_rounds"] if q["turn"]==t),None) for row,t in zip(reference,turns,strict=True)]
    cursor=np.zeros(32,int)
    seen=[None]*32
    observe,step=c.observation,c.step
    current_own=[]
    def before(env,seats,live):
        obs,own,moves=observe(env,seats,live)
        current_own[:] = own.tolist()
        for slot in own:
            h=int(slot)//8
            pivot=cuts[h]
            if pivot is None or cursor[h]!=pivot["index"] or seen[h] is not None:
                continue
            if obs["action_mask"][slot].sum()<=1 or round(20*float(obs["features"][slot,0]))!=turns[h]:
                raise ValueError("Changed assigned elective decision")
            visible=[c.array_sha(obs[name][slot]) for name in ("features","cards","action_mask")]
            state=c.orjson.loads(env.save(h))
            native=hashlib.sha256(c.orjson.dumps(state,option=c.orjson.OPT_SORT_KEYS)).hexdigest()
            draw=key("option-repeated-future",seed,start,h,future)
            words=[key("option-native",draw,k) for k in range(4)]
            state["game"]["rng"]={"s":words}
            env.load(h,c.orjson.dumps(state).decode("utf-8"))
            readback=c.orjson.loads(env.save(h))
            if readback!=state:
                raise ValueError("Native future installation changed additional state")
            own_again=env.observe()
            if [c.array_sha(own_again[name][slot]) for name in ("features","cards","action_mask")]!=visible:
                raise ValueError("Rekey altered current visible choices")
            seats.draw_seeds[h]=draw
            seen[h]=dict(native=native,public=visible,future=draw,already_drawn=len(seats.exposures[h]),
                         already_drawn_current=int(sum(x[0]==turns[h] for x in seats.exposures[h])))
        return obs,own,moves
    def advance(env,live,moves,obs):
        for slot in current_own:
            h=slot//8
            if seen[h] is None and moves[slot]!=reference[h]["actions"][cursor[h]]:
                raise ValueError("Changed learner prefix before fresh fork")
            cursor[h]+=1
        return step(env,live,moves,obs)
    def choose(h,t,state):
        if t==turns[h]:
            if seen[h] is None or not np.array_equal(state,cuts[h]["features"]):
                raise ValueError("Root operating state did not match the registered sample")
            return arm
        if seen[h] is not None and t>turns[h]:
            rng=np.random.default_rng(key("option-background",seen[h]["future"],t))
            return int(rng.choice(trial.OPTIONS,p=trial.MASS))
        return int(schedule[h,t])
    with patch.object(c,"observation",before),patch.object(c,"step",advance):
        rows,cost=trial.play(field,model,seed,start,choose)
    for h,(row,old) in enumerate(zip(rows,original,strict=True)):
        q=cuts[h]
        if row["native_seed"]!=old["native_seed"] or (q is None)!=(seen[h] is None):
            raise ValueError("Cutpoint or identity changed")
        if q is None:
            if row["actions"]!=old["actions"] or row["placement"]!=old["placement"] or row["sources"]!=old["sources"]:
                raise ValueError("An unreached assignment changed")
        elif row["actions"][:q["index"]]!=old["actions"][:q["index"]]:
            raise ValueError("Prefix verification failed")
        row["cut"]=seen[h]
    return dict(rows=rows,cost=cost,arm=arm,future=future)


def estimates(x):
    return trial.check.estimate(np.asarray(x,float))


def evaluate():
    if (OUT/"results.json").exists():
        return
    field,cat,_,_=trial.order.study.inputs()
    absolute,delta={},[]
    for s in trial.SEEDS:
        model=trial.fit.network(cat,s).eval()
        trial.fit.restore(s,trial.fit.EPOCHS,model)
        original_ranks=[];future_ranks=[];reached_mask=[];used=0;with_current=0
        for i in BLOCKS:
            receipt=mix.read(trial.receipt(s,i))
            old={}
            for a in trial.OPTIONS:
                ref=receipt["archives"][str(a)]
                path=Path(ref["path"])
                trial.fit.offline.checked(path,ref["sha256"])
                old[a]=c.read_gz(path)["rows"]
            original_ranks.extend(zip(*([g["placement"] for g in old[a]] for a in trial.OPTIONS),strict=True))
            branches={}
            for future in (1,2):
                streams={}
                for a in trial.OPTIONS:
                    if trial.base.paused(): return
                    path=RUN/str(s)/f"{i}-{future}-{a}.json.gz"
                    if not path.exists():
                        tape=simulate(field,model,s,i,a,future,old[a],old[-1])
                        c.gzip_write(path,tape)
                    z=c.read_gz(path)
                    if (z["arm"],z["future"])!=(a,future):raise ValueError("Archive mismatch")
                    rows=z["rows"]
                    streams[a]=[rows]
                    branches[future,a]=rows
                trial.base.source_parity(streams)
            for h in range(32):
                pivot=branches[1,-1][h]["cut"]
                reached_mask.append(pivot is not None)
                if pivot:
                    used+=1
                    with_current+=int(pivot["already_drawn_current"]>0)
                    for (j,a),rows in branches.items():
                        u=rows[h]["cut"]
                        if (u["native"],u["public"])!=(pivot["native"],pivot["public"]) or (u["future"]==pivot["future"])!=(j==1):
                            raise ValueError("Inconsistent shared or independent futures")
                future_ranks.append([[branches[j,a][h]["placement"] for a in trial.OPTIONS] for j in (1,2)])
            index={f"{j}/{a}":r.train.sha(RUN/str(s)/f"{i}-{j}-{a}.json.gz") for j in (1,2) for a in trial.OPTIONS}
            store.freeze(OUT/str(s)/f"block-{i}.json",dict(training_receipt=r.train.sha(trial.receipt(s,i)),branches=index))
        old=np.asarray(original_ranks)
        new=np.asarray(future_ranks)
        if old.shape!=(128,5) or new.shape!=(128,2,5):raise ValueError("Incomplete five-way future comparison")
        best=old==old.min(1,keepdims=True)
        rank=(new.mean(1)*best).sum(1)/best.sum(1)
        gain=new.mean((1,2))-rank
        delta.append(gain)
        absolute[str(s)]=dict(assigned=len(old),reached=used,already_drawn_current_opponents=with_current,
            distinct_original_ranks=int((old.min(1)!=old.max(1)).sum()),gain_vs_uniform=estimates(gain),
            gain_vs_neutral=estimates(new[:,:,0].mean(1)-rank),selected_mean=float(rank.mean()),
            complete_replays_or_branches=1280,resampled_complete_suffixes=10*used,
            any_first_original=int((old==1).any(1).sum()),any_first_in_both_fresh=int((new[reached_mask]==1).any(2).all(1).sum()),
            same_arm_first_in_both_fresh=int((new[reached_mask]==1).all(1).any(1).sum()))
    rng=np.random.default_rng(889271)
    means=np.mean([v[rng.integers(len(v),size=(10000,len(v)))].mean(1) for v in delta],0)
    mean=float(np.mean(delta))
    ci=np.quantile(means,[.025,.975]).tolist()
    store.freeze(OUT/"results.json",dict(by_seed=absolute,equal_seed_gain_vs_uniform=mean,ci95=ci,
        repeatability_gate=bool(min(v.mean() for v in delta)>0 and mean>=.20 and ci[0]>0),sealed_sources=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run"))
    mode=cli.parse_args().mode
    protocol()
    if mode=="run":
        trial.torch.set_num_threads(1)
        with mix.research.run_lock(OUT),trial.base.p.replay.recover.deferred_opponent_discover(),trial.order.native_support():
            evaluate()
