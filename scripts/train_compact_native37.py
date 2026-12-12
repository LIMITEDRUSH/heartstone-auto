"""Train and deploy an independent compact actor directly in ordinary native lobbies on CPU."""
import argparse
import time
from pathlib import Path

import distill_compact_recruit37 as student

p, r, c, mix, d, L, np, torch, store = (student.prep,student.r,student.c,student.mix,student.d,student.L,
                                         student.np,student.torch,student.store)
OUT,RUN=student.OUT,student.RUN
KEYS={19001:201_985_300,29003:211_985_300}
CHECK=(64,192,384)
UTILITY=torch.tensor([(4.5-v+2.1*(v==1))/4 for v in range(1,9)],dtype=torch.float32)


def paused():
    return (mix.research.RUN/"pause.requested").exists()


def restore(cat,s,i):
    model,_=student.load(s,cat,student.EPOCHS)
    opt=torch.optim.AdamW(model.parameters(),lr=.00018,weight_decay=.0002)
    if i:
        ck=mix.read(OUT/str(s)/f"online-{i:03d}.json")["checkpoint"]
        path=Path(ck["path"]);r.train.old.expect_sha(path,ck["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["i"],state["next_key"])!=(s,i,KEYS[s]+128*(i+1)):
            raise ValueError("Compact policy resume mismatch")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
    return model,opt


def play(engine,field,model,key,n,training,s):
    env=engine.BatchEnv(n,seed=key,controlled=tuple(range(8)),config=mix.dev.exam.fnd.store.old.full_rules(),threads=2)
    seats=mix.games.SourceSeats(env,field[0],key,field[1])
    filt=c.action_filter(p.filter_spec(),env.n_slots);live=np.ones(n,bool)
    streams=[np.random.default_rng(np.random.SeedSequence([29337,s,key,i])) for i in range(n)]
    rows=[dict(native_seed=c.orjson.loads(env.save(i))["game"]["seed"],actions=[],upgrades=[],
               paid_legal=0,paid_declined=0,end_turn=[]) for i in range(n)]
    tape={k:[] for k in ("f","ids","mask","hero","action","lp","v","lane","turn")}
    physical=0
    model.eval()
    for step in range(1,4001):
        obs,own,moves=c.observation(env,seats,live)
        if len(own):
            lanes=own//8
            f,ids=obs["features"][own],obs["cards"][own]
            mask=filt.apply(f,obs["action_mask"][own],own)
            ff,ii=d.public(f,ids);heroes=ids[:,L.C["hero"][0]:L.C["powers"][1]].astype(np.int32)
            active=np.flatnonzero(mask.sum(1)>1)
            act=mask.argmax(1)
            turn=np.rint(20*f[:,0]).astype(int)
            if len(active):
                inputs=[torch.from_numpy(z[active]) for z in (ff,ii,mask,heroes)]
                with torch.inference_mode():
                    logits=model(*inputs)
                    lp=logits.log_softmax(1).numpy()
                    v=model.value(inputs[0]).softmax(1)@UTILITY if training else None
                if training:
                    noise=np.stack([streams[i].gumbel(size=245) for i in lanes[active]])
                    a=(lp+noise).argmax(1)
                    vals=(ff[active],ii[active],mask[active],heroes[active],a,lp[np.arange(len(a)),a],
                          v.numpy(),lanes[active],turn[active])
                    for bucket,value in zip(tape.values(),vals,strict=True):bucket.append(value)
                else:a=lp.argmax(1)
                act[active]=a
            if not mask[np.arange(len(own)),act].all():raise ValueError("Compact policy selected illegal action")
            moves[own]=act;filt.record(own,act)
            for j,lane in enumerate(lanes):
                row=rows[lane];a=int(act[j]);t=int(turn[j]);tier=int(round(6*f[j,10]));price=int(round(10*f[j,11]))
                if price>0 and mask[j,3]:
                    row["paid_legal"]+=1;row["paid_declined"]+=int(a!=3)
                if a==3:row["upgrades"].append(dict(turn=t,from_tier=tier,price=price,decision=len(row["actions"])))
                if a==0:
                    board=f[j,slice(*L.F["board"])].reshape(7,L.MINION_F)
                    row["end_turn"].append(dict(turn=t,tier=tier,size=int(board[:,0].sum()),total_atk_hp=int(round(10*board[:,1:3].sum()))))
                row["actions"].append(a)
        physical+=int(live.sum())
        stopped,info=c.step(env,live,moves,obs)
        for lane in stopped:
            rows[lane].update(placement=int(info["placement"][lane*8]),sources=seats.exposures[lane])
        if not live.any():break
    if live.any() or not all(g.get("sources") for g in rows):raise ValueError("Incomplete sourced normal game")
    cost=dict(physical_steps=physical,batches=step,origins=n)
    if not training:return rows,cost,None
    arrays={k:np.concatenate(v) for k,v in tape.items()}
    rank=np.array([g["placement"]-1 for g in rows]);lane=arrays["lane"]
    arrays["rank"]=rank[lane];advantages=np.zeros(len(lane),np.float32)
    for i in range(n):
        tail=float(UTILITY[rank[i]]);ix=np.flatnonzero(lane==i)
        for j,k in zip(ix[-2::-1],ix[:0:-1],strict=True):
            lam=1. if arrays["turn"][j]==arrays["turn"][k] else .80
            tail=(1-lam)*arrays["v"][k]+lam*tail
            advantages[j]=tail-arrays["v"][j]
        if len(ix):advantages[ix[-1]]=float(UTILITY[rank[i]])-arrays["v"][ix[-1]]
    arrays["adv"]=advantages
    return rows,cost,{k:torch.from_numpy(v) for k,v in arrays.items()}


def update(model,opt,data,key,n):
    ids=torch.arange(len(data["v"]));prior=data["lp"];rng=np.random.default_rng([key,39931])
    def values(ix):
        z=model(*(data[k][ix] for k in ("f","ids","mask","hero")))
        lp=z.log_softmax(1)
        return lp[torch.arange(len(ix)),data["action"][ix]],lp,z
    with torch.no_grad():
        check=max(float((values(ix)[0]-prior[ix]).abs().max()) for ix in ids.split(256))
    if check>.001:raise ValueError(f"Behavior probability drift {check}")
    metrics=[];draws=0;passes=0;nobs=len(ids)
    scale=nobs/(n*150)
    model.train()
    for epoch in range(2):
        for batch in np.array_split(rng.permutation(nobs),max(1,int(np.ceil(nobs/256)))):
            ix=torch.from_numpy(batch)
            picked,logp,z=values(ix);diff=picked-prior[ix];ratio=diff.exp()
            adv=data["adv"][ix]
            pi=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()*scale
            rank=torch.nn.functional.cross_entropy(model.value(data["f"][ix]),data["rank"][ix])
            entropy=-(z.softmax(1)*logp).sum(1).mean()
            loss=pi+.20*rank-.002*entropy
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(grad):raise ValueError("Nonfinite terminal update")
            opt.step();draws+=len(ix)
            metrics.append([float(v.detach()) for v in (pi,rank,entropy,grad)])
        passes+=1
        with torch.no_grad():
            change=torch.cat([values(ix)[0]-prior[ix] for ix in ids.split(256)])
            kl=float((change.exp()-1-change).mean())
        if kl>.025:break
    return dict(decisions=nobs,optimizer_draws=draws,passes=passes,policy_kl=kl,preupdate_max=check,
                paid_in_batch=int(((data["action"]==3)&(data["f"][:,11]>0)).sum()),
                fees_declined=int(((data["action"]!=3)&data["mask"][:,3]&(data["f"][:,11]>0)).sum()),
                losses=np.mean(metrics,0).tolist())


def source_parity(arms):
    known={}
    for blocks in arms.values():
        for group in blocks:
            for row in group:
                for t,seat,source in row["sources"]:
                    key=(row["native_seed"],t,seat)
                    if known.setdefault(key,source)!=source:raise ValueError("Unmatched opponent roster")


def screen(engine,field,cat,i):
    controls=mix.research.OUT/"recorded-close-v1/matched-field/original";runs={}
    for s in KEYS:
        for role in ("parent","economic"):
            runs[f"{s}-{role}"]=[c.read_gz(controls/f"{role}-{s}"/f"{k}.json.gz") for k in mix.DEV_BLOCKS]
        for j in sorted({0,i}):
            model,_=restore(cat,s,j);blocks=[]
            for key in mix.DEV_BLOCKS:
                if paused():return
                dest=OUT/f"dev-{j:03d}"/str(s)/f"{key}.json.gz"
                if not dest.exists():c.gzip_write(dest,play(engine,field,model,key,32,False,s)[0])
                blocks.append(c.read_gz(dest))
            runs[f"{s}-{j}"]=blocks
    source_parity(runs)
    absolute={k:mix.dev.score(sum(v,[])) for k,v in runs.items()};pairs={};passes=[];gains=[];bad=[]
    for s in KEYS:
        label=f"{s}-{i}";refs=[f"{t}-parent" for t in KEYS]+[f"{s}-economic"]
        if i:refs.append(f"{s}-0")
        pairs[label]={other:r.compare.interval(r.compare.compare(runs[label],runs[other],False)) for other in refs}
        gains.append(pairs[label][f"{s}-parent"]["estimate"][0])
        passes.append(i>0 and all(z["estimate"][0]>0 for z in pairs[label].values())
                      and absolute[label]["first"]>=1 and absolute[label]["paid_then_buy_and_play_or_magnetize"]>=16)
        bad.append(i>0 and pairs[label][f"{s}-0"]["estimate"][0]<=-.50 and gains[-1]<=0)
    store.freeze(OUT/"online"/f"screen-{i:03d}.json",dict(absolute=absolute,paired=pairs,
                   qualifies=bool(all(passes) and np.mean(gains)>=.10),severe_decline_both=bool(all(bad))))


def main(mode):
    store.freeze(OUT/"online-protocol.json",dict(driver=r.train.sha(Path(__file__)),student=r.train.sha(OUT/"distillation-protocol.json"),
        keys=KEYS,milestones=CHECK,development=mix.DEV_BLOCKS,regular_rules="Seven unscaled recorded seats from 185 training sources, full rules, normal cold starts at every update. Independent compact policy takes all learner decisions. No parent score, forced tier, policy anchor or search at training or deployment. Only current public fields, legal menu, hero and powers. CPU single-thread neural inference, native two threads.",
        training="Two seeds. Start from each locked distilled actor with empty online optimizer. 32 complete games/update, sampled categorical policy all nonsingletons, independent native/policy/update streams. Original rank utility (4.5-rank+2.1*first)/4; per-trajectory lambda one inside a round, .80 on crossings, terminal-only actual utility, categorical rank critic. Clipped PPO .15, fixed per-root factor 150, critic .20 entropy .002, AdamW .00018 wd .0002, clip grad 1. Up to two shuffled passes, each unique decision once/pass, batch <=256, skip second pass if measured pre-to-post KL>.025. Endpoints 64,192,384. Restorable at update boundaries. No terminal discount or intermediate reward.",
        decision="Evaluate distilled start and every milestone greedily on the same 192 development roots with both original and warm economic controls. Stop for severe degradation only if both seeds lose at least .50 ranks to initialization with no own-parent gain at both 64 and 192. Otherwise run through 384. First milestone where both beat own initial, own economic and both originals, mean own-parent gain >=.10 with >=1 actual first and >=16 autonomous paid-and-operated games each becomes locked for a new 256-origin replication. No early promotion from losses, imitation agreement or training wins. Subsequent 40-source, formal quality, causal operating and single sealed-source gates preserved."))
    if mode=="register":return
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),p.replay.recover.deferred_opponent_discover():
        engine,bank,cat,_,ref=r.train.field.inputs();raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        field=mix.fields(bank,raw)[0][0]
        store.freeze(OUT/"online/inputs.json",dict(bank=ref["replay_banks"]["warmstart"],native=engine.build_info()["source_hash"],
                                        student=mix.read(OUT/"student-lock.json"),filter=p.FILTER))
        if not (OUT/"online/engineering.json").exists():
            proof={}
            for s in KEYS:
                model,opt=restore(cat,s,0);key=KEYS[s]-64
                rows,cost,data=play(engine,field,model,key,4,True,s)
                replayed,_,_=play(engine,field,model,key,4,True,s)
                if rows!=replayed:raise ValueError("Cannot reproduce sampled full native trajectories")
                before=model.global_head.weight.detach().clone()
                stats=update(model,opt,data,key,4);moved=float((model.global_head.weight.detach()-before).abs().sum())
                if moved<=0:raise ValueError("Compact actor received no gradient")
                proof[s]=dict(cost=cost,preupdate=stats["preupdate_max"],full_trajectory_equal=True,actor_change=moved)
            store.freeze(OUT/"online/engineering.json",proof)
        if not (OUT/"online/screen-000.json").exists():screen(engine,field,cat,0)
        for i in range(1,CHECK[-1]+1):
            for s in KEYS:
                if paused():return
                dest=OUT/str(s)/f"online-{i:03d}.json"
                if dest.exists():continue
                started=time.monotonic();key=KEYS[s]+128*i;model,opt=restore(cat,s,i-1)
                rows,cost,data=play(engine,field,model,key,32,True,s)
                metrics=update(model,opt,data,key,32)
                path=RUN/str(s)/f"online-{i:03d}.pt"
                store.durable(path,lambda fd:torch.save(dict(i=i,s=s,next_key=key+128,model=model.state_dict(),optimizer=opt.state_dict()),fd))
                tape=c.gzip_write(dest.with_suffix(".json.gz"),rows)
                store.freeze(dest,dict(i=i,key=key,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),tape=tape,
                           cost=cost,seconds=time.monotonic()-started,absolute=mix.dev.score(rows),**metrics))
                print(s,i,metrics["decisions"],cost,flush=True)
            if i in CHECK:
                file=OUT/"online"/f"screen-{i:03d}.json"
                if not file.exists():screen(engine,field,cat,i)
                if paused():return
                result=mix.read(file)
                reason=("new_normal_replication" if result["qualifies"] else
                        "sustained_decline" if i==192 and result["severe_decline_both"] and
                        mix.read(OUT/"online/screen-064.json")["severe_decline_both"] else
                        "fixed_endpoint" if i==CHECK[-1] else None)
                if reason:
                    store.freeze(OUT/"online/closed.json",dict(reason=reason,i=i,screen=r.train.sha(file),
                        endpoints={s:mix.read(OUT/str(s)/f"online-{i:03d}.json")["checkpoint"] for s in KEYS}))
                    return


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("register","train"))
    main(cli.parse_args().mode)
