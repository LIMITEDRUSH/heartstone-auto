"""On-policy PPO on complete eight-seat games with matched present-only and round-history actors."""
import argparse
from pathlib import Path
from unittest.mock import patch

import native_round_memory37 as mem

d, r, mix, c, np, torch, L, store = mem.d, mem.d.r, mem.d.mix, mem.d.c, mem.np, mem.torch, mem.L, mem.d.store
OUT = mix.research.OUT/"round-memory-ppo-v1"
RUN = mix.research.RUN.parent/OUT.name
KEYS = {19001:201_417_000,29003:204_417_000}
ROLES = ("current","recurrent")
CHECK = (32,96)
QUOTA, BATCH, N = 8192,512,32


class Controller:
    def __init__(self,expert,model,n,key,train=False,inspector=None):
        self.expert,self.model,self.training,self.inspector=expert,model,train,inspector
        self.memory=mem.Memory(n)
        self.rng=[np.random.default_rng(np.random.SeedSequence([key,i,3711])) for i in range(n)]
        self.steps=np.zeros(n,int)
        self.changed=np.zeros(n,int)
        self.start=[{} for _ in range(n)]
        self.saved=[]
        self.checked=0
        self.coverage={}

    def __call__(self,f,ids,logits,lanes):
        base=self.expert(f,ids,logits,lanes)
        hist=self.memory.before(f,lanes)
        turn=np.rint(20*f[:,0]).astype(int)
        b=f[:,slice(*L.F["board"])].reshape(len(f),L.N_BOARD,L.MINION_F)
        body=np.rint(10*b[:,:,1:3].sum((1,2)))
        life=np.rint(40*f[:,5]+20*f[:,6])
        for j,lane in enumerate(lanes):
            self.start[lane].setdefault(turn[j],(body[j],life[j]))
            if self.inspector is not None and lane < 3 and (self.steps[lane]%13 == 0 or self.memory.counts[lane,0] == 0):
                game=c.orjson.loads(self.inspector().save(int(lane)))["game"]
                pl=game["players"][0]
                if (game["cfg"]["turn_action_caps"] != [50] or pl["uncapped"] or
                    pl["actions_this_turn"] != self.memory.counts[lane,0]):
                    raise ValueError(f"Public count mismatch T{turn[j]}, expected {pl['actions_this_turn']}, inferred {self.memory.counts[lane,0]}")
                self.checked+=1
        active=np.flatnonzero((f[:,1] == 0)&(np.isfinite(base).sum(1) > 1))
        out=base.copy()
        if len(active):
            ff,ii=d.public(f[active],ids[active])
            h=hist[active]
            with torch.inference_mode():
                correction,vr,_,_=self.model(torch.from_numpy(ff).cuda(),torch.from_numpy(ii).cuda(),torch.from_numpy(h).cuda())
                ref=torch.from_numpy(base[active].astype(np.float32)).cuda()
                score=(ref+correction)/.5
                value=(vr.softmax(1)@self.model.utility).cpu().numpy()
                z=score.cpu().numpy()
            if self.training:
                trajectory=z+np.stack([self.rng[i].gumbel(size=L.N_ACTIONS) for i in lanes[active]])
                act=trajectory.argmax(1)
                lp=score.log_softmax(1).cpu().numpy()[np.arange(len(act)),act]
                self.saved.append(dict(f=ff,cards=ii,history=h,ref=base[active].astype(np.float32),action=act,lp=lp,value=value,
                    lane=lanes[active].copy(),turn=turn[active],step=self.steps[lanes[active]].copy(),body=body[active],life=life[active],
                    remaining=np.maximum(0,50-self.memory.counts[lanes[active],0]).copy()))
                out[active]=trajectory
            else:
                out[active]=z
            self.changed[lanes[active]]+=(out[active].argmax(1)!=base[active].argmax(1))
        self.memory.record(f,out.argmax(1),lanes)
        self.steps[lanes]+=1
        return out

    def finish(self,rows):
        data={k:np.concatenate([v[k] for v in self.saved]) for k in self.saved[0]}
        size=len(data["lane"])
        for k in ("adv","ret","rank","weight","next_body","next_life","next_present"):
            data[k]=np.zeros(size,np.float32)
        utility=self.model.utility.detach().cpu().numpy()
        for lane,game in enumerate(rows):
            where=np.flatnonzero(data["lane"]==lane)
            if not len(where) or self.steps[lane]!=len(game["actions"]) or not game["sources"]:
                raise ValueError("Incomplete on-policy game or missing sources")
            if not np.array_equal(np.asarray(game["actions"])[data["step"][where]],data["action"][where]):
                raise ValueError("Sampled action and accepted native tape disagree")
            rank=game["placement"]-1
            turns=data["turn"][where]
            counts=np.bincount(turns)
            data["weight"][where]=1/(np.count_nonzero(counts)*counts[turns])
            data["rank"][where]=rank
            following=0.
            future=0.
            for j in where[::-1]:
                reward=float(utility[rank]) if j==where[-1] else 0.
                delta=reward+future-data["value"][j]
                following=delta+.995*following
                data["adv"][j]=following
                data["ret"][j]=following+data["value"][j]
                future=data["value"][j]
                nxt=self.start[lane].get(data["turn"][j]+1)
                if nxt is not None:
                    data["next_body"][j]=np.clip(np.arcsinh((nxt[0]-data["body"][j])/60),-3,3)
                    data["next_life"][j]=np.clip((nxt[1]-data["life"][j])/12,-3,3)
                    data["next_present"][j]=1
        return data


def solve(model,opt,part,ix):
    arrays={k:torch.from_numpy(part[k][ix]).cuda() for k in ("f","cards","history","ref","action","lp","adv","ret","rank","weight","next_body","next_life","next_present")}
    a=arrays
    correction,rank,aux,effect=model(a["f"],a["cards"],a["history"])
    ref=a["ref"]/.5
    logits=ref+correction/.5
    lp=logits.log_softmax(1)
    lp0=ref.log_softmax(1)
    idx=torch.arange(len(ix),device="cuda")
    chosen=lp[idx,a["action"]]
    w=a["weight"]/a["weight"].sum()
    ratio=torch.exp((chosen-a["lp"]).clamp(-12,12))
    pi=-torch.minimum(ratio*a["adv"],ratio.clamp(.85,1.15)*a["adv"])
    value=rank.softmax(1)@model.utility
    vf=(value-a["ret"]).square()
    ce=mem.nn.functional.cross_entropy(rank,a["rank"].long(),reduction="none")
    legal=torch.isfinite(ref)
    safe=lp.masked_fill(~legal,0.)
    divergence=(lp.exp()*(safe-lp0.masked_fill(~legal,0.))).sum(1)
    entropy=-(lp.exp()*safe).sum(1)
    observed=a["next_present"]
    future=(aux[:,0]+effect[idx,a["action"]]-a["next_body"]).square()+(aux[:,1]-a["next_life"]).square()
    aux_loss=observed*future+mem.nn.functional.binary_cross_entropy_with_logits(aux[:,2],observed,reduction="none")
    total=(w*(pi+.35*vf+.18*ce+.08*aux_loss+.025*divergence-.001*entropy)).sum()
    err=(chosen-a["lp"]).abs().max().detach().item()
    if opt is not None:
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        if not np.isfinite(norm):
            raise ValueError("Nonfinite recurrent PPO gradient")
        opt.step()
    return [float((w*m).sum().detach()) for m in (pi,vf,ce,aux_loss,divergence,entropy)]+[err]


def update(engine,field,fixed,expert,model,opt,key,quota,inspector=None):
    chunks,receipts=[],[]
    n=0
    model.eval()
    while n<quota:
        start=key+64*len(receipts)
        pol=Controller(expert,model,N,start,True,inspector)
        *_,rows=mix.games.rollout(engine,field[0],fixed,start,N,pol,trace=True,source_order=field[1])
        data=pol.finish(rows)
        receipts.append(dict(key=start,checked_counter=pol.checked,eligible_decisions=len(data["action"]),
            ranks=[v["placement"] for v in rows],native=[v["native_seed"] for v in rows],
            sources=sorted({u[2] for v in rows for u in v["sources"]})))
        chunks.append(data)
        n+=len(data["action"])
    all_data={k:np.concatenate([p[k] for p in chunks]) for k in chunks[0]}
    rng=np.random.default_rng(key)
    take=rng.choice(n,quota,replace=False)
    w=all_data["weight"][take]
    mu=np.average(all_data["adv"][take],weights=w)
    sd=np.sqrt(np.average((all_data["adv"][take]-mu)**2,weights=w))
    all_data["adv"]=(all_data["adv"]-mu)/max(1.e-6,sd)
    pre=solve(model,None,all_data,take[:min(BATCH,quota)])[-1]
    if pre > .001:
        raise ValueError(f"Recurrent log probability differs before learning: {pre}")
    model.train()
    logs=[]
    for minibatch in take.reshape(-1,BATCH):
        logs.append(solve(model,opt,all_data,minibatch))
    a=all_data["action"][take]
    f=all_data["f"][take]
    return dict(eligible=n,effective=quota,cohorts=receipts,paid=int(((a==L.A_UPGRADE)&(f[:,11]>0)).sum()),
        free=int(((a==L.A_UPGRADE)&(f[:,11]==0)).sum()), tier3=int((f[:,10]>=.49).sum()),
        budget_remaining_0_to_5=int((all_data["remaining"][take]<=5).sum()), near_budget_paid=int(((a==L.A_UPGRADE)&(f[:,11]>0)&(all_data["remaining"][take]<=5)).sum()),
        with_prior_turns=int((all_data["history"][take,:-1,0].sum(1)>0).sum()),
        preupdate_logp_max=pre,mean_losses_pi_v_rank_aux_kl_entropy=np.mean(logs,axis=0)[:6].tolist())


def agent(cat,s,role):
    torch.manual_seed(s)
    model=mem.Actor(cat,role=="recurrent").cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00024,weight_decay=.0005)
    return model,opt


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,cat,parents,ref=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields,groups=mix.fields(bank,raw)
        head=mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json",dict(code={p.name:r.train.sha(p) for p in (Path(__file__),Path(mem.__file__),Path(mem.original.__file__),Path(mix.games.__file__))},
            keys=KEYS, checkpoints=CHECK,quota=QUOTA,batch=BATCH,roles=ROLES,source_groups=groups,native=engine.build_info()["source_hash"],
            bank=ref["replay_banks"]["warmstart"],head=head,economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            parents={s:v[1] for s,v in parents.items()},
            hypothesis="Earlier fixed whole-action return learners switched few actual targets and reduced placement by .031 vs MC in both seeds when bootstrapping. Those are offline one-step residual models. Here learn an online recurrent recruit actor and categorical critic from new autonomous complete-game trajectories. Retain gradients through four earlier recruitment turns and the partial current round; use next-round realized board/life outcomes as auxiliary targets for the shared actor features and the accepted action. Cold-start training and deployment use the same incremental public memory. The control uses the same current features, parameter count, native seed schedule and auxiliary losses with the four previous summaries masked. This is not the human action-prediction GRU or the two-permanent-field ablation.",
            observer="Public current own features and ordinary Gen24 economic policy, no opponent-private, sampling key, future or trainer outcomes in action selection. For each of the four previous recruit turns summarize last observed owner board/health/gold/tier and counts of actually accepted actions. Both arms get identical observable within-turn counts including remaining training action budget (50 normal cap). Zero prior-turn hidden at game start. Verify cold counts against native owner at sampled positions and every sampled lane turn boundary in engineering. No hot-start evaluation or game-rule change.",
            ppo="Factual complete normal 8-seat games. Gen24 anchor per seed, stochastic sampling at .5, greedy deployment, zero residual exactly initial. Flat native legal support untouched. Train all actual multi-legal recruiting decisions, excluding hero choice and singleton constraints, gamma=1 lambda=.995 on these decision steps. Terminal U=(4.5-rank+2.1*first)/4 (equivalent ordering of rank/first utility); raw ranks retained. Full episode/turn equal weights before uniform 8192-decision subsample; one shuffled PPO epoch batch512, clip .15, AdamW .00024 wd .0005, global gradient clip1. Coefficients pi 1, lambda-return value .35, terminal rank cross entropy .18, auxiliary .08, KL to unchanged behavior .025, entropy .001. Next-turn reached and conditional life/growth losses do not alter environment rewards. RNG per update/seed/cold cohort and independent lane draws. Both arms given same seed-local random streams.",
            learning="Each model commits optimizer/model plus next native keys at each complete update. Fixed schedules at 32 and 96 updates (262144 and 786432 optimized actions per arm). No checkpoint picked by held results. At 32, retire only if both seeds of BOTH arms fall >=.20 mean places below their real economic start AND show no positive own-parent rank gain. Otherwise continue to fixed 96 in that arm-matched comparison. At 96 require a two-seed role to beat both own Gen24 and own 6M, mean vs own 6M >=.10, actual autonomous paid and follow-up operation. RECURRENT must also beat current-only in both seeds. Fresh training-library 256-root mandatory before 40-source development. Formal 39-source standards and calibration gates unchanged."))
        if mode=="register":
            return
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.31)
        experts=d.controls.experts(cat,raw)
        r.train.old.expect_sha(Path(head["path"]),head["sha256"])
        fixed=c.load_policy(head["path"],"cuda")
        if mode=="smoke":
            examples={}
            same={}
            for role in ROLES:
                model,opt=agent(cat,19001,role)
                probe=Controller(experts[19001],model,N,mix.DEV_BLOCKS[0])
                *_,rows=mix.games.rollout(engine,fields[0][0],fixed,mix.DEV_BLOCKS[0],N,probe,trace=True,source_order=fields[0][1])
                old=c.read_gz(r.opening.OUT/"dev"/"24-19001"/f"{mix.DEV_BLOCKS[0]}.json.gz")
                if any((a["native_seed"],a["actions"],a["placement"]) != (b["native_seed"],b["actions"],b["placement"])
                       for a,b in zip(rows,old,strict=True)):
                    raise ValueError("Initial greedy native policy differs from economic baseline")
                opened=[]
                real_env=mix.dev.exam.fnd.env_at
                def save_env(*a,**kw):
                    env=real_env(*a,**kw)
                    opened[:]=[env]
                    return env
                with patch.object(mix.dev.exam.fnd,"env_at",save_env):
                    examples[role]=update(engine,fields[0],fixed,experts[19001],model,opt,KEYS[19001]-14176,BATCH,lambda:opened[0])
                same[role]=examples[role]["cohorts"]
            if same["current"]!=same["recurrent"] or examples["recurrent"]["with_prior_turns"]<100:
                raise ValueError("Mismatched initial cohort or missing real historical context")
            store.freeze(OUT/"engineering.json",dict(protocol=r.train.sha(OUT/"protocol.json"),results=examples))
            return
        if mix.read(OUT/"engineering.json")["protocol"] != r.train.sha(OUT/"protocol.json"):
            raise ValueError("Stale PPO engineering record")
        for i in range(1,CHECK[-1]+1):
            for s in KEYS:
                for role in ROLES:
                    if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                        return
                    path=OUT/str(s)/role/f"update-{i:03d}.json"
                    if path.exists():
                        continue
                    model,opt=agent(cat,s,role)
                    if i>1:
                        checkpoint=mix.read(path.parent/f"update-{i-1:03d}.json")["checkpoint"]
                        src=Path(checkpoint["path"])
                        r.train.old.expect_sha(src,checkpoint["sha256"])
                        state=torch.load(src,map_location="cuda",weights_only=True)
                        model.load_state_dict(state["model"])
                        opt.load_state_dict(state["optimizer"])
                    key=KEYS[s]+10000*i
                    field=0 if i%2 else 1+((i//2-1)%6)
                    metrics=update(engine,fields[field],fixed,experts[s],model,opt,key,QUOTA)
                    snap=RUN/str(s)/role/f"update-{i:03d}.pt"
                    store.durable(snap,lambda fd:torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),
                        i=i,s=s,role=role,next_key=key+10000),fd))
                    store.freeze(path,dict(i=i,s=s,role=role,field=field,training_key=key,next_key=key+10000,
                        total=i*QUOTA,checkpoint=dict(path=str(snap),sha256=r.train.sha(snap)),**metrics))
                    print(s,role,i,"effective",QUOTA,"paid",metrics["paid"],flush=True)
            if i in CHECK:
                endpoint=OUT/f"lock-{i:03d}.json"
                store.freeze(endpoint,{f"{s}-{role}":mix.read(OUT/str(s)/role/f"update-{i:03d}.json")["checkpoint"] for s in KEYS for role in ROLES})
                if not (OUT/f"screen-{i:03d}.json").exists():
                    return
        store.freeze(OUT/"trained.json",dict(updates_per_arm=CHECK[-1],effective_total=4*CHECK[-1]*QUOTA))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","smoke","train"))
    main(parser.parse_args().mode)
