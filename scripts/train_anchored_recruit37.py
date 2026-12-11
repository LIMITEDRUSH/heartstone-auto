"""Fine-tune the entire donor network on complete seven-opponent normal games with a legal-action KL anchor."""
from dataclasses import asdict, replace
from pathlib import Path
import time
from unittest.mock import patch

import train_full_board37 as donor

mix,np,torch,c,dev,train,store=donor.mix,donor.np,donor.torch,donor.c,donor.dev,donor.train,donor.store
OUT=mix.research.OUT/"anchored-recruit-v1"
RUN=mix.research.RUN.parent/"anchored-recruit-v1"
BASE={19001:1_121_000_000,29003:1_131_000_000}
CHECK=(100_000,400_000,1_200_000)
REWARD=(1.60,.72,.43,.14,-.14,-.43,-.72,-1.)
TEMPERATURE=.5
PROTOCOL=OUT/"training-protocol.json"


class Composed(torch.nn.Module):
    def __init__(self,backbone,prior,weights):
        super().__init__()
        self.backbone=backbone
        self.prior=prior
        self.weights=np.asarray(weights)
        self.cfg=backbone.cfg

    def forward(self,feats,cards,mask,combat=False):
        logits,value,place=self.backbone(feats,cards,mask,combat= combat)
        legal=mask.detach().cpu().numpy()
        zero=np.where(legal,np.float32(0),np.float32(-np.inf))
        # The fixed card/scarcity scorer depends on the public observation and
        # legal support. Gradients flow through every trainable backbone logit.
        offset=self.prior.project(feats.detach().float().cpu().numpy(),cards.detach().cpu().numpy(),zero,
                                  np.broadcast_to(self.weights,(len(feats),len(self.weights))))
        offset=np.where(legal,offset,np.float32(0))
        return (logits+torch.from_numpy(offset).to(logits.device))/TEMPERATURE,value,place


def config(s):
    return replace(mix.research.configuration(s),lr=.000012,lr_final=.000012,
                   gamma=1.,lam=.995,epochs=1,minibatch=2500,micro_batch=250,ent_coef=.002)


def update(net,anchor,opt,cfg,pools,key,it,quota):
    train.old.stage1.set_seed(key)
    net.eval()
    idx=0 if it%2 else 1+(it//2-1)%6
    trajectories,cohorts=[],[]
    count=0
    while count<quota:
        start=key+len(cohorts)*64
        if start>=key+10000:
            raise ValueError("Exceeded the reserved cold-start namespace")
        # Store the same float32 public fields used at action selection. In this
        # cooler composite policy float16 rounding measurably changed likelihoods.
        with patch.object(train.ppo,"store_features",lambda f: np.array(f,dtype=np.float32,copy=True)):
            episodes,receipt=mix.cohort(net,cfg,7,pools[idx],start)
        for steps,rank in episodes:
            # cohort() verifies the original native terminal utility first.
            last=list(steps[-1])
            last[6]=REWARD[rank-1]/1.60
            adjusted=[*steps[:-1],tuple(last)]
            trajectories.append((adjusted,rank))
            count+=len(steps)
        cohorts.append(receipt)
    data=train.ppo.build_batch(trajectories,cfg.gamma,cfg.lam)
    ranks=[rank for _,rank in trajectories]
    del trajectories
    ix=np.random.default_rng(key).choice(count,quota,replace=False)
    batch={k:v[ix] for k,v in data.items()}
    del data
    if batch["feats"].dtype!=np.float32 or not batch["train_pi"].all() or not batch["mask"][np.arange(quota),batch["act"]].all():
        raise ValueError("Non-autonomous or illegal training action")
    # Re-evaluate the exact stored public inputs before touching any weights.
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
        ix=np.arange(min(128,quota))
        f=torch.from_numpy(batch["feats"][ix]).float().cuda()
        ids=torch.from_numpy(batch["cards"][ix]).cuda()
        mask=torch.from_numpy(batch["mask"][ix]).cuda()
        scores=net(f,ids,mask)[0]
        logp=torch.log_softmax(scores,1)[torch.arange(len(ix),device="cuda"),torch.from_numpy(batch["act"][ix]).cuda()]
        err=np.abs(logp.cpu().numpy()-batch["logp"][ix])
    if not np.isfinite(err).all() or err.mean()>.03 or np.quantile(err,.99)>.20:
        raise ValueError(f"Stored and sampled log probabilities diverged: mean {err.mean()}, p99 {np.quantile(err,.99)}")
    orders=[]
    randperm=torch.randperm
    def order(*args,**kwargs):
        x=randperm(*args,**kwargs)
        orders.append(x.cpu().numpy())
        return x
    net.train()
    coef=.10 if it<=100 else .03
    with patch.object(torch,"randperm",order):
        metrics=train.ppo.ppo_update(net,opt,batch,cfg,torch.device("cuda"),anchor=anchor,anchor_coef=coef)
    used=int(metrics["updates"])*cfg.minibatch
    if len(orders)!=1 or not 0<used<=quota or metrics["skipped"] or not np.isfinite(list(metrics.values())).all():
        raise ValueError("Incomplete anchored PPO optimization")
    take=orders[0][:used]
    act,f=batch["act"][take],batch["feats"][take]
    return dict(effective=used,cohorts=cohorts,field=idx,raw_ranks=np.bincount(ranks,minlength=9)[1:].tolist(),
                paid=int(((act==3)&(f[:,11]>0)).sum()),free=int(((act==3)&(f[:,11]==0)).sum()),
                tier3_plus=int((f[:,10]>=.49).sum()),six_or_fewer=int((f[:,3]<=.751).sum()),
                natural_first_place_decisions=int((batch["place"][take]==0).sum()),ppo=metrics,anchor_coef=coef,
                preupdate_abs_logp_mean=float(err.mean()),preupdate_abs_logp_p99=float(np.quantile(err,.99)))


def evaluate(engine,bank,net,s,used):
    dest=OUT/"dev"/f"{used}-{s}"
    if (dest/"metrics.json").exists():
        return True
    rows=[]
    for key in mix.DEV_BLOCKS:
        if (mix.research.RUN/"pause.requested").exists():
            return False
        f=dest/f"{key}.json.gz"
        if not f.exists():
            _,_,rr=mix.games.rollout(engine,bank,net,key,32,trace=True)
            c.gzip_write(f,rr)
        rows.extend(c.read_gz(f))
    stats=dev.score(rows)
    stats["vs_parent"]={}
    for label,d in [(f"parent-{j}",mix.OUT/"dev"/f"parent-{j}") for j in BASE]+[("donor",donor.INITIAL)]:
        control=sum((c.read_gz(d/f"{k}.json.gz") for k in mix.DEV_BLOCKS),[])
        if [r["native_seed"] for r in rows]!=[r["native_seed"] for r in control]:
            raise ValueError("Different normal opening sources")
        delta=np.array([b["placement"]-a["placement"] for a,b in zip(rows,control,strict=True)])
        ci=np.quantile(np.random.default_rng(11213333).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
        stats["vs_parent"][label]=dict(gain=float(delta.mean()),fixed_bank_95=ci.tolist())
    store.freeze(dest/"metrics.json",stats)
    print(s,used,"normal starts",stats["rank"],"first",stats["first"],"paid",stats["paid_games"],flush=True)
    return True


def main(smoke=False):
    OUT.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN),mix.research.run_lock(store.PARENT/"supervisor"):
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.55)
        engine,bank,catalog,parents,ref=train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        prior=donor.war.Composition(catalog,raw)
        pools,groups=mix.fields(bank,raw)
        head=mix.read(donor.HEAD)
        train.old.expect_sha(Path(head["path"]),head["sha256"])
        weights=mix.read(donor.ANCHOR)["weights"]
        make=lambda:Composed(c.load_policy(head["path"],"cuda"),prior,weights)
        anchor=make().eval().requires_grad_(False)
        configs={s:config(s) for s in BASE}
        store.freeze(PROTOCOL,dict(native_seeds=BASE,head=head,composition=train.sha(donor.ANCHOR),
             rollout_storage="full original float32 learner features; new before formal training after measured same-cohort likelihood mismatch",
             earlier_engineering_protocol=train.sha(OUT/"protocol.json"),
             temperature=TEMPERATURE,official_reward=REWARD,utility_scale=1.60,configs={s:asdict(v) for s,v in configs.items()},
             native=engine.build_info()["source_hash"],bank=ref["replay_banks"]["warmstart"],groups=groups,
             original_parents={s:h for s,(_,h) in parents.items()},checkpoints=CHECK,
             code={p.name:train.sha(p) for p in [Path(__file__),Path(donor.war.__file__),Path(mix.__file__),Path(train.ppo.__file__),Path(mix.games.__file__)]},
             architecture="full trainable 37.2 neural backbone plus the frozen public learned composition offsets; train/eval use same combined logits divided by .5, raw rank independently observed",
             optimization="complete stochastic on-policy normal games, seven full-strength recorded opponents; KL to frozen combined starting policy .10 for 100 updates, then .03. Both branches start at the measured 29003 donor, independent native/action/optimizer RNG and checkpoints.",
             evaluation="192 matched training-source normal starts compared to both original parents and shared donor; both paid and improve vs own parents, mean >=.10 for 40-source development; raw rank and first/top4/eighth reported regardless of shaped utility"))
        identity=train.sha(PROTOCOL)
        if smoke:
            key=mix.DEV_BLOCKS[0]
            _,_,rows=mix.games.rollout(engine,bank,anchor,key,32,trace=True)
            old=c.read_gz(donor.INITIAL/f"{key}.json.gz")
            if any((a["native_seed"],a["actions"],a["placement"])!=(b["native_seed"],b["actions"],b["placement"]) for a,b in zip(rows,old,strict=True)):
                raise ValueError("Combined-network donor failed exact ordinary action parity")
            net=make()
            cfg=configs[19001]
            opt=train.old.adamw(net,cfg)
            row=update(net,anchor,opt,cfg,pools,1_152_000_000,1,cfg.minibatch)
            changed=[name for (name,a),(other,b) in zip(net.named_parameters(),anchor.named_parameters(),strict=True)
                     if name==other and not torch.equal(a,b)]
            if not any(".trunk." in k for k in changed) or not any(".h_type." in k for k in changed):
                raise ValueError("Full transformer and action-type parameters did not update")
            store.freeze(OUT/"float32-smoke.json",dict(donor_parity_games=32,changed_trainable_tensors=len(changed),update=row))
            print("Cold greedy parity and full-network PPO verified",row["effective"],len(changed),flush=True)
            return
        branches={}
        for s,cfg in configs.items():
            net=make()
            opt=train.old.adamw(net,cfg)
            path=RUN/str(s)/"progress.json"
            saved=mix.read(path) if path.exists() else dict(used=0,iteration=0)
            if saved["used"]:
                if saved["identity"]!=identity:
                    raise ValueError("Changed full-network PPO contract")
                train.old.expect_sha(Path(saved["resume"]),saved["sha256"])
                blob=torch.load(saved["resume"],map_location="cpu",weights_only=True,mmap=True)
                if (blob["used"],blob["iteration"])!=(saved["used"],saved["iteration"]):
                    raise ValueError("Anchored PPO recovery counters differ")
                net.backbone.load_state_dict(blob["model"])
                opt.load_state_dict(blob["optimizer"])
            branches[s]=(net,opt,saved)
        while not (mix.research.RUN/"pause.requested").exists() and not (OUT/"retired.json").exists():
            for s,(net,opt,saved) in branches.items():
                if saved["used"] in CHECK and not evaluate(engine,bank,net.eval(),s,saved["used"]):
                    return
            remaining=[s for s in BASE if branches[s][2]["used"]<CHECK[-1]]
            if not remaining:
                store.freeze(OUT/"completed.json",dict(totals={s:branches[s][2]["used"] for s in BASE}))
                return
            s=min(remaining,key=lambda s:branches[s][2]["used"])
            net,opt,saved=branches[s]
            i=saved["iteration"]+1
            key=BASE[s]+(i-1)*10000
            quota=min(train.QUOTA,next(v for v in CHECK if v>saved["used"])-saved["used"])
            tic=time.monotonic()
            row=update(net,anchor,opt,configs[s],pools,key,i,quota)
            used=saved["used"]+row["effective"]
            ck=RUN/str(s)/f"resume-{i%2}.pt"
            store.durable(ck,lambda f:torch.save(dict(model=net.backbone.state_dict(),optimizer=opt.state_dict(),used=used,iteration=i),f))
            if used in CHECK:
                policy=RUN/str(s)/f"policy-{used}.pt"
                store.durable(policy,lambda f:torch.save(train.old.stage1.policy_blob(net.backbone,train.START+50000+used),f))
                store.freeze(OUT/f"weight-{s}-{used}.json",dict(path=str(policy),sha256=train.sha(policy),
                    required_composition_sha=train.sha(donor.ANCHOR),temperature=TEMPERATURE,starting_policy="29003 donor"))
            row.update(seed=s,iteration=i,total=used,key=key,seconds=time.monotonic()-tic)
            store.save_json(OUT/str(s)/f"update-{i:05d}.json",row)
            saved.update(used=used,iteration=i,next_key=key+10000,identity=identity,resume=str(ck),sha256=train.sha(ck))
            store.save_json(RUN/str(s)/"progress.json",saved)
            print(s,used,"PPO decisions, paid",row["paid"],"first-place rollout count",row["raw_ranks"][0],flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args().smoke)
