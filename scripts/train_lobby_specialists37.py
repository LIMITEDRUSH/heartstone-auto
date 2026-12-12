"""Train complete midgame native actors with public lobby-type versus independent-coin episode routing."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path
import time
from unittest.mock import patch

import collect_midgame_stopping37 as mid

exam,base,order,fit,c,store,r,mix=mid.exam,mid.base,mid.order,mid.fit,mid.c,mid.store,mid.r,mid.mix
np,torch,L=mid.np,mid.torch,mid.L
OUT, RUN=fit.OUT.parent/"lobby-specialists-v1",fit.RUN.parent/"lobby-specialists-v1"
KEYS={19001:1319735037,29003:1329735037}
ROLES=("tribe","coin")
END=512
DRAWS=2048
DRAGON=L.F["global"][1]-11+2
INPUTS=OUT/"training-inputs.json"


def register():
    store.freeze(INPUTS,dict(design=r.train.sha(OUT/"protocol.json"),code=r.train.sha(Path(__file__)),
        preflight="Explicitly re-enable gradients on the two copied inference-only actors. The warm network stays frozen.",
        original_preflight=r.train.sha(OUT/"inputs.json"),
        heads=mix.read(fit.OUT/"locked.json"), clones={s:mix.read(fit.offline.receipt(s,"bc",fit.offline.ACTOR))["checkpoint"] for s in KEYS},
        native=order.study.repair.NEW,bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),
        warm_code=r.train.sha(Path(exam.__file__)), trajectory=r.train.sha(Path(base.__file__)),
        domain_results=r.train.sha(OUT.parent/"reverse-recruit-v1/lobby-types/results.json")))


def context(features):
    return torch.stack((torch.ones_like(features[:,0]),(20*features[:,0]).round()>=8,
                        (10*features[:,7]).round()>=3),1).float()


class Experts(torch.nn.Module):
    def __init__(self,initial):
        super().__init__()
        self.learners=torch.nn.ModuleList([deepcopy(initial),deepcopy(initial)]).requires_grad_(True)
        self.warm=initial.requires_grad_(False)
        self.group=None
        self.window=None

    def routed(self,fn,inputs):
        if not self.window.any():
            return fn(self.warm,*inputs)
        if self.group.all():
            adapted=fn(self.learners[1],*inputs)
        elif not self.group.any():
            adapted=fn(self.learners[0],*inputs)
        else:
            adapted=torch.where(self.group[:,None],fn(self.learners[1],*inputs),fn(self.learners[0],*inputs))
        if self.window.all():
            return adapted
        return torch.where(self.window[:,None],adapted,fn(self.warm,*inputs))

    def forward(self,*inputs):
        return self.routed(lambda actor,*args:actor(*args),inputs)

    def value(self,f):
        return self.routed(lambda actor,x:actor.value(x),(f,))


class Collector(exam.MenuPolicy):
    def __init__(self,model,head,role,key,training):
        super().__init__(model,head)
        self.role=role
        self.coins=np.random.default_rng([137007,key]).integers(2,size=32).astype(bool)
        self.tribes=[None]*32
        self.capture_training_history=training
        self.steps=[Counter() for _ in range(32)]
        self.extra=[]

    def forward(self,f,ids,mask,hero):
        dragon=f[:,DRAGON]>0
        lanes=np.asarray(self.slots)//8
        turn=(20*f[:,0]).round()
        window=(turn>=5)&(turn<=10)
        group=dragon if self.role=="tribe" else torch.from_numpy(self.coins[lanes])
        self.clone.group=group
        self.clone.window=window
        z=super().forward(f,ids,mask,hero)
        for j,h in enumerate(lanes):
            flag=bool(dragon[j])
            if self.tribes[h] is not None and flag!=self.tribes[h]: raise ValueError("Lobby tribe changed")
            self.tribes[h]=flag
            if window[j]: self.steps[h][int(group[j])]+=1
        if self.capture_training_history:
            # Exactly the accepted earlier actions on this same public menu. The frozen head is additive.
            previous=np.zeros((len(lanes),L.N_ACTIONS),np.uint8)
            for j,counts in enumerate(self.previous):
                for a,n in counts.items(): previous[j,a]=n
            self.extra.append((lanes,group.numpy().copy(),window.numpy().copy(),previous))
        return z

    def value(self,f):
        return self.clone.value(f)


def play(field,cat,model,head,role,key,s,training):
    ctl=Collector(model,head,role,key,training)
    with ExitStack() as stack:
        if not training:
            units=stack.enter_context(exam.assess.pay.track_deployments(cat))
            caps=stack.enter_context(exam.assess.assess.count_native_caps())
        stack.enter_context(patch.object(c,"observation",partial(ctl.bind,c.observation)))
        stack.enter_context(patch.object(c,"step",partial(ctl.advance,c.step)))
        rows,cost,batch=base.play(order.study.engine,field,ctl,key,32,training,s)
    for h,row in enumerate(rows):
        if ctl.tribes[h] is None: raise ValueError("Missing public lobby tribe")
        row.update(dragon=ctl.tribes[h],expert=int(ctl.tribes[h] if role=="tribe" else ctl.coins[h]),
                   controlled_actions=sum(ctl.steps[h].values()))
        if not training: row.update(acquisitions=list(units[h].values()),cap_closes=caps[h])
    if training:
        lanes,group,window,previous=[torch.from_numpy(np.concatenate(v)) for v in zip(*ctl.extra,strict=True)]
        if not torch.equal(lanes,batch["lane"]) or not torch.equal(window,(batch["turn"]>=5)&(batch["turn"]<=10)):
            raise ValueError("Expert assignment or previous-action history misaligned")
        batch.update(group=group,window=window,previous=previous)
    return rows,cost,batch


def step(model,head,opt,data,key):
    available=torch.where(data["window"])[0].numpy()
    rng=np.random.default_rng([key,137117])
    sample=rng.permutation(available)[:DRAWS]
    if len(sample)<DRAWS:
        if not len(sample): raise ValueError("No learned midgame decisions")
        sample=rng.permutation(np.r_[sample,rng.choice(sample,DRAWS-len(sample))])
    drawn=torch.from_numpy(sample)
    subset={k:v[drawn] for k,v in data.items()}
    def values(ix):
        f=subset["f"][ix]
        model.group=subset["group"][ix]
        model.window=subset["window"][ix]
        z=model(f,subset["ids"][ix],subset["mask"][ix],subset["hero"][ix])
        lp=head(z,subset["previous"][ix],context(f)).log_softmax(1)
        return lp,lp.gather(1,subset["action"][ix,None]).flatten()
    batches=torch.arange(DRAWS).split(256)
    with torch.no_grad():
        pre=max(float((values(ix)[1]-subset["lp"][ix]).abs().max()) for ix in batches)
    if pre>.001: raise ValueError(f"Midgame previous-action or policy likelihood mismatch: {pre}")
    adv=(subset["adv"]+base.UTILITY[subset["rank"]]-subset["v"])*.5
    gradients=[]
    for ix in batches:
        lp,selected=values(ix)
        ratio=(selected-subset["lp"][ix]).exp()
        pg=-torch.minimum(ratio*adv[ix],ratio.clamp(.85,1.15)*adv[ix]).mean()*len(available)/(32*150)
        value=torch.nn.functional.cross_entropy(model.value(subset["f"][ix]),subset["rank"][ix])
        entropy=-(lp.exp()*lp).sum(1).mean()
        loss=pg+.20*value-.002*entropy
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norms=[sum(float(p.grad.detach().square().sum()) for p in expert.parameters() if p.grad is not None)**.5
               for expert in model.learners]
        norm=torch.nn.utils.clip_grad_norm_(model.learners.parameters(),1.)
        if not torch.isfinite(norm): raise ValueError("Nonfinite specialist gradient")
        opt.step()
        gradients.append(norms)
    metrics={}
    for g in (0,1):
        v=subset["group"]==bool(g)
        metrics[str(g)]=dict(draws=int(v.sum()),paid=int((v&(subset["action"]==L.A_UPGRADE)&(subset["f"][:,11]>0)).sum()),
            first=int((v&(subset["rank"]==0)).sum()),peak_grad=max(n[g] for n in gradients))
    return dict(available=len(available),unique=len(np.unique(sample)),draws=DRAWS,by_expert=metrics,preupdate_error=pre)


def index(s,role,i):
    return OUT/str(s)/role/f"update-{i:03}.json"


def restore(cat,s,role,i):
    initial,head=mid.actors(cat,s)
    head.requires_grad_(False).eval()
    model=Experts(initial).eval()
    opt=torch.optim.AdamW(model.learners.parameters(),lr=.00012,weight_decay=.0002)
    if i:
        ref=mix.read(index(s,role,i))["checkpoint"]
        path=Path(ref["path"])
        fit.offline.checked(path,ref["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if (state["seed"],state["role"],state["i"],state["next_key"],state["inputs"])!=(
            s,role,i,KEYS[s]+128*(i+1),r.train.sha(INPUTS)):
            raise ValueError("Incorrect specialist resume point")
        model.learners.load_state_dict(state["experts"])
        opt.load_state_dict(state["optimizer"])
    return model,head,opt


def engineering(field,cat):
    for s in KEYS:
        path=OUT/str(s)/"engineering.json"
        if path.exists(): continue
        key=mid.prior.KEYS[0]
        ref=mix.read(mid.prior.OUT/"exact-inference"/str(s)/"natural"/f"{key}.json")
        source=Path(ref["path"])
        fit.offline.checked(source,ref["sha256"])
        baseline=c.read_gz(source)["rows"]
        proof={}
        for role in ROLES:
            if base.paused():return False
            model,head,opt=restore(cat,s,role,0)
            rows,cost,_=play(field,cat,model,head,role,key,s,False)
            for a,b in zip(baseline,rows,strict=True):
                if any(a[k]!=b[k] for k in ("native_seed","actions","upgrades","sources","acquisitions","placement","cap_closes")):
                    raise ValueError("Two identical specialists did not exactly reproduce the original normal strategy")
            before=[p.detach().clone() for p in model.warm.parameters()]
            test_key=KEYS[s]-128
            training,used,tape=play(field,cat,model,head,role,test_key,s,True)
            metrics=step(model,head,opt,tape,test_key)
            if min(v["peak_grad"] for v in metrics["by_expert"].values())<=0 or any(
                    not torch.equal(a,b) for a,b in zip(before,model.warm.parameters(),strict=True)):
                raise ValueError("Missing expert gradient or changed out-of-window model")
            proof[role]=dict(exact_origins=len(rows),cost=cost,training_fixture=used,discarded_update=metrics,
                             groups=dict(Counter(str(v["expert"]) for v in training)))
        store.freeze(path,dict(proof=proof,prior=ref["sha256"]))
    return True


def train():
    field,cat,_,_=order.study.inputs()
    if not engineering(field,cat):return
    models={}
    for i in range(1,END+1):
        for s in KEYS:
            key=KEYS[s]+128*i
            for role in ROLES:
                if base.paused(): return
                dest=index(s,role,i)
                if dest.exists():continue
                if (s,role) not in models: models[s,role]=restore(cat,s,role,i-1)
                model,head,opt=models[s,role]
                start=time.monotonic()
                rows,cost,data=play(field,cat,model,head,role,key,s,True)
                metrics=step(model,head,opt,data,key)
                del data
                file=RUN/str(s)/role/f"update-{i:03}.pt"
                store.durable(file,lambda fd:torch.save(dict(seed=s,role=role,i=i,next_key=key+128,
                    inputs=r.train.sha(INPUTS),experts=model.learners.state_dict(),optimizer=opt.state_dict()),fd))
                trace=file.with_suffix(".json.gz")
                sha=c.gzip_write(trace,rows)
                groups={}
                for flag in (False,True):
                    sub=[g for g in rows if g["dragon"]==flag]
                    if sub: groups["dragon" if flag else "other"]=mix.dev.score(sub)
                store.freeze(dest,dict(i=i,seed=s,role=role,key=key,metrics=metrics,normal=groups,cost=cost,
                    seconds=time.monotonic()-start,checkpoint=dict(path=str(file),sha256=r.train.sha(file)),
                    trajectory=dict(path=str(trace),sha256=sha)))
                print(i,s,role,metrics["available"],flush=True)
    store.freeze(OUT/"locked.json",{f"{s}/{role}":mix.read(index(s,role,END))["checkpoint"] for s in KEYS for role in ROLES})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","engineering","train"))
    mode=parser.parse_args().mode
    torch.set_num_threads(1)
    register()
    if mode!="register":
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            if mode=="engineering": engineering(*order.study.inputs()[:2])
            else: train()
