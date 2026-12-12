"""Pretrain a public recruit encoder on observed transactions, with a matched family-only control."""
import argparse
from pathlib import Path

import prepare_recruit_consequences37 as dataset
import train_goal_recruit37 as base

np,torch,nn,L,store,r=base.np,base.torch,base.nn,base.L,base.store,base.r
OUT,RUN=dataset.OUT,dataset.RUN
ROLES=("family","entity")
ENCODER=("card","unit","context")
EPOCHS,BATCH=6,256


class Probe(nn.Module):
    def __init__(self,catalog):
        super().__init__()
        self.encoder=base.GoalActor(catalog)
        self.head=nn.Sequential(nn.Linear(32*3+len(dataset.KINDS)+2,96),nn.SiLU(),nn.Linear(96,len(dataset.TARGETS)))

    def forward(self,f,ids,kind,src,dst,pos,role):
        enc=self.encoder;n=len(f);units=[];summaries=[]
        for zone in base.ZONES:
            a,b=L.C[zone];offset=L.C["board"][0]
            cards=ids[:,a-offset:b-offset].long()
            x=f[:,slice(*L.F[zone])].reshape(n,b-a,-1)
            mask=x[:,:,0:1]>0
            if zone=="board":x=nn.functional.pad(x,(L.ITEM_F-L.MINION_F,0))
            u=enc.unit(torch.cat((torch.asinh(x),enc.card(cards),enc.printed[cards]),-1))
            units.append(u)
            summaries.append((u*mask).sum(1)/mask.sum(1).clamp_min(1))
        ctx=enc.context(torch.cat((torch.asinh(f[:,:L.F["board"][0]]),*summaries),1))
        table=torch.cat(units,1)
        def selected(index):
            if role=="family":return torch.zeros_like(ctx)
            return table[torch.arange(n),index.clamp_min(0)]*(index>=0)[:,None]
        onehot=nn.functional.one_hot(kind,len(dataset.KINDS)).float()
        geometry=torch.stack((pos>=0,pos.clamp_min(0)/7),1)
        return self.head(torch.cat((ctx,selected(src),selected(dst),onehot,geometry),1))


def agent(catalog,seed):
    torch.manual_seed(seed)
    model=Probe(catalog)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001)
    return model,opt


def samples(seed,block):
    rec=dataset.read(OUT/str(seed)/f"data-{block:03d}.json")
    file=Path(rec["data"]);r.train.old.expect_sha(file,rec["sha256"])
    with np.load(file) as z:
        batch={k:torch.from_numpy(z[k]) for k in ("f","ids","kind","src","dst","pos","y")}
        roots=z["root"]
    return batch,roots


def forward(model,batch,ix,role):
    return model(*(batch[k][ix] for k in ("f","ids","kind","src","dst","pos")),role)


def errors(pred,target):
    square=(pred-target).square()
    return torch.stack([square[:,idx].mean(1) for idx in dataset.GROUPS],1)


def restore(cat,s,role,epoch):
    model,opt=agent(cat,s)
    if epoch:
        rec=dataset.read(OUT/str(s)/role/f"epoch-{epoch:02d}.json")
        path=Path(rec["checkpoint"]["path"]);r.train.old.expect_sha(path,rec["checkpoint"]["sha256"])
        blob=torch.load(path,map_location="cpu",weights_only=True)
        if (blob["s"],blob["role"],blob["epoch"])!=(s,role,epoch):raise ValueError("Invalid representation checkpoint")
        model.load_state_dict(blob["model"]);opt.load_state_dict(blob["optimizer"])
    return model,opt


def fit(cat,s,role,epoch,blocks):
    model,opt=restore(cat,s,role,epoch-1);model.train()
    rng=np.random.default_rng(np.random.SeedSequence([s,epoch,83201]))
    losses=[];draws=0
    for i in rng.permutation(blocks):
        if dataset.PAUSE.exists():return
        batch,_=samples(s,int(i))
        order=rng.permutation(len(batch["y"]))
        for start in range(0,len(order),BATCH):
            ix=order[start:start+BATCH]
            pred=forward(model,batch,ix,role)
            loss=errors(pred,batch["y"][ix]).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm) or not torch.isfinite(loss):raise ValueError("Nonfinite predictor update")
            opt.step();losses.append(float(loss.detach()));draws+=len(ix)
    dest=RUN/str(s)/role/f"epoch-{epoch:02d}.pt"
    store.durable(dest,lambda fd:torch.save(dict(s=s,epoch=epoch,role=role,model=model.state_dict(),
        optimizer=opt.state_dict()),fd))
    store.freeze(OUT/str(s)/role/f"epoch-{epoch:02d}.json",dict(epoch=epoch,seed=s,role=role,
        examples=draws,steps=len(losses),loss=float(np.mean(losses)),checkpoint=dict(path=str(dest),sha256=r.train.sha(dest))))
    print(s,role,epoch,draws,np.mean(losses),flush=True)


def export(cat,s,role):
    model,_=restore(cat,s,role,EPOCHS)
    dest=RUN/str(s)/role/"encoder.pt"
    # Export only the deployable encoder, without the action-conditioned predictor or any label.
    state={name:getattr(model.encoder,name).state_dict() for name in ENCODER}
    if not dest.exists():store.durable(dest,lambda fd:torch.save(state,fd))
    loaded=torch.load(dest,map_location="cpu",weights_only=True)
    if set(loaded)!=set(ENCODER) or any(not torch.equal(x,loaded[name][k]) for name in state for k,x in state[name].items()):
        raise ValueError("Public encoder export differs")
    return dict(path=str(dest),sha256=r.train.sha(dest))


def verify(cat,s):
    batch,_=samples(s,0);ix=np.arange(min(40,len(batch["y"])))
    model,_=agent(cat,s)
    # At deployment actors receive their own visible board/hand/shop and no selected-action label.
    with torch.inference_mode():
        z=model.encoder.corrections(batch["f"][ix],batch["ids"][ix])
        if z.abs().max()!=0:raise ValueError("Nonzero initial residual")
        actual=forward(model,batch,ix,"entity");blind=forward(model,batch,ix,"family")
        renamed=dict(batch,src=batch["src"].roll(1),dst=batch["dst"].roll(1))
        if not torch.equal(blind,forward(model,renamed,ix,"family")) or torch.equal(actual,forward(model,renamed,ix,"entity")):
            raise ValueError("Action-identity treatment missing or leaked to control")
    return dict(prefix_rows=len(ix),zero_correction=True,control_identity_invariant=True,
        training_families=np.unique(batch["kind"]).tolist())


def assess(cat,s,blocks):
    models={k:restore(cat,s,k,EPOCHS)[0].eval() for k in ROLES};values=[];roots=[];covered=set()
    with torch.inference_mode():
        for i in blocks:
            batch,root=samples(s,i)
            ids=np.unique(root)
            if set(ids.tolist())&covered:raise ValueError("Held original root duplicated across blocks")
            covered.update(ids.tolist());roots.extend(ids.tolist())
            per=[]
            for lo in range(0,len(root),BATCH):
                ix=np.arange(lo,min(lo+BATCH,len(root)));y=batch["y"][ix]
                preds=[torch.zeros_like(y),*[forward(m,batch,ix,k) for k,m in models.items()]]
                per.append(torch.stack([errors(v,y) for v in preds],1).numpy())
            arr=np.concatenate(per)
            values.extend(arr[root==g].mean(0) for g in ids)
    arr=np.array(values)
    all_errors=np.concatenate((arr,arr.mean(2,keepdims=True)),2)
    def reduction(m):return np.stack((1-m[2]/m[0],1-m[2]/m[1]))
    m=all_errors.mean(0);relative=reduction(m)
    rng=np.random.default_rng(743197+s);rep=[]
    for _ in range(4000):
        draw=rng.integers(len(arr),size=len(arr));rep.append(reduction(all_errors[draw].mean(0)))
    ci=np.quantile(rep,[.025,.975],axis=0)
    gate=bool(len(covered)>=256 and np.isfinite(ci).all() and relative[0,-1]>=.10 and relative[1,-1]>=.05
        and ci[0,0,-1]>0 and ci[0,1,-1]>0 and (relative[1,:4]>0).sum()>=2 and max(relative[1,[0,1,3]])>0)
    return dict(represented_roots=len(roots),mean_errors=m.tolist(),relative_reduction=relative.tolist(),interval=ci.tolist(),
        qualifies=gate)


def main(mode):
    OUT.mkdir(exist_ok=True)
    with base.mix.research.run_lock(OUT):
        if not (OUT/"data-protocol.json").exists():raise ValueError("Missing frozen source dataset")
        store.freeze(OUT/"training-protocol.json",dict(driver=r.train.sha(Path(__file__)),base_encoder=r.train.sha(Path(base.__file__)),
            data=r.train.sha(OUT/"data-protocol.json"),seeds=dataset.SEEDS,roles=ROLES,epochs=EPOCHS,batch_size=BATCH,
            method="Pretrain shared card identity, entity MLP and state context MLP of the public residual policy to predict nine measured native transaction consequences. Both seed-local arms see the same state, chosen action family, normalized placement position, examples, targets, optimizer, initial parameters and minibatches. ENTITY additionally indexes the actual pre-action source/target vectors. FAMILY sees zero vectors in those slots. Neither gets the post-state as an input. No demonstrated-action/upgrade labels or terminal utility in this stage.",
            objective="Four equally weighted groups (money/life/income, hand inventory, board stats, lasting resource buffs). Squared error on predetermined asinh-scaled residuals. AdamW .0008, wd .0001, gradient clip 1. Six complete epochs, fixed endpoint; 36 fitting and 12 held original blocks, both actual sibling histories stay together. Restore model/optimizer at complete epoch and counter-derived order. No validation-driven checkpoint selection.",
            gate="After locking every endpoint compare source-root-equal held error against zero extra consequences and matched FAMILY. Per seed >=256 represented held roots, >=10% total error reduction over zero and >=5% over FAMILY, both with positive root 95% lower bounds; improve >=2 of 4 groups over FAMILY, including >=1 of money/hand/lasting buffs. Only then test terminal RL initializing the public encoder. The downstream comparison must reset action-output and rank heads identically, verify initial Gen24 logits and compare against matched FAMILY warm start on normal games. No action receives a bonus for the observed or predicted board change."))
        if mode=="register":return
        if not (OUT/"prepared.json").exists():raise ValueError("Incomplete paired datasets")
        torch.set_num_threads(1)
        _,_,cat,_,_=r.train.field.inputs()
        store.freeze(OUT/"engineering.json",{s:verify(cat,s) for s in dataset.SEEDS})
        split=dataset.read(OUT/"data-protocol.json")
        for e in range(1,EPOCHS+1):
            for s in dataset.SEEDS:
                for role in ROLES:
                    if dataset.PAUSE.exists():return
                    if not (OUT/str(s)/role/f"epoch-{e:02d}.json").exists():fit(cat,s,role,e,split["fit"])
        if dataset.PAUSE.exists():return
        store.freeze(OUT/"encoders.json",{f"{s}-{role}":export(cat,s,role) for s in dataset.SEEDS for role in ROLES})
        if not (OUT/"held.json").exists():
            results={s:assess(cat,s,split["held"]) for s in dataset.SEEDS}
            store.freeze(OUT/"held.json",dict(by_seed=results,model_rows=["zero","family","entity"],
                groups=["money_life_income","hand","board","lasting","equal_groups"],reduction_rows=["over_zero","over_family"],
                qualifies=all(v["qualifies"] for v in results.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("register","fit"))
    main(parser.parse_args().mode)
