"""Fit native factored actor heads to paired trajectory outcomes, with a label-shuffled control."""
import argparse
import copy
from pathlib import Path

import prepare_trajectory_preferences37 as src
import train_economic_residual37 as r

OUT,RUN=src.OUT,src.RUN
torch,np,c,mix=r.torch,r.np,r.c,r.mix
LEARN=("h_type","h_global","h_buy","h_sell","h_activate","h_choose","h_play","mag_q","mag_k","h_move")
EPOCHS=3
BATCH=12
TEMP=r.base.TEMPERATURE


class CachedHeads(torch.nn.Module):
    """Use the exact native Policy.forward on its frozen, already encoded token sequence."""
    def __init__(self,fixed):
        super().__init__()
        self.cfg=fixed.cfg
        self.impl=type(fixed).forward
        self.trunk=torch.nn.Identity()
        self.norm=torch.nn.Identity()
        for name in LEARN:
            setattr(self,name,copy.deepcopy(getattr(fixed,name)).requires_grad_(True))
        self.v=fixed.v
        self.place=fixed.place

    def tokens(self,h,_):
        return h

    def forward(self,h,mask):
        return self.impl(self,h,None,mask)[0]

    def weights(self):
        return {name:getattr(self,name).state_dict() for name in LEARN}


def cache_block(seed,idx,receipt,expert,fixed,baseline):
    dest=RUN/str(seed)/f"context-{idx:03d}.npz"
    meta=OUT/str(seed)/f"context-{idx:03d}.json"
    if meta.exists():
        r.train.old.expect_sha(dest,mix.read(meta)["sha256"])
        return
    path=Path(receipt["arrays"])
    r.train.old.expect_sha(path,receipt["arrays_sha"])
    out={"h":[],"ref":[],"raw":[]}
    err=0.
    with np.load(path,allow_pickle=False) as data,torch.inference_mode():
        tags=data["tags"]
        if len(tags):
            features,ids,packed=data["features"],data["cards"],data["mask"]
            actions=data["action"].astype(np.int64)
            masks=np.unpackbits(packed,axis=1,count=r.base.donor.war.L.N_ACTIONS).astype(bool)
            hidden=[]
            hook=fixed.norm.register_forward_hook(lambda module,args,value:hidden.append(value.detach()))
            try:
                for j in range(0,len(tags),96):
                    sl=slice(j,j+96)
                    device_mask=torch.from_numpy(masks[sl]).cuda()
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        raw=fixed(torch.from_numpy(features[sl]).cuda(),torch.from_numpy(ids[sl]).cuda(),device_mask)[0]
                        h=hidden.pop()
                        check=baseline(h,device_mask)
                    err=max(err,float((raw[device_mask]-check[device_mask]).abs().max()))
                    raw=raw.float().cpu().numpy()
                    scores=expert(features[sl],ids[sl],raw.copy(),np.arange(len(raw)))
                    if not np.array_equal(np.isfinite(scores),masks[sl]):
                        raise ValueError("Reference changed legal support")
                    out["ref"].append(scores.astype(np.float32))
                    out["raw"].append(raw)
                    out["h"].append(h.float().cpu().numpy())
            finally:
                hook.remove()
            if err>1e-5 or not masks[np.arange(len(actions)),actions].all():
                raise ValueError("Caching changed the native action heads or target legality")
            out={k:np.concatenate(v) for k,v in out.items()}
            out.update(tags=tags,act=actions)
        else:
            out=dict(tags=tags)
    r.store.durable(dest,lambda f:np.savez(f,**out))
    r.store.freeze(meta,dict(raw_states=receipt["arrays_sha"],sha256=r.train.sha(dest),states=len(tags),
        frozen_head_max_error=err))


def read_block(seed,i):
    row=mix.read(OUT/str(seed)/f"block-{i:03d}.json")
    data=np.load(RUN/str(seed)/f"context-{i:03d}.npz",allow_pickle=False)
    try:
        arrays={k:data[k] for k in data.files}
    finally:
        data.close()
    eligible=[v for v in row["rows"] if v["represented"]]
    return arrays,eligible


def score(head,baseline,block,rows,sham,seed):
    tags=block["tags"]
    ids=[];buckets=[];labels=[]
    for j,root in enumerate(rows):
        left,right=root["ranks"]
        target=1. if left<right else 0. if left>right else .5
        if sham and np.random.default_rng(np.random.SeedSequence([seed,root["native"],5151])).integers(2):
            target=1-target
        labels.append(target)
        for side in (0,1):
            ix=np.flatnonzero((tags[:,0]==root["lane"])&(tags[:,1]==side))
            if len(ix)!=root["counts"][side]:
                raise ValueError("Unbalanced pointer from root to fragment")
            ids.extend(ix)
            buckets.extend([2*j+side]*len(ix))
    def tensor(name):
        return torch.from_numpy(block[name][ids]).cuda()
    raw=tensor("raw")
    ref=tensor("ref")
    mask=raw.isfinite()
    h=tensor("h")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        new=head(h,mask)
        # Match the actual optimizer minibatch shape for both head forwards. BF16 batched
        # kernels can otherwise give a small spurious residual even at identical weights.
        with torch.no_grad():
            original=baseline(h,mask)
    delta=(new.masked_fill(~mask,0)-original.masked_fill(~mask,0))
    logp=((ref+delta)/TEMP).log_softmax(1)
    prior=(ref/TEMP).log_softmax(1)
    ratio=logp.masked_fill(~mask,0)-prior.masked_fill(~mask,0)
    action=ratio.gather(1,tensor("act")[:,None]).flatten()
    kl=(logp.exp()*ratio).sum(1)
    owners=torch.tensor(buckets,device="cuda")
    count=owners.bincount(minlength=2*len(rows))
    group=lambda x:torch.zeros(len(count),device="cuda").scatter_add(0,owners,x)/count
    means=group(action).reshape(-1,2)
    logits=means[:,0]-means[:,1]
    y=torch.tensor(labels,dtype=torch.float32,device="cuda")
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none")
    return loss.mean()+.15*group(kl).mean(),loss.detach().cpu().tolist(),logits.detach().cpu().tolist()


def fit(seed,kind,baseline,identity):
    head=copy.deepcopy(baseline)
    opt=torch.optim.AdamW((p for p in head.parameters() if p.requires_grad),lr=.00012,weight_decay=.0001)
    folder=RUN/str(seed)/kind
    written=OUT/str(seed)/kind
    start=1
    progress=folder/"progress.json"
    if progress.exists():
        p=mix.read(progress)
        if p["protocol"]!=identity:
            raise ValueError("Training protocol changed")
        f=Path(p["path"]);r.train.old.expect_sha(f,p["sha256"])
        state=torch.load(f,weights_only=True,map_location="cpu",mmap=True)
        for k,v in state["weights"].items():
            getattr(head,k).load_state_dict(v)
        opt.load_state_dict(state["optimizer"])
        start=p["epoch"]+1
    for epoch in range(start,EPOCHS+1):
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,5623]))
        n=updates=0;losses=[]
        for i in rng.permutation([j for j in range(1,src.COUNT+1) if j%5]):
            if (mix.research.RUN/"pause.requested").exists():
                return False
            block,rows=read_block(seed,i)
            for part in range(0,len(rows),BATCH):
                if part==0:
                    rows=[rows[j] for j in rng.permutation(len(rows))]
                chosen=rows[part:part+BATCH]
                opt.zero_grad(set_to_none=True)
                loss,nll,_=score(head,baseline,block,chosen,kind=="sham",seed)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                if not torch.isfinite(loss) or not torch.isfinite(grad):
                    raise ValueError("Nonfinite trajectory preference update")
                opt.step();updates+=1;n+=len(chosen);losses.extend(nll)
        p=folder/f"epoch-{epoch}.pt"
        r.store.durable(p,lambda f:torch.save(dict(weights=head.weights(),optimizer=opt.state_dict()),f))
        log=dict(epoch=epoch,roots=n,optimizer_steps=updates,mean_pair_fit_nll=float(np.mean(losses)),
                 protocol=identity,path=str(p),sha256=r.train.sha(p))
        r.store.freeze(written/f"epoch-{epoch}.json",log)
        r.store.save_json(progress,log)
        print(seed,kind,epoch,n,updates,flush=True)
    if not (written/"held.json").exists():
        held=[]
        with torch.inference_mode():
            for i in range(5,src.COUNT+1,5):
                arr,rows=read_block(seed,i)
                for j in range(0,len(rows),BATCH):
                    group=rows[j:j+BATCH]
                    # Both endpoints are evaluated against the actual original native rank ordering.
                    _,nll,gap=score(head,baseline,arr,group,False,seed)
                    held.extend(dict(native=a["native"],key=i,ranks=a["ranks"],nll=l,margin=g)
                                for a,l,g in zip(group,nll,gap,strict=True))
        r.store.freeze(written/"held.json",dict(roots=len(held),mean_nll=float(np.mean([v["nll"] for v in held])),rows=held))
    return True


def main(register):
    OUT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN):
        data=OUT/"data-protocol.json"
        spec=mix.read(data)
        r.store.freeze(OUT/"training-protocol.json",dict(data=r.train.sha(data),driver=r.train.sha(Path(__file__)),
            seeds=list(r.KEYS),head_names=LEARN,economic=r.train.sha(r.OUT/"protocol.json"),fit_epochs=EPOCHS,batch_pairs=BATCH,
            implementation="Cache original native encoder tokens and full legal base/economic scores. Invoke the pinned native factored Policy.forward on the cached tokens; only copied action/target heads learn. Scale all scores with original training temperature. Compare per-fragment means of chosen legal log-probability ratios, BCE against paired outcomes plus 0.15 forward KL (new||reference). Retain ties. Each root one term per epoch. Sham uses fixed random within-root label reversal independently of outcomes; identical architecture, initialization, batching and optimizer.",
            evaluated="Fixed final epoch 3. Both true and sham held comparisons always use original ranks. Rank ties target 0.5. Fresh 192 normal starts with 8 fixed policies, no training-roster label or previous rank enters either actor."))
        identity=r.train.sha(OUT/"training-protocol.json")
        if register:
            return
        if not (OUT/"data-complete.json").exists():
            raise ValueError("Archive collection not complete")
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.28)
        _,_,catalog,_,_=r.train.field.inputs()
        raw=mix.read(c.direct.pilot.DATA/"banks/train.json")
        p=spec["head"];r.train.old.expect_sha(Path(p["path"]),p["sha256"])
        fixed=c.load_policy(p["path"],"cuda").eval().requires_grad_(False)
        baseline=CachedHeads(fixed).eval()
        for seed in r.KEYS:
            expert=r.build(catalog,raw,seed,fixed).expert
            for i in range(1,src.COUNT+1):
                if (mix.research.RUN/"pause.requested").exists():
                    return
                row=mix.read(OUT/str(seed)/f"block-{i:03d}.json")
                cache_block(seed,i,row,expert,fixed,baseline)
            for kind in ("outcome","sham"):
                if not fit(seed,kind,baseline,identity):
                    return
        r.store.freeze(OUT/"trained.json",dict(epochs=EPOCHS,seeds=list(r.KEYS),roles=["outcome","sham"],
            protocol=identity,checkpoints={f"{s}-{k}":mix.read(OUT/str(s)/k/f"epoch-{EPOCHS}.json")["sha256"]
                                          for s in r.KEYS for k in ("outcome","sham")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    main(parser.parse_args().register)
