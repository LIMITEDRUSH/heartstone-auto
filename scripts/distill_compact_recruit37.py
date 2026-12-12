"""Fit an independent, CPU-deployable recruit policy to ordinary full-game behavior."""
import argparse
from pathlib import Path

import prepare_compact_recruit37 as prep
import train_recruit_consequences37 as consequence

r, d, mix, c, store, np, L = prep.r, prep.d, prep.mix, prep.c, prep.store, prep.np, prep.L
torch, nn, base = r.torch, r.torch.nn, consequence.base
OUT, RUN = prep.OUT, prep.RUN
EPOCHS, BATCH = 10, 192
GROUP = np.digitize(np.arange(245),[1,2,3,4,5,6,7,8,16,23,30,46,126,196,197])


class Compact(base.GoalActor):
    def __init__(self,cat):
        super().__init__(cat)
        self.register_buffer("group",torch.tensor(GROUP,dtype=torch.int64))
        self.hero_scores=nn.Linear(12,16,bias=False)
        nn.init.zeros_(self.hero_scores.weight)
        self.rank=nn.Sequential(nn.Linear(L.F["board"][0]+12,48),nn.SiLU(),nn.Linear(48,8))

    def forward(self,f,ids,mask,hero=None):
        # A family with many legal placements starts with the same total mass
        # as a singleton family. Learned entity and family scores have no cap.
        raw=self.corrections(f,ids).mean(-1)
        if hero is not None:
            owned=(hero!=0).unsqueeze(-1)
            embedding=(self.card(hero.long())*owned).sum(1)/owned.sum(1).clamp_min(1)
            raw=raw+self.hero_scores(embedding)[:,self.group]
        groups=self.group.expand(len(f),-1)
        count=raw.new_zeros((len(f),16)).scatter_add_(1,groups,mask.float())
        logits=(raw-count.clamp_min(1).log()[:,self.group]).masked_fill(~mask,-1e9)
        return logits

    def value(self,f):
        values=[f[:,:L.F["board"][0]]]
        for zone in base.ZONES:
            a,b=L.C[zone]
            row=f[:,slice(*L.F[zone])].reshape(len(f),b-a,-1)
            at=1 if zone=="board" else 10
            values.append(torch.stack((row[:,:,0].sum(1),row[:,:,at].sum(1),row[:,:,at+1].sum(1)),1))
        return self.rank(torch.asinh(torch.cat(values,1)))


def create(s,cat):
    torch.manual_seed(s)
    model=Compact(cat)
    pre=mix.read(consequence.OUT/"encoders.json")[f"{s}-entity"]
    path=Path(pre["path"]);r.train.old.expect_sha(path,pre["sha256"])
    encoder=torch.load(path,map_location="cpu",weights_only=True)
    for name in consequence.ENCODER:getattr(model,name).load_state_dict(encoder[name])
    return model


def load(s,cat,i,optimizer=False):
    model=create(s,cat)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001) if optimizer else None
    if i:
        dest=mix.read(OUT/str(s)/f"distill-{i:02d}.json")["checkpoint"]
        path=Path(dest["path"]);r.train.old.expect_sha(path,dest["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if (state["s"],state["epoch"])!=(s,i):raise ValueError("Inconsistent student restore")
        model.load_state_dict(state["model"])
        if optimizer:opt.load_state_dict(state["optimizer"])
    return model,opt


def source(s,i):
    rec=mix.read(d.OUT/str(s)/f"block-{i:03d}.json")
    extra=mix.read(OUT/str(s)/f"extra-{i:03d}.json")
    regular,edge=Path(rec["arrays"]),Path(extra["path"])
    r.train.old.expect_sha(regular,rec["sha256"]);r.train.old.expect_sha(edge,extra["sha256"])
    return regular,edge


def shard(s,i,epoch):
    regular,edge=source(s,i)
    rnd=np.random.default_rng(np.random.SeedSequence([s,i,epoch,51973]))
    with np.load(regular) as z:
        ix=rnd.choice(len(z["act"]),size=min(2048,len(z["act"])),replace=False)
        f,ids,ref,act,tag=(z[k][ix] for k in ("f","ids","reference","act","tag"))
        legal=np.isfinite(ref);ref-=ref.max(1,keepdims=True)
        teacher=np.exp(ref);teacher/=teacher.sum(1,keepdims=True)
        turns=tag[:,1];kinds=np.full(len(ix),1,int)
    with np.load(edge) as z:
        tag=z["tag"]; early=np.flatnonzero(tag[:,2]<4);late=np.flatnonzero(tag[:,2]>14)
        ix=np.r_[rnd.permutation(early)[:1024],rnd.permutation(late)[:512]]
        a=z["act"][ix].astype(int);mask=np.unpackbits(z["mask"][ix],axis=1,count=245).astype(bool)
        target=np.zeros((len(a),245),np.float32);target[np.arange(len(a)),a]=1.
        f=np.concatenate((f,z["f"][ix]));ids=np.concatenate((ids,z["ids"][ix]))
        act=np.r_[act,a];legal=np.concatenate((legal,mask));teacher=np.concatenate((teacher,target))
        turns=np.r_[turns,tag[ix,2]];kinds=np.r_[kinds,np.where(tag[ix,2]<4,0,2)]
    if not legal[np.arange(len(act)),act].all() or not np.allclose(teacher.sum(1),1):
        raise ValueError("Invalid distillation target or effective legal set")
    order=rnd.permutation(len(act))
    return {k:torch.from_numpy(np.ascontiguousarray(v[order])) for k,v in dict(f=f,ids=ids,mask=legal,
            target=teacher,act=act.astype(np.int64),turn=turns,kind=kinds).items()}


def process(model,opt,batch):
    n=len(batch["act"]);stats=np.zeros((3,5))
    for start in range(0,n,BATCH):
        b={k:v[start:start+BATCH] for k,v in batch.items()}
        z=model(b["f"],b["ids"],b["mask"])
        lp=z.log_softmax(1);loss=-(lp*b["target"]).sum(1)
        if opt is not None:
            opt.zero_grad(set_to_none=True);loss.mean().backward()
            if not torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(),1.)):raise ValueError("Nonfinite student update")
            opt.step()
        with torch.no_grad():
            top=z.argmax(1);target=b["target"].argmax(1);row=torch.arange(len(top))
            for k in range(3):
                use=b["kind"]==k
                stats[k]+=np.array([int(use.sum()),float(loss[use].sum()),int(((top==target)&use).sum()),
                                    int(((top==b["act"])&use).sum()),float(-lp[row,b["act"]][use].sum())])
    return stats


def main(mode):
    store.freeze(OUT/"distillation-protocol.json",dict(code=r.train.sha(Path(__file__)),data=r.train.sha(OUT/"data-protocol.json"),
        public_encoder=r.train.sha(consequence.OUT/"encoders.json"),base=r.train.sha(Path(base.__file__)),fit=prep.FIT,held=prep.HELD,
        design="Standalone actor. Initialize public zone embeddings from the locked factual transaction encoder; no economic/base/teacher scores in student logits. Factor count offset per 16 native families. Both output channels average into unconstrained legal scores. Pretraining sees known pre-action owner globals and board/hand/shop/choice entities. Reserve zero-initialized online branch for actual current public own hero/power IDs; those IDs were not deposited for every original teaching state and are not imputed in distillation. No opponent secrets, card instance numerals or future.",
        learning="Each of two independently initialized seeds, ten fixed epochs. Per original 32-root block 2048 randomly selected unique T4..14 known soft targets at teacher T=.5, up to 1024 sampled-action labels before T4, up to 512 after T14. All disjoint from 12 held original blocks. AdamW .001 wd .0001, 192 rows, grad clip 1. Both student checkpoints lock before assessing held imitation and complete native strength. Held sampling fixed at epoch key 0; label agreement at edges measures sampled actions only. Weights, optimizer and deterministic next shuffle restore at epoch boundaries. Behavior cloning is initialization, no attribution to policy improvement before the online control."))
    if mode=="register":return
    torch.set_num_threads(1);_,_,cat,_,_=r.train.field.inputs()
    with mix.research.run_lock(OUT):
        if not (OUT/"prepared.json").exists():raise ValueError("Incomplete outside-window restorations")
        for epoch in range(1,EPOCHS+1):
            for s in d.SEEDS:
                dest=OUT/str(s)/f"distill-{epoch:02d}.json"
                if dest.exists():continue
                model,opt=load(s,cat,epoch-1,True)
                stats=np.zeros((3,5))
                order=np.random.default_rng([s,epoch,98321]).permutation(prep.FIT)
                for i in order:
                    if (mix.research.RUN/"pause.requested").exists():return
                    stats+=process(model,opt,shard(s,int(i),epoch))
                path=RUN/str(s)/f"distilled-{epoch:02d}.pt"
                store.durable(path,lambda fd:torch.save(dict(s=s,epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict()),fd))
                store.freeze(dest,dict(epoch=epoch,stats=stats.tolist(),checkpoint=dict(path=str(path),sha256=r.train.sha(path))))
                print(s,epoch,stats[:,0].sum(),stats[1,2]/stats[1,0],flush=True)
        store.freeze(OUT/"student-lock.json",{s:mix.read(OUT/str(s)/f"distill-{EPOCHS:02d}.json")["checkpoint"] for s in d.SEEDS})
        results={}
        with torch.inference_mode():
            for s in d.SEEDS:
                model,_=load(s,cat,EPOCHS);model.eval()
                results[s]=sum(process(model,None,shard(s,i,0)) for i in prep.HELD).tolist()
        store.freeze(OUT/"distilled.json",dict(weights=r.train.sha(OUT/"student-lock.json"),held=results,
            rows=["T1..3","T4..14","T15+"],columns=["examples","target_cross_entropy_sum","target_top_matches",
            "sampled_action_matches","sampled_action_nll_sum"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("register","fit"))
    main(parser.parse_args().mode)
