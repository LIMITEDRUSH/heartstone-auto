"""Fit a public-state, goal-conditioned legal action distribution to complete native trajectories."""
import argparse
from pathlib import Path

import collect_goal_recruit37 as data
import fit_observed_acquisitions37 as printed

r,np,c,mix,store,L=data.r,data.np,data.c,data.mix,data.store,data.L
torch=r.torch
nn=torch.nn
OUT,RUN=data.OUT,data.RUN
ROLES=("real","shuffled")
EPOCHS,BATCH=4,512
ZONES=("board","hand","shop","choice")


class GoalActor(nn.Module):
    def __init__(self,catalog):
        super().__init__()
        cards=printed.CardFeatures(catalog)
        tags=np.zeros((max(catalog.cards)+1,len(next(iter(cards.tags.values())))),np.float32)
        for i,entry in catalog.cards.items():
            tags[i]=cards.tags[entry["id"]]
        self.register_buffer("printed",torch.from_numpy(tags))
        self.card=nn.Embedding(len(tags),12,padding_idx=0)
        self.unit=nn.Sequential(nn.Linear(L.ITEM_F+tags.shape[1]+12,40),nn.SiLU(),nn.Linear(40,32))
        self.context=nn.Sequential(nn.Linear(L.F["board"][0]+4*32,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.global_head=nn.Linear(32,16*2)
        self.entity=nn.ModuleDict({z:nn.Linear(64,k*2) for z,k in (("buy",1),("sell",1),("activate",1),("choice",1),("play",8))})
        self.pair=nn.ModuleDict({z:nn.Sequential(nn.Linear(96,24),nn.SiLU(),nn.Linear(24,2)) for z in ("mag","move")})
        for layer in [self.global_head,*self.entity.values(),*(seq[-1] for seq in self.pair.values())]:
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def corrections(self,f,ids):
        n=len(f);units=[];summaries=[]
        offset=L.C["board"][0]
        for zone in ZONES:
            a,b=L.C[zone];cid=ids[:,a-offset:b-offset].long()
            x=f[:,slice(*L.F[zone])].reshape(n,b-a,-1)
            if zone=="board":
                x=nn.functional.pad(x,(L.ITEM_F-L.MINION_F,0))
                present=f[:,slice(*L.F["board"])].reshape(n,L.N_BOARD,-1)[:,:,0]>0
            else:
                present=x[:,:,0]>0
            u=self.unit(torch.cat((torch.asinh(x),self.card(cid),self.printed[cid]),-1))
            units.append(u)
            summaries.append((u*present.unsqueeze(-1)).sum(1)/present.sum(1,keepdim=True).clamp(min=1))
        ctx=self.context(torch.cat((torch.asinh(f[:,:L.F["board"][0]]),*summaries),1))
        own,hand,shop,choice=[torch.cat((u,ctx[:,None,:].expand(-1,u.shape[1],-1)),-1) for u in units]
        g=self.global_head(ctx).reshape(n,16,2)
        def slot(name,u,group):
            return self.entity[name](u).reshape(n,-1,2)+g[:,group:group+1]
        def pair(name,left,right,group):
            a,b=left.shape[1],right.shape[1]
            xy=torch.cat((left[:,:,None,:32].expand(-1,-1,b,-1),right[:,None,:,:32].expand(-1,a,-1,-1),
                          ctx[:,None,None,:].expand(-1,a,b,-1)),-1)
            return self.pair[name](xy).reshape(n,a*b,2)+g[:,group:group+1]
        # ID 196 is Flip Hand Page; the other 48 entries address the native move matrix.
        move=pair("move",own,own,15)
        return torch.cat((g[:,:8],slot("buy",shop,8),slot("sell",own,9),slot("activate",own,10),
            slot("choice",choice,11),slot("play",hand,12),pair("mag",hand,own,13),g[:,14:15],move[:,1:]),1)

    def forward(self,f,ids,reference,goal):
        delta=(self.corrections(f,ids)*goal[:,None,:]).sum(-1)
        return reference+3*torch.tanh(delta/3)


def tensors(archive,seed,key,role):
    # A single fair flip per original hall permutes the two siblings' labels.
    # The two objectives and all of their temporal correlations travel together.
    goal=archive["goal"].astype(np.float32)
    tags=archive["tag"]
    if role=="shuffled":
        rng=np.random.default_rng(np.random.SeedSequence([seed,key,4421]))
        goal*=rng.choice([-1,1],size=data.N)[tags[:,0],None]
    arrays=(archive["f"],archive["ids"],archive["reference"],goal,archive["act"].astype(np.int64),archive["weight"])
    return tuple(torch.from_numpy(a).cuda() for a in arrays)


def process(model,opt,path,seed,role,key,order,totals):
    with np.load(path,allow_pickle=False) as archive:
        f,ids,ref,goal,act,weight=tensors(archive,seed,key,role)
    device="cuda"
    for start in range(0,len(order),BATCH):
        ix=torch.as_tensor(order[start:start+BATCH],device=device)
        logits=model(f[ix],ids[ix],ref[ix],goal[ix]);w=weight[ix]
        loss=nn.functional.cross_entropy(logits,act[ix],reduction="none")
        base=nn.functional.cross_entropy(ref[ix],act[ix],reduction="none")
        if not torch.isfinite(loss).all():
            raise ValueError("Nonfinite action likelihood")
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            (loss*w).sum().div(w.sum()).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        with torch.no_grad():
            totals+=np.array([(w*loss).sum().item(),(w*base).sum().item(),w.sum().item(),len(ix)])


def fixture(catalog):
    p=mix.read(OUT/"engineering.json")
    r.train.old.expect_sha(Path(p["arrays"]),p["sha256"])
    with np.load(p["arrays"],allow_pickle=False) as a:
        f,ids,ref,g,act,w=tensors(a,19001,p["key"],"real")
        other=a["goal"].copy();other[:]=-other
        if set(np.unique(other))-{-1,0,1} or len(f)!=p["examples"]:
            raise ValueError("Incorrect engineering labels")
    model=GoalActor(catalog).cuda()
    init=model(f[:128],ids[:128],ref[:128],g[:128])
    if not torch.equal(init,ref[:128]):
        raise ValueError("Initial policy differs from recorded stochastic economic actor")
    loss=nn.functional.cross_entropy(init,act[:128]);loss.backward()
    grad=float(model.global_head.weight.grad.abs().sum())
    if grad<=0 or not np.isfinite(grad):
        raise ValueError("Goal branch cannot learn")
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    opt.step()
    with torch.no_grad():
        scores=model(f[:128],ids[:128],ref[:128],g[:128])
        if not torch.equal(torch.isfinite(scores),torch.isfinite(ref[:128])) or not torch.equal(
            model(f[:128],ids[:128],ref[:128],torch.zeros_like(g[:128])),ref[:128]):
            raise ValueError("Action support or neutral goal changed")
    return dict(rows=128,initial_public_policy_exact=True,neutral_after_update_exact=True,goal_gradient_l1=grad)


def main(mode):
    (RUN/"fit").mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(RUN/"fit"):
        engine,bank,catalog,parents,ref=r.train.field.inputs()
        protocol=OUT/"training-protocol.json"
        store.freeze(protocol,dict(data=r.train.sha(OUT/"data-protocol.json"),code=r.train.sha(Path(__file__)),
            static_tags=r.train.sha(Path(printed.__file__)),model="Public current global/quest/prompt observations, complete own board, hand, shop, options and printed catalog abilities. Shared per-card encoder, pooled context, action-family, source, destination/position and pair heads. Two signed targets with bounded additive legal-logit corrections. Zero commands recover the actual economic policy exactly. No source, outcome or sibling input at deployment.",
            conditions=ROLES,epochs=EPOCHS,batch=BATCH,lr=.0005,weight_decay=.001,grad_clip=1.,seeds=list(data.SEEDS),
            schedule="Fixed four epochs over all fit blocks, each prespecified action once per epoch with inverse number of eligible actions per turn. No checkpoint tuning. Both conditions share start, batch order and optimizer. Hold every fourth original paired opening block out of optimizer. Sham randomly swaps both goals for an entire sibling pair, preserving their correlation and local temporal structure.",
            evaluation="Always evaluate four final weights on 256 new normal openings against both true parents, both Gen24 initial policies and both matched sham controls. Retain full public action paths and source draws. Require true to improve on both matched sham and own economic initialization and own parent in each seed and mean own-parent gain >=.10 with real paid and postpayment operations before 40-source development. Official final gates separate."))
        if mode=="register":
            return
        r.torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.45)
        if mode=="smoke":
            torch.manual_seed(48019)
            store.freeze(OUT/"optimizer-fixture.json",dict(protocol=r.train.sha(protocol),**fixture(catalog)))
            return
        if mix.read(OUT/"optimizer-fixture.json")["protocol"]!=r.train.sha(protocol) or not (OUT/"data-complete.json").exists():
            raise ValueError("Incomplete data or mismatched fixture")
        locked={}
        for epoch in range(1,EPOCHS+1):
            for s in data.SEEDS:
                for role in ROLES:
                    dest=OUT/str(s)/role/f"epoch-{epoch}.json"
                    if dest.exists():
                        locked[f"{s}-{role}"]=mix.read(dest)["checkpoint"];continue
                    torch.manual_seed(s);model=GoalActor(catalog).cuda()
                    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.001)
                    if epoch>1:
                        rec=mix.read(dest.parent/f"epoch-{epoch-1}.json")["checkpoint"];path=Path(rec["path"])
                        r.train.old.expect_sha(path,rec["sha256"]);st=torch.load(path,map_location="cuda",weights_only=True)
                        model.load_state_dict(st["actor"]);opt.load_state_dict(st["optimizer"])
                    metrics={}
                    for part in ("fit","held"):
                        total=np.zeros(4);fit=part=="fit";model.train(fit)
                        rng=np.random.default_rng(np.random.SeedSequence([s,epoch,74]))
                        blocks=[i for i in range(data.BLOCKS) if (i%4!=3)==fit]
                        for i in rng.permutation(blocks):
                            if (mix.research.RUN/"pause.requested").exists():
                                return
                            record=mix.read(OUT/str(s)/f"block-{i:03d}.json");path=Path(record["arrays"])
                            if epoch==1 and role=="real":
                                r.train.old.expect_sha(path,record["sha256"])
                            order=rng.permutation(record["examples"]) if fit else np.arange(record["examples"])
                            with torch.set_grad_enabled(fit):
                                process(model,opt if fit else None,path,s,role,record["key"],order,total)
                        metrics[part]=dict(action_nll=total[0]/total[2],initial_nll=total[1]/total[2],
                            reached_turns=float(total[2]),decisions=int(total[3]))
                    path=RUN/str(s)/role/f"epoch-{epoch}.pt"
                    store.durable(path,lambda f:torch.save(dict(actor=model.state_dict(),optimizer=opt.state_dict(),
                        epoch=epoch,seed=s,role=role),f))
                    ck=dict(path=str(path),sha256=r.train.sha(path))
                    store.freeze(dest,dict(epoch=epoch,metrics=metrics,checkpoint=ck))
                    locked[f"{s}-{role}"]=ck
                    print(s,role,epoch,metrics,flush=True)
        store.freeze(OUT/"trained.json",locked)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["register","smoke","train"])
    main(parser.parse_args().mode)
