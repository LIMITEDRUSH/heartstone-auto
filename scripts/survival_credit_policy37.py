"""On-policy training targets with conserved terminal mass and an owner-visible actor."""
from unittest.mock import patch
import qualify_survival_splitting37 as trees
import train_goal_recruit37 as base

np,torch,L=base.np,base.torch,base.L
nn=torch.nn
NORMAL_INIT=trees.initial
SEGMENT=trees.segment
UTILITY=np.array([(4.5-rank+2.1*(rank==1))/4 for rank in range(1,9)],np.float32)


class Actor(base.GoalActor):
    def __init__(self,catalog):
        super().__init__(catalog)
        self.critic=nn.Sequential(nn.Linear(L.F["board"][0]+12,64),nn.SiLU(),nn.Linear(64,8))

    def forward(self,f,ids):
        # The critic sees globals and summaries of the same visible areas. It
        # never sees the hidden restore capsule or descendant outcomes as input.
        context=[f[:,:L.F["board"][0]]]
        for zone in base.ZONES:
            a,b=L.C[zone];row=f[:,slice(*L.F[zone])].reshape(len(f),b-a,-1)
            active=row[:,:,0]
            attack=1 if zone=="board" else 10
            context.append(torch.stack((active.sum(1),(row[:,:,attack]*active).sum(1),
                (row[:,:,attack+1]*active).sum(1)),1))
        correction=2*torch.tanh(self.corrections(f,ids)[:,:,0])
        return correction,self.critic(torch.asinh(torch.cat(context,1)))


class Scores:
    def __init__(self,expert,model,n,capture=False):
        self.expert,self.model,self.capture=expert,model,capture
        self.buffer=[[] for _ in range(n)]

    def __call__(self,f,ids,z,lanes):
        reference=self.expert(f,ids,z,lanes)
        mask=np.isfinite(reference)
        use=(f[:,1]==0)&(mask.sum(1)>1)
        ii=np.flatnonzero(use);out=reference.copy();records={}
        if len(ii):
            ff,cards=base.data.public(f[ii],ids[ii])
            with torch.inference_mode():
                correction,rank=self.model(torch.from_numpy(ff).cuda(),torch.from_numpy(cards).cuda())
                out[ii]+=correction.cpu().numpy()
                if self.capture:
                    prob=rank.softmax(1).cpu().numpy()
            if self.capture:
                for j,idx in enumerate(ii):
                    records[idx]=(ff[j].copy(),cards[j].copy(),reference[idx].copy(),out[idx].copy(),float(prob[j]@UTILITY))
        if self.capture:
            for j,lane in enumerate(lanes):
                self.buffer[lane].append(records.get(j))
        return out


def distribution(tree):
    leaves=[r for r in tree if "rank" in r]
    result={}
    for row in tree:
        path=tuple(row["path"]);mass=row["mass"];target=np.zeros(8)
        for leaf in leaves:
            if tuple(leaf["path"][:len(path)])==path:target[leaf["rank"]-1]+=leaf["mass"]/mass
        if not np.isclose(target.sum(),1.):raise ValueError("Conditional terminal mass differs from one")
        result[path]=target.astype(np.float32)
    return result


def collect(engine,field,net,expert,model,key,n,split):
    samples={}
    def segment(engine,field,net,expert,key,nodes):
        agent=Scores(expert,model,len(nodes),True)
        rows,children,cost=SEGMENT(engine,field,net,agent,key,nodes)
        for row,buffer in zip(rows,agent.buffer,strict=True):
            if len(buffer)!=len(row["actions"])+int("split" in row):
                raise ValueError("Native actions and recorded policy calls differ")
            # A split occurs before applying its boundary action. Every child
            # records that decision once, using its own future draw.
            samples[row["root"],tuple(row["path"])]=buffer[:len(row["actions"])]
        return rows,children,cost

    def initial(n,key):
        nodes=NORMAL_INIT(n,key)
        if not split:
            for node in nodes:node["stage"]=2
        return nodes
    with patch.object(trees,"segment",segment),patch.object(trees,"initial",initial):
        panel=trees.panel(engine,field,net,expert,key,n)
    data={k:[] for k in ("f","ids","ref","action","lp","value","target","mass")}
    for tree in panel["trees"]:
        target=distribution(tree)
        for row in tree:
            path=tuple(row["path"]);record=samples.pop((row["root"],path))
            for a,example in zip(row["actions"],record,strict=True):
                if example is None:continue
                f,ids,ref,z,v=example;score=z.astype(np.float64)/.5
                if not np.isfinite(score[a]):raise ValueError("Unreachable sampled action")
                maximum=score.max();lp=score[a]-maximum-np.log(np.exp(score-maximum).sum())
                for name,value in zip(data,(f,ids,ref,np.int64(a),np.float32(lp),np.float32(v),target[path],row["mass"]),strict=True):
                    data[name].append(value)
    if samples:raise ValueError("Unassigned sampled decisions")
    return {k:np.asarray(v) for k,v in data.items()},panel


def systematic(mass,draws,rng):
    order=rng.permutation(len(mass))
    cumulative=np.cumsum(mass[order],dtype=np.float64)
    levels=(np.arange(draws)+rng.random())*cumulative[-1]/draws
    return rng.permutation(order[np.searchsorted(cumulative,levels,side="right")])


def solve(model,opt,data,take,episode_scale):
    a={k:torch.from_numpy(v[take]).cuda() for k,v in data.items() if k!="mass"}
    correction,pred=model(a["f"],a["ids"])
    reference=a["ref"]/.5
    logits=reference+correction/.5
    lp=logits.log_softmax(1);p=lp.exp();mask=torch.isfinite(reference)
    chosen=lp.gather(1,a["action"][:,None]).squeeze(1)
    utility=torch.as_tensor(UTILITY,device="cuda")
    adv=a["target"]@utility-a["value"]
    ratio=(chosen-a["lp"]).clamp(-12,12).exp()
    policy=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv)
    value=-(pred.log_softmax(1)*a["target"]).sum(1)
    kl=(p*(lp.masked_fill(~mask,0)-reference.log_softmax(1).masked_fill(~mask,0))).sum(1)
    loss=(episode_scale*policy+.20*value+.025*kl).mean()
    err=(chosen-a["lp"]).detach().abs().max().item()
    if not torch.isfinite(loss):raise ValueError("Nonfinite weighted terminal objective")
    if opt is not None:
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if not torch.isfinite(norm):raise ValueError("Nonfinite gradient")
        opt.step()
    return err,[float(v.detach().mean()) for v in (policy,value,kl)]
