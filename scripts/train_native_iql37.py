"""Offline implicit value learning on complete native episodes, with a matched unweighted actor."""
import argparse
import copy
from pathlib import Path

import prepare_native_iql37 as dataset

order,base,c,mix,r,store,np,torch,L=dataset.order,dataset.base,dataset.c,dataset.mix,dataset.r,dataset.store,dataset.np,dataset.torch,dataset.L
OUT,RUN=dataset.OUT,dataset.RUN
WARM,CRITIC,ACTOR=3,15,4
ROLES=("bc","iql")
FIT=tuple(i for i in dataset.BLOCKS if i%8)
HELD=tuple(i for i in dataset.BLOCKS if not i%8)
VERIFIED=set()


def protocol():
    store.freeze(OUT/"training-protocol.json",dict(code=r.train.sha(Path(__file__)),
        source=r.train.sha(OUT/"data-protocol.json"),method_reference="https://arxiv.org/abs/2110.06169",
        fit_blocks=FIT,diagnostic_blocks=HELD,critic_epochs=CRITIC,monte_carlo_warmup=WARM,actor_epochs=ACTOR,
        exposure="Every eighth block is held out of the new offline critic and actor fitting only. The frozen "
        "initializer and feature encoder were historically trained on the first 64 ordinary blocks, including "
        "the corresponding diagnostic fraction. These diagnostics are neither a new-root test nor independent "
        "evidence about the initializer. Only subsequent frozen-policy normal openings measure closed-loop play.",
        question="Previously fitted native action returns used a fixed continuation, and the online spending "
        "courses changed coverage without establishing a stronger continuation. Use the state value of better "
        "supported future decisions as the target for their actual predecessors. The offline actor is a "
        "complete ordinary legal policy, including the paid investment, shop, subsequent deployments and moves. "
        "No forced payments, teacher actions, reward for upgrading or privileged critic input.",
        critic="Frozen public whole64 representations plus public board/hand/shop/prompt and native legal counts. "
        "Two separately initialized MLPs for Q of the actual action and one state V, each hidden 128,64 SiLU. "
        "3 epochs full actual rank utility (4.5-rank+2.1*first)/4 for initialization. Epochs 4..15 regress "
        "Q to the fixed previous epoch's V at the next elective decision (gamma=1); at episode end only, use "
        "actual rank utility. Regress V to the .75 expectile of min of previous twin Qs at observed actions. "
        "Bound bootstraps to the known utility range. Hard epoch target copies. No max over unobserved actions. "
        "Per block include every terminal and up to 4096 nonterminals without replacement; account for inclusion "
        "and balance roots. AdamW .0005, wd .0001, gradient clip 2, batch 256. Held blocks only for descriptive "
        "calibration against realized returns. Labels cannot establish the causal effect of an individual action.",
        actor="Start both from exactly each seed's full native whole64 state, fresh equal AdamW .00008 wd .0002. "
        "Draw up to 2048 unique decisions/block/epoch with the same draw in both arms. Root-balanced action NLL. "
        "IQL weights exp(8*(minQ-V)) clipped [.10,15]; BC weights all one. Both have forward KL .20 to frozen "
        "initial actor over the identical full legal distribution, norm clip 1. Apply all four fixed epochs. "
        "Greedy deployed raw actor, no critic, no scripts and original native action budget. The original "
        "evidence from more frequently explored spending is a training distribution only. Log paid and declined "
        "action weight distributions and effective sample size. Fixed episode/block/optimizer RNG keys. "
        "Resume only from an entire committed epoch. Never select by offline diagnostics.",
        screen="512 new shared normal 185-source openings across both seeds and roles whole64, BC, IQL. Each "
        "IQL must improve raw placement vs BOTH own start and matched BC, have >=1 first and no fewer than "
        "start, >=32 paid games and >=16 paid/higher tier purchase+same entity fielded by next turn; top4 "
        "and eighth no worse than 2pp point vs own start. Equal-seed vs BC gain >=.10 and 95% root lower>0. "
        "Report uncertainty and check both 6M parents at independent validation only after this development "
        "gate. Fixed endpoint, both seeds. Formal stage 5 and 6 criteria separate. No sealed source here."))


def checked(path,sha):
    key=(str(path),sha)
    if key not in VERIFIED:
        r.train.old.expect_sha(path,sha)
        VERIFIED.add(key)


def shard(s,i,kind):
    ref=mix.read(dataset.receipt(s,i))["files"][kind]
    path=Path(ref["path"])
    checked(path,ref["sha256"])
    return np.load(path,allow_pickle=False)


def net(dim):
    return torch.nn.Sequential(torch.nn.Linear(dim,128),torch.nn.LayerNorm(128),torch.nn.SiLU(),
        torch.nn.Linear(128,64),torch.nn.SiLU(),torch.nn.Linear(64,1),torch.nn.Flatten(0))


class Critics(torch.nn.Module):
    def __init__(self,sd,ad):
        super().__init__()
        self.qa=net(sd+ad)
        self.qb=net(sd+ad)
        self.v=net(sd)

    def q(self,s,a):
        x=torch.cat((s,a),1)
        return self.qa(x),self.qb(x)


def receipt(s,role,epoch):
    return OUT/str(s)/role/f"epoch-{epoch:02}.json"


def save(s,role,epoch,model,opt,extra):
    path=RUN/str(s)/role/f"epoch-{epoch:02}.pt"
    store.durable(path,lambda fd:torch.save(dict(s=s,role=role,epoch=epoch,native=dataset.study.repair.NEW,
        model=model.state_dict(),optimizer=opt.state_dict(),next_epoch=epoch+1),fd))
    store.freeze(receipt(s,role,epoch),dict(seed=s,role=role,epoch=epoch,checkpoint=dict(path=str(path),sha256=r.train.sha(path)),**extra))


def restore(s,role,epoch,model,opt,device):
    ref=mix.read(receipt(s,role,epoch))["checkpoint"]
    path=Path(ref["path"])
    checked(path,ref["sha256"])
    state=torch.load(path,map_location=device,weights_only=True)
    if (state["s"],state["role"],state["epoch"],state["next_epoch"],state["native"])!=(s,role,epoch,epoch+1,dataset.study.repair.NEW):
        raise ValueError("Incorrect offline checkpoint")
    model.load_state_dict(state["model"])
    if opt is not None:
        opt.load_state_dict(state["optimizer"])


def positions(done,rng):
    terminal=np.flatnonzero(done)
    other=np.flatnonzero(~done)
    selected=rng.choice(other,min(4096,len(other)),replace=False)
    ix=np.r_[terminal,selected]
    mass=np.where(done[ix],1.,len(other)/max(1,len(selected)))*len(ix)/len(done)
    order_=rng.permutation(len(ix))
    return ix[order_],mass[order_].astype(np.float32)


def tensor(array,device):
    return torch.as_tensor(array,device=device)


def critic_inputs(data,device):
    ranks=data["rank"].astype(np.float32)
    reward=(4.5-ranks+2.1*(ranks==1))/4
    return tuple(tensor(z,device) for z in (data["s"],data["a"],reward,data["done"],data["root_weight"]))


def critic_fixture():
    # Two games, one has a forced native singleton between its elective decisions.
    done=np.array([False,True,True])
    idx=np.minimum(np.arange(3)+1,2)
    target=np.where(done,[.2,-.875,1.4],np.array([.1,.6,-.8])[idx])
    assert np.allclose(target,[.6,-.875,1.4])
    ix,w=positions(done,np.random.default_rng(8317))
    assert sorted(ix)==[0,1,2] and np.allclose(w,1)
    store.freeze(OUT/"bellman-fixture.json",dict(terminals=2,reconstructed_targets=target.tolist(),
        last_elective_ends_own_episode=True))


def critic_diagnostics(model,s,device):
    by_root=[]
    with torch.no_grad():
        for i in HELD:
            with shard(s,i,"critic") as d:
                st,act,mc,done,_=critic_inputs(d,device)
                qs,vs=[],[]
                for h in torch.arange(len(st),device=device).split(512):
                    q1,q2=model.q(st[h],act[h])
                    qs.append(torch.minimum(q1,q2));vs.append(model.v(st[h]))
                q,v=torch.cat(qs),torch.cat(vs)
                metrics=torch.stack(((v-mc).square(),(q-mc).square(),(q-v).abs()),1).cpu().numpy()
                for g in np.split(metrics,np.flatnonzero(done.cpu().numpy())[:-1]+1):
                    by_root.append(g.mean(0))
    return np.mean(by_root,0).tolist()


def critic_model(s,device):
    rec=mix.read(dataset.receipt(s,1))
    torch.manual_seed(s+83501)
    return Critics(rec["state_dim"],rec["action_dim"]).to(device)


def train_critic(s,device):
    model=critic_model(s,device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    start=next((i for i in range(1,CRITIC+1) if not receipt(s,"critic",i).exists()),CRITIC+1)
    if start>1:
        restore(s,"critic",start-1,model,opt,device)
    for epoch in range(start,CRITIC+1):
        old=copy.deepcopy(model).eval()
        rng=np.random.default_rng([s,epoch,8339201])
        draws=0; finals=0; sums=np.zeros(3)
        for i in rng.permutation(FIT):
            if base.paused():
                return False
            with shard(s,int(i),"critic") as d:
                st,act,mc,done,root=critic_inputs(d,device)
                ix,adjust=positions(d["done"],rng)
                for a in range(0,len(ix),256):
                    j=tensor(ix[a:a+256],device)
                    weight=root[j]*tensor(adjust[a:a+256],device)
                    q1,q2=model.q(st[j],act[j]);v=model.v(st[j])
                    if epoch<=WARM:
                        y=mc[j];vq=y;asym=1.
                    else:
                        with torch.no_grad():
                            # The next row in lane order is used only for nonterminal rows.
                            nxt=(j+1).clamp_max(len(st)-1)
                            y=torch.where(done[j],mc[j],old.v(st[nxt]).clamp(-.875,1.4))
                            oa,ob=old.q(st[j],act[j]);vq=torch.minimum(oa,ob).clamp(-.875,1.4)
                            asym=torch.where(vq>v.detach(),.75,.25)
                    qloss=(weight*((q1-y).square()+(q2-y).square())*.5).mean()
                    vloss=(weight*asym*(v-vq).square()).mean()
                    opt.zero_grad(set_to_none=True);(qloss+vloss).backward()
                    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                    if not torch.isfinite(grad):
                        raise ValueError("Nonfinite critic update")
                    opt.step()
                    sums+=np.array([qloss.item(),vloss.item(),grad.item()])*len(j)
                    draws+=len(j)
                finals+=int(done.sum())
        diag=critic_diagnostics(model,s,device) if epoch in (WARM,CRITIC) else None
        save(s,"critic",epoch,model,opt,dict(draws=draws,terminal_draws=finals,loss_vloss_grad=(sums/draws).tolist(),
            held_root_v_mse_q_mse_abs_adv=diag))
        print(s,"critic",epoch,draws,flush=True)
    return True


def train_actor(s,cat,role,device):
    model=order.restore(cat,s,"whole",64)[0].to(device)
    prior=copy.deepcopy(model).eval()
    critic=critic_model(s,device).eval()
    restore(s,"critic",CRITIC,critic,None,device)
    opt=torch.optim.AdamW(model.parameters(),lr=.00008,weight_decay=.0002)
    start=next((i for i in range(1,ACTOR+1) if not receipt(s,role,i).exists()),ACTOR+1)
    if start>1:
        restore(s,role,start-1,model,opt,device)
    for epoch in range(start,ACTOR+1):
        rng=np.random.default_rng([s,epoch,8379201])
        draws=0;losses=np.zeros(3)
        weights={k:[] for k in ("all","paid","declined")}
        for i in rng.permutation(FIT):
            if base.paused():
                return False
            with shard(s,int(i),"actor") as d,shard(s,int(i),"critic") as values:
                count=len(values["rank"])
                sel=rng.choice(count,min(count,2048),replace=False)
                inp=[tensor(d[k][sel],device) for k in ("f","ids","hero","action")]
                inp[1],inp[2],inp[3]=inp[1].long(),inp[2].long(),inp[3].long()
                mask=tensor(np.unpackbits(d["mask"][sel],axis=1,count=245).astype(bool),device)
                st,ac,root=(tensor(values[k][sel],device) for k in ("s","a","root_weight"))
            for j in torch.arange(len(sel),device=device).split(256):
                f,ids,hero,action=(v[j] for v in inp)
                use=mask[j]
                with torch.no_grad():
                    orig=prior(f,ids,use,hero).log_softmax(1)
                    qa,qb=critic.q(st[j],ac[j])
                    adv=torch.minimum(qa,qb)-critic.v(st[j])
                    weight=(8*adv).clamp(np.log(.1),np.log(15)).exp() if role=="iql" else torch.ones_like(adv)
                    paid=(f[:,11]>0)&(action==L.A_UPGRADE)
                    declined=(f[:,11]>0)&use[:,L.A_UPGRADE]&(action!=L.A_UPGRADE)
                    for k,rows in (("all",weight),("paid",weight[paid]),("declined",weight[declined])):
                        weights[k].append(rows.cpu().numpy())
                logp=model(f,ids,use,hero).log_softmax(1)
                mass=root[j]*weight
                nll=-(mass*logp.gather(1,action[:,None]).flatten()).sum()/mass.sum()
                kl=(root[j]*(orig.exp()*(orig-logp)).sum(1)).sum()/root[j].sum()
                opt.zero_grad(set_to_none=True);(nll+.20*kl).backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(grad):
                    raise ValueError("Nonfinite weighted clone")
                opt.step()
                draws+=len(j);losses+=np.array([nll.item(),kl.item(),grad.item()])*len(j)
        stats={}
        for k,items in weights.items():
            vals=np.concatenate(items).astype(float)
            stats[k]=dict(count=len(vals),q10_median_q90=np.quantile(vals,[.1,.5,.9]).tolist() if len(vals) else None,
                          effective_n=float(vals.sum()**2/(vals@vals)) if len(vals) else None)
        save(s,role,epoch,model,opt,dict(draws=draws,weight=stats,nll_kl_grad=(losses/draws).tolist()))
        print(s,role,epoch,draws,flush=True)
    return True


def train():
    locks=mix.read(OUT/"data-lock.json")
    if locks["roots"]!=8192 or any(locks["data"][f"{s}-{i}"]!=r.train.sha(dataset.receipt(s,i)) for s in dataset.SEEDS for i in dataset.BLOCKS):
        raise ValueError("Training corpus not completely locked")
    device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.36)
    _,cat,_,_=dataset.study.inputs()
    for s in dataset.SEEDS:
        if not train_critic(s,device):
            return
        for role in ROLES:
            if not train_actor(s,cat,role,device):
                return
    store.freeze(OUT/"locked.json",{f"{s}-{role}":mix.read(receipt(s,role,ACTOR))["checkpoint"]
        for s in dataset.SEEDS for role in ROLES})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","train"))
    mode=cli.parse_args().mode
    protocol();critic_fixture()
    if mode=="train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT):
            train()
