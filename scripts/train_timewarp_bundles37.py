"""Learn sequential Timewarp spending policies from logged on-policy action probabilities and full native returns."""
import argparse
from pathlib import Path

import train_goal_recruit37 as goal

d,r,c,mix,np,torch,store,L=goal.data,goal.r,goal.c,goal.mix,goal.np,goal.torch,goal.store,goal.L
OUT=mix.research.OUT/"timewarp-bundle-return-v1"
RUN=mix.research.RUN.parent/OUT.name
ROLES=("bundle","single")
EPOCHS=8


class Menu:
    def __init__(self,catalog):
        public=goal.printed.CardFeatures(catalog)
        size=max(catalog.cards)+1
        self.tags=np.zeros((size,len(next(iter(public.tags.values())))),np.float32)
        self.races=np.zeros((size,len(public.races)),np.float32)
        for i,v in catalog.cards.items():
            self.tags[i]=public.tags[v["id"]];self.races[i]=[float(t in public.tribe[v["id"]]) for t in public.races]

    def encode(self,f,ids,reference):
        n=len(f);items=f[:,slice(*L.F["choice"])].reshape(n,L.N_CHOICE,L.ITEM_F)
        offset=L.C["board"][0]
        keys=ids[:,L.C["choice"][0]-offset:L.C["choice"][1]-offset]
        board=ids[:,:L.N_BOARD];hand=ids[:,L.N_BOARD:L.N_BOARD+L.N_HAND]
        ref=reference[:,L.A_CHOOSE:L.A_PLAY]
        # Native obs.rs places 11 lobby-tribe flags after the Chronum field.
        legal=np.isfinite(ref);cost=np.rint(5*items[:,:,2]);cash=np.rint(4*f[:,41])
        if (np.isfinite(reference).sum(1)!=legal.sum(1)).any() or not legal.any(1).all() or not (items[:,:,0][legal]>0).all():
            raise ValueError("Timewarp option/support mismatch")
        if np.any(legal&(cost>cash[:,None])):raise ValueError("Public Chronum and native affordability disagree")
        visible=(keys!=0)&(items[:,:,0]>0)
        scores=np.where(legal,np.maximum(ref-ref.max(1,keepdims=True),-8),-8)
        reftribe=(self.races[board].sum(1)>0).astype(np.float32)
        affinity=(self.races[keys]*reftribe[:,None]).sum(-1)
        present=(keys[:,:,None]==board[:,None,:])&(keys[:,:,None]!=0)
        local=np.concatenate((self.tags[keys],np.stack((items[:,:,1],(keys==0),cost/3,
            np.log1p(np.maximum(0,10*items[:,:,10])),np.log1p(np.maximum(0,10*items[:,:,11])),
            items[:,:,13],affinity/3,present.sum(-1),scores/4),-1)),axis=-1)
        # Describe the best *currently visible* remaining affordable item after taking i.
        # The engine alone supplies the actual next menu; nothing is played on this projection.
        feasible=(legal&visible)[:,None,:]&(~np.eye(L.N_CHOICE,dtype=bool))[None,:,:]&(
            cost[:,None,:]<=(cash[:,None,None]-cost[:,:,None]))&visible[:,:,None]
        prospect=np.where(feasible,ref[:,None,:],-np.inf);partner=prospect.argmax(-1)
        take=np.arange(n)[:,None]
        pair=local[take,partner].copy()
        has=feasible.any(-1)
        pair*=has[:,:,None]
        shared=(self.races[keys]*self.races[keys[take,partner]]).sum(-1)*has
        extra=np.stack((has,feasible.sum(-1)/5,shared/3),-1)
        context=np.column_stack((f[:,0],f[:,5],f[:,6],f[:,7],f[:,10],cash/4,
            (hand!=0).mean(1),(board!=0).mean(1),(visible&legal).sum(1)/5)).astype(np.float32)
        return np.concatenate((local,np.repeat(context[:,None,:],L.N_CHOICE,axis=1)),axis=-1).astype(np.float32),np.concatenate((pair,extra),axis=-1).astype(np.float32),ref


class Policy(torch.nn.Module):
    def __init__(self,width,pair_width):
        super().__init__()
        self.network=torch.nn.Sequential(torch.nn.Linear(width+pair_width,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
        torch.nn.init.zeros_(self.network[-1].weight);torch.nn.init.zeros_(self.network[-1].bias)

    def forward(self,x,pair,base,role):
        if role=="single":pair=torch.zeros_like(pair)
        # Centered, bounded increments to the real behavior logits; singleton steps cancel.
        return base+1.5*torch.tanh(self.network(torch.cat((x,pair),-1)).squeeze(-1))


def extract(enc,s,i):
    src=d.OUT/str(s)/f"block-{i:03d}.json";meta=mix.read(src)
    with np.load(meta["arrays"],allow_pickle=False) as ar:
        f=ar["f"];tag=ar["tag"];use=np.flatnonzero(np.isin(tag[:,1],[6,9])&(f[:,L.F["pending"][0]+8]>0))
        x,p,ref=enc.encode(f[use],ar["ids"][use],ar["reference"][use])
        act=ar["act"][use].astype(np.int64)-L.A_CHOOSE
        if not np.isfinite(ref[np.arange(len(act)),act]).all():raise ValueError("Recorded illegal purchase")
        hall=ar["side"][use].astype(np.int64)*d.N+tag[use,0]
    games=c.read_gz(src.with_suffix(".json.gz"))["games"]
    ranks=np.array([[a["placement"] for a in batch] for batch in games])
    if ranks.shape!=(2,d.N):raise ValueError("Missing terminal comparison for a menu")
    reward=-ranks+2.1*(ranks==1)
    return {k:torch.from_numpy(z) for k,z in dict(x=x,p=p,ref=ref,act=act,hall=hall,
        adv=(reward-reward[::-1]).flatten().astype(np.float32),rank_adv=(ranks[::-1]-ranks).flatten().astype(np.float32),
        turn=tag[use,1],ranks=ranks.flatten()).items()}


def objective(net,b,role):
    pred=net(b["x"],b["p"],b["ref"],role)
    lp=torch.log_softmax(pred,1);old=torch.log_softmax(b["ref"],1)
    i=torch.arange(len(lp));difference=lp[i,b["act"]]-old[i,b["act"]]
    log_weight=torch.zeros(2*d.N).index_add(0,b["hall"],difference)
    ratio=torch.exp(log_weight)
    kl=(old.exp()*(old-lp).masked_fill(~torch.isfinite(old),0)).sum(1).mean()
    gain=((ratio-1)*b["rank_adv"]).reshape(2,-1).mean(0)
    loss=-((ratio.clamp(.33,3.)-1)*b["adv"]).mean()+.15*kl
    return loss,gain,ratio


def main(mode):
    OUT.mkdir(parents=True,exist_ok=True)
    with mix.research.run_lock(OUT):
        engine,bank,catalog,parents,ref=r.train.field.inputs();menu=Menu(catalog);torch.set_num_threads(2)
        protocol=OUT/"protocol.json"
        store.freeze(protocol,dict(code=r.train.sha(Path(__file__)),data=r.train.sha(d.OUT/"data-protocol.json"),bank=ref["replay_banks"]["warmstart"],
            hypothesis="Original first-choice-only Timewarp outcome fitting did not transfer. In four early fitting blocks of the new native stochastic data per seed, 330/509 and 325/508 recorded visits included at least two non-singleton decisions. Learn the likelihood of the *whole* sequence of purchases in both T6 and T9 markets using every recorded choice and its known sampling distribution. Can explicitly considering an affordable subsequent purchase beat the same full-sequence training without that information?",
            support="Both terminal outcomes from every original training lobby retained, even without an eligible menu. Full return utility -rank+2.1*first; subtract independent sibling return on same opening. Outside the two markets behavior is unchanged. At each visited menu use exact natural sampled economic logits and all legal choices; deterministic singleton choices have likelihood ratio one. No synthetic menu, oracle unoffered card, real future, or mandatory spending.",
            training="Two roles: same architecture and zero-initialized bounded logit residual, identical native data and initialization. BUNDLE additionally receives the visible attainable next purchase, which is the current other offered legal item highest under the economic policy and still affordable after proposed spending. SINGLE zeroes those prospect fields. Both keep all present candidate costs, own context, printed ability and races. Eight fixed CPU epochs, AdamW lr .001 weight_decay .001, one update per whole fitting block, grad norm <=1. Optimize clipped whole-lobby ratio [.33,3] times sibling-centered first-premium terminal utility with .15 KL to logged action policy. No model choice from held or normal results.",
            gate="On the twelve held whole blocks compute UNCLIPPED ordinary importance estimate of raw rank change, independent original-lobby unit, and effective sample size over both siblings (separate from interval). Both BUNDLE seeds need positive raw rank gain vs behavior and SINGLE, ESS at least half of the 768 logged trajectories, and >=20 changed greedy menu choices. Only then test the fixed policies on 256 new greedy normal-start halls against own economic baseline, both historical parents and SINGLE; applying a stochastic estimate to greedy deployment requires this separate native evaluation. No sealed source.",
            split="Same training-only original blocks as the trajectory collector. Inputs at a decision are public current menu plus current own context. Training-only whole-trajectory stochastic ratios multiply across all target decisions in both visits. Held mean uses both siblings per root and paired differences across methods."))
        if mode=="register":return
        if not (d.OUT/"data-complete.json").exists():raise ValueError("Wait for registered full native corpus")
        allresults={};ready=[]
        for s in d.SEEDS:
            corpus=[extract(menu,s,i) for i in range(d.BLOCKS)]
            held=[i for i in range(d.BLOCKS) if i%4==3];fit=[i for i in range(d.BLOCKS) if i not in held]
            outcomes={}
            for role in ROLES:
                torch.manual_seed(s);net=Policy(corpus[0]["x"].shape[-1],corpus[0]["p"].shape[-1])
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
                fixture=objective(net,corpus[0],role)
                if not torch.equal(fixture[2],torch.ones_like(fixture[2])):raise ValueError("Initial whole-lobby likelihood differs from behavior")
                for epoch in range(EPOCHS):
                    saved=OUT/str(s)/role/f"epoch-{epoch+1}.json"
                    if saved.exists():
                        m=mix.read(saved);p=Path(m["path"]);r.train.old.expect_sha(p,m["sha256"])
                        z=torch.load(p,weights_only=True);net.load_state_dict(z["model"]);opt.load_state_dict(z["opt"]);continue
                    losses=[]
                    for i in np.random.default_rng(np.random.SeedSequence([s,epoch,153])).permutation(fit):
                        if (mix.research.RUN/"pause.requested").exists():return
                        loss,_,_=objective(net,corpus[i],role);opt.zero_grad(set_to_none=True);loss.backward()
                        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                        if not torch.isfinite(norm):raise ValueError("Nonfinite weighted gradient")
                        opt.step();losses.append(loss.item())
                    p=RUN/str(s)/role/f"epoch-{epoch+1}.pt"
                    store.durable(p,lambda f:torch.save(dict(model=net.state_dict(),opt=opt.state_dict()),f))
                    store.freeze(saved,dict(path=str(p),sha256=r.train.sha(p),mean_loss=float(np.mean(losses))))
                gains=[];weights=[];changed=0;choices=0
                with torch.no_grad():
                    for i in held:
                        b=corpus[i];_,gain,w=objective(net,b,role)
                        if not torch.isfinite(w).all():raise ValueError("Nonfinite held trajectory ratio")
                        scores=net(b["x"],b["p"],b["ref"],role)
                        changed+=int((scores.argmax(1)!=b["ref"].argmax(1)).sum());choices+=len(scores)
                        gains.extend(gain.tolist());weights.extend(w.tolist())
                w=np.array(weights);a=np.array(gains);ess=float(w.sum()**2/(w@w))
                outcomes[role]=dict(raw_rank_gain=float(a.mean()),ess=ess,n=len(w),changed=changed,choices=choices,
                    root_gains=gains,mean_weight=float(np.mean(w)),max_weight=float(w.max()))
            delta=np.array(outcomes["bundle"]["root_gains"])-np.array(outcomes["single"]["root_gains"])
            boot=np.random.default_rng(s).choice(delta,(6000,len(delta))).mean(1)
            v=outcomes["bundle"]
            ready.append(v["raw_rank_gain"]>0 and delta.mean()>0 and v["ess"]>=.5*v["n"] and v["changed"]>=20)
            allresults[s]=dict(arms=outcomes,bundle_minus_single=float(delta.mean()),root_ci=np.quantile(boot,[.025,.975]).tolist())
        store.freeze(OUT/"offline-results.json",dict(by_seed=allresults,eligible_for_normal=bool(all(ready))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["register","train"])
    main(parser.parse_args().mode)
