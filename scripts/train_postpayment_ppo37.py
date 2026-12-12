"""Learn a full native continuation after the incumbent's own first gold payment."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path
import time
from unittest.mock import patch

import measure_postpayment_credit37 as evidence

mid,base,exam,fit,order,store,r,c,mix=evidence.mid,evidence.base,evidence.exam,evidence.fit,evidence.order,evidence.store,evidence.r,evidence.c,evidence.mix
np,torch,L=evidence.np,evidence.torch,evidence.L
OUT,RUN=mid.OUT.parent/"postpayment-ppo-v1",mid.RUN.parent/"postpayment-ppo-v1"
KEYS={19001:1399735037,29003:1409735037}
ROLES=("public","sibling")
END,DRAWS=160,2048


def protocol():
    if not mix.read(evidence.OUT/"results.json")["qualifies"]:
        raise ValueError("Insufficient variance or winning-root evidence")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),assessor=r.train.sha(Path(__file__).with_name("evaluate_postpayment_ppo37.py")),
        qualification=r.train.sha(evidence.OUT/"results.json"), actors=mix.read(fit.OUT/"locked.json"),
        clones={s:mix.read(fit.offline.receipt(s,"bc",fit.offline.ACTOR))["checkpoint"] for s in KEYS},
        native=order.study.repair.NEW,bank=r.train.sha(c.direct.pilot.DATA/"banks/train.json"),keys=KEYS,updates=END,draws=DRAWS,
        training="Per update and independent seed, four independent policy streams on 32 new ordinary shared native openings, in each of "
                 "two arms. Before first elective upgrade charging the wallet, use the frozen warm full-legal menu policy. Subsequent "
                 "elective decisions sample the entire trainable native policy and fixed menu-history head. Initial suffix equals warm. "
                 "Reference prefix is never forced. Use fixed inference batch size 32 for each component, with repeated current rows "
                 "only as padding, for reproducible near-ties. The original variable-batch warm and the fixed-batch warm are BOTH controls. "
                 "Record every full learner terminal, unopened suffix, native fee amount, decision trace and source schedule. "
                 "Siblings must exactly agree on the prefix, source at overlapping seat/turn and first real gold payment.",
        optimizer="Per arm original terminal utility (4.5-rank+2.1*first)/4 and categorical public critic. Ordinary MC advantage "
                  "U_i-V_i(t) vs U_i-V_i(t)-mean_other(U_j-V_j(first suffix decision)). The baseline never includes the "
                  "trajectory's own outcome. All enabled native actions can be changed after payment; no increase in upgrade reward. "
                  "One uniform draw of 2048 suffix decisions without replacement when possible, otherwise all observed once and "
                  "fill with replacement. Equal root-weighted trajectory-sum gradient estimated by multiplying sampled average "
                  "by all elective suffix steps/(128*32). PPO ratio clip .15, entropy .002, rank cross-entropy .20, gradient "
                  "norm 1, eight minibatches of 256, new AdamW .00012 wd .0002. Fixed 160 updates per arm. No selection "
                  "by intermediate performance. Snapshot complete learned operator, optimizer and indexed next RNG keys.",
        screen="Lock all four final endpoints before 1024 shared new normal openings per seed, 1419735037+64*i. "
               "Report both new controls and both candidates, all ranks, paid/free, higher-tier same-instance fielding, "
               "postpayment activity, cost and near-tie path differences vs original warm. Same anchored prefixes across "
               "fixed-batch candidates and fixed-batch control; no forced action or search at evaluation. Predeclare five rank "
               "contrasts: each learner vs each warm, sibling vs public. 20000 matched opening bootstrap, 99% intervals. "
               "A method must improve over both warm controls in both seeds, both pooled gains >=.10 with lower>0; each seed "
               ">=1 first and no fewer than either warm, top4/eighth within 2pp of both, >=32 paid and >=16 higher-tier fielded. "
               "Claim incremental sibling benefit only with positive per-seed points and joint >=.05 with lower>0 vs public. "
               "If both methods qualify use public unless sibling meets this last criterion. Development only; qualifying route "
               "still requires comparison with both original parents and matched-budget protocols before formal acceptance."))


def fixed(module,*xs):
    n=len(xs[0])
    if n==32:return module(*xs)
    if not 0<n<32: raise ValueError("Invalid native inference batch")
    padded=[torch.cat((v,v[:1].expand(32-n,*v.shape[1:]))) for v in xs]
    return module(*padded)[:n]


class Operator(torch.nn.Module):
    def __init__(self,warm):
        super().__init__()
        self.warm=warm.requires_grad_(False)
        self.learner=deepcopy(warm).requires_grad_(True)
        self.after=None

    def forward(self,*xs):
        if self.after.all():return fixed(self.learner,*xs)
        if not self.after.any():return fixed(self.warm,*xs)
        return torch.where(self.after[:,None],fixed(self.learner,*xs),fixed(self.warm,*xs))


class FixedHead(torch.nn.Module):
    def __init__(self,head):
        super().__init__()
        self.head=head.requires_grad_(False)

    def forward(self,*xs):
        return fixed(self.head,*xs)


class Collector(evidence.Suffix):
    def __init__(self,net,head,s,key,copy,train):
        super().__init__(net,FixedHead(head),s,key,copy,None,{})
        self.collect=train
        self.tape={k:[] for k in ("f","ids","mask","hero","seen","lp","a","v","lane")}
        self.prefix_hashes=[hashlib.sha256() for _ in range(32)]

    def bind(self,orig,env,seats,live):
        if not self.origins:
            self.origins={h:c.orjson.loads(env.save(h))["game"]["seed"] for h in range(32)}
        return super().bind(orig,env,seats,live)

    def forward(self,f,ids,mask,hero):
        lanes=np.asarray(self.slots)//8
        window=np.array([self.fees[h] is not None for h in lanes])
        self.clone.after=torch.from_numpy(window)
        z=exam.MenuPolicy.forward(self,f,ids,mask,hero)
        lp=z.log_softmax(1)
        actions=lp.argmax(1).numpy().copy()
        for j in np.flatnonzero(~window):
            h=lanes[j]
            self.prefix_hashes[h].update(fit.signature(f[j].numpy(),ids[j].numpy(),np.packbits(mask[j].numpy()),hero[j].numpy()))
        ix=np.flatnonzero(window)
        if len(ix):
            post=lanes[ix]
            self.counts[post]+=1
            if self.collect:
                noise=np.stack([self.rngs[h].gumbel(size=L.N_ACTIONS) for h in post])
                actions[ix]=(lp[ix].numpy()+noise).argmax(1)
                v=(fixed(self.clone.learner.value,f[ix]).softmax(1)@base.UTILITY).numpy()
                seen=np.zeros((len(ix),L.N_ACTIONS),dtype=np.uint8)
                for k,j in enumerate(ix):
                    for a,count in self.previous[j].items(): seen[k,a]=count
                    if self.initial_value[post[k]] is None:self.initial_value[post[k]]=float(v[k])
                for k,a in dict(f=f[ix].numpy(),ids=ids[ix].numpy(),mask=mask[ix].numpy(),hero=hero[ix].numpy(),
                                seen=seen,lp=lp[ix,actions[ix]].numpy(),a=actions[ix],v=v,lane=post).items():
                    self.tape[k].append(a)
        self.proposed=actions.copy()
        return torch.zeros_like(z).scatter_(1,torch.from_numpy(actions[:,None]),1.)


def play(field,cat,net,head,s,key,copy,train):
    ctl=Collector(net,head,s,key,copy,train)
    with ExitStack() as stack:
        if not train:
            units=stack.enter_context(exam.assess.pay.track_deployments(cat))
            caps=stack.enter_context(exam.assess.assess.count_native_caps())
        stack.enter_context(patch.object(c,"observation",partial(ctl.bind,c.observation)))
        stack.enter_context(patch.object(c,"step",partial(ctl.advance,c.step)))
        rows,cost,_=base.play(order.study.engine,field,ctl,key,32,False,s)
    for h,g in enumerate(rows):
        g.update(first_fee=ctl.fees[h],prefix_hash=ctl.prefix_hashes[h].hexdigest(),suffix_elective=int(ctl.counts[h]),v0=ctl.initial_value[h])
        if not train:g.update(acquisitions=list(units[h].values()),cap_closes=caps[h])
    tape={k:np.concatenate(v) for k,v in ctl.tape.items()} if train and ctl.tape["a"] else {}
    return rows,cost,tape


def prefix(g):
    f=g["first_fee"]
    return (g["native_seed"],f,g["prefix_hash"],g["actions"][:f["at"]+1] if f else g["actions"],None if f else g["placement"])


def panel(field,cat,net,head,s,key,role):
    blocks,tapes=[],[]
    cost={}
    for j in range(4):
        rows,used,tape=play(field,cat,net,head,s,key,j,True)
        if blocks and list(map(prefix,blocks[0]))!=list(map(prefix,rows)):
            raise ValueError("Paired paths left the common prepayment decisions")
        blocks.append(rows);tapes.append(tape)
        for k,v in used.items(): cost[k]=cost.get(k,0)+v
    base.source_parity({j:[g] for j,g in enumerate(blocks)})
    ranks=np.array([[g["placement"]-1 for g in rows] for rows in blocks])
    u=base.UTILITY.numpy()[ranks]
    v0=np.array([[g["v0"] if g["v0"] is not None else np.nan for g in rows] for rows in blocks])
    absent=np.isnan(v0[0])
    if not (np.isnan(v0)==absent).all() or (np.ptp(v0[:,~absent],axis=0)>1e-5).any():
        raise ValueError("Initial critic variation across identical suffix observations")
    residual=np.where(absent,0,u-v0)
    other=(residual.sum(0)-residual)/3
    for j,part in enumerate(tapes):
        if not part:continue
        lane=part["lane"]
        part["rank"]=ranks[j,lane]
        part["adv"]=(u[j,lane]-part["v"]-(other[j,lane] if role=="sibling" else 0)).astype(np.float32)
    tapes=[part for part in tapes if part]
    if not tapes:raise ValueError("No suffix actions in a full PPO update")
    batch={k:torch.from_numpy(np.concatenate([part[k] for part in tapes])) for k in tapes[0]}
    return blocks,cost,batch


def update(net,head,opt,batch,key):
    n=len(batch["a"])
    rng=np.random.default_rng([key,149771])
    ix=rng.permutation(n)[:DRAWS]
    if n<DRAWS:ix=rng.permutation(np.r_[ix,rng.choice(n,DRAWS-n)])
    a={k:v[torch.from_numpy(ix)] for k,v in batch.items()}
    groups=torch.arange(DRAWS).split(256)
    def probs(j):
        f=a["f"][j]
        z=net.learner(f,a["ids"][j],a["mask"][j],a["hero"][j])
        ctx=torch.stack((torch.ones_like(f[:,0]),(20*f[:,0]).round()>=8,(10*f[:,7]).round()>=3),1).float()
        lp=head(z,a["seen"][j],ctx).log_softmax(1)
        return lp,lp.gather(1,a["a"][j,None]).flatten()
    with torch.no_grad():
        err=max((probs(j)[1]-a["lp"][j]).abs().max().item() for j in groups)
    if err>.001: raise ValueError(f"PPO and sampled probabilities disagree: {err}")
    norms=[]
    for j in groups:
        lp,chosen=probs(j)
        ratio=(chosen-a["lp"][j]).exp()
        adv=a["adv"][j]
        pg=-torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()*(n/(128*32))
        ce=torch.nn.functional.cross_entropy(net.learner.value(a["f"][j]),a["rank"][j])
        loss=pg+.20*ce+.002*(lp.exp()*lp).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.learner.parameters(),1.)
        if not torch.isfinite(grad):raise ValueError("Nonfinite postpayment gradient")
        opt.step()
        norms.append(float(grad))
    return dict(available=n,draws=DRAWS,unique=len(np.unique(ix)),preupdate_error=err,mean_gradient=float(np.mean(norms)),
                paid_after_first=int(((a["a"]==L.A_UPGRADE)&(a["f"][:,11]>0)).sum()),winner_samples=int((a["rank"]==0).sum()))


def index(s,role,i):
    return OUT/str(s)/role/f"update-{i:03}.json"


def restore(cat,s,role,i):
    warm,head=mid.actors(cat,s)
    net=Operator(warm).eval();head.requires_grad_(False)
    opt=torch.optim.AdamW(net.learner.parameters(),lr=.00012,weight_decay=.0002)
    if i:
        ref=mix.read(index(s,role,i))["checkpoint"];p=Path(ref["path"]);fit.offline.checked(p,ref["sha256"])
        state=torch.load(p,map_location="cpu",weights_only=True)
        if (state["s"],state["role"],state["i"],state["next_key"],state["design"])!=(s,role,i,KEYS[s]+128*(i+1),r.train.sha(OUT/"protocol.json")):
            raise ValueError("Wrong postpayment training state")
        net.learner.load_state_dict(state["learner"]);opt.load_state_dict(state["optimizer"])
    return net,head,opt


def run():
    field,cat,_,_=order.study.inputs(); models={}
    for i in range(0,END+1):
        for s in KEYS:
            shared=None
            for role in ROLES:
                if base.paused():return
                dst=index(s,role,i) if i else OUT/str(s)/role/"engineering.json"
                if dst.exists():
                    old=mix.read(dst)["prefix_digest"]
                    if shared is not None and old!=shared:raise ValueError("Different earlier arm prefix")
                    shared=old
                    continue
                if (s,role) not in models or not i:models[s,role]=restore(cat,s,role,max(0,i-1))
                net,head,opt=models[s,role]
                key=KEYS[s]+128*i
                start=time.monotonic()
                parity=None
                if not i and role=="public":
                    fixture_key=mid.prior.KEYS[0]
                    full,used,_=play(field,cat,net,head,s,fixture_key,0,False)
                    direct,control_cost=exam.play(field,cat,FixedHead(net.warm),FixedHead(head),fixture_key,s)
                    ref=mix.read(mid.prior.OUT/"exact-inference"/str(s)/"natural"/f"{fixture_key}.json")
                    fit.offline.checked(Path(ref["path"]),ref["sha256"])
                    original=c.read_gz(Path(ref["path"]))["rows"]
                    for a,b in zip(full,direct,strict=True):
                        if any(a[k]!=b[k] for k in ("actions","placement","upgrades","acquisitions","cap_closes","sources")):
                            raise ValueError("Initial postpayment learner differs from direct fixed-batch incumbent")
                    parity=dict(roots=len(full),cost=used,control_cost=control_cost,
                                exact_fixed=len(direct),variable_batch_path_differences=sum(a["actions"]!=b["actions"] for a,b in zip(full,original,strict=True)))
                blocks,cost,data=panel(field,cat,net,head,s,key,role)
                digest=hashlib.sha256(json.dumps([prefix(g) for g in blocks[0]],sort_keys=True).encode()).hexdigest()
                if shared is not None and shared!=digest: raise ValueError("Baseline arms had different prepayment actions")
                shared=digest
                metrics=update(net,head,opt,data,key)
                del data
                if not i:
                    if metrics["mean_gradient"]<=0:raise ValueError("No suffix gradient")
                    store.freeze(dst,dict(prefix_digest=digest,cost=cost,greedy_parity=parity,metrics=metrics,discarded=True))
                    del models[s,role]
                    continue
                tape=RUN/str(s)/role/f"update-{i:03}.json.gz"
                sha=c.gzip_write(tape,blocks)
                path=tape.with_suffix("").with_suffix(".pt")
                store.durable(path,lambda fd:torch.save(dict(s=s,role=role,i=i,next_key=KEYS[s]+128*(i+1),
                    design=r.train.sha(OUT/"protocol.json"),learner=net.learner.state_dict(),optimizer=opt.state_dict()),fd))
                store.freeze(dst,dict(s=s,role=role,i=i,key=key,metrics=metrics,cost=cost,seconds=time.monotonic()-start,
                    prefix_digest=digest,paid_origins=sum(g["first_fee"] is not None for g in blocks[0]),
                    first_origins=sum(any(rows[h]["placement"]==1 and rows[h]["first_fee"] for rows in blocks) for h in range(32)),
                    checkpoint=dict(path=str(path),sha256=r.train.sha(path)),trajectory=dict(path=str(tape),sha256=sha)))
                print(i,s,role,metrics,flush=True)
    store.freeze(OUT/"locked.json",{f"{s}/{role}":mix.read(index(s,role,END))["checkpoint"] for s in KEYS for role in ROLES})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","train"))
    mode=parser.parse_args().mode
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
        protocol()
        if mode=="train":run()
