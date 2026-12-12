"""Learn a two-turn recruit option conditioned on a real, already visible pair of shop minions."""
import argparse
from collections import Counter
from pathlib import Path

import measure_recruit_pair_goals37 as source
import train_postpayment_ppo37 as policy

OUT,RUN=source.OUT,source.RUN
np,torch,L=policy.np,policy.torch,policy.L
mid,fit,mix,store,r=policy.mid,policy.fit,policy.mix,policy.store,policy.r
ROLES=("unrelated","requested")
EPOCHS=10
FAMILIES=torch.from_numpy(fit.families()).long()


def protocol():
    if not source.read(OUT/"coverage.json")["eligible"]:
        raise ValueError("Insufficient historical assembly sequences")
    store.freeze(OUT/"learning-protocol.json",dict(code=r.train.sha(Path(__file__)),
        eval_code=r.train.sha(Path(__file__).with_name("evaluate_recruit_pair_goals37.py")),
        coverage=r.train.sha(OUT/"coverage.json"),source=r.train.sha(source.DATA/"data-lock.json"),
        menu=policy.mix.read(fit.OUT/"locked.json"),clones={s:mix.read(fit.offline.receipt(s,"bc",fit.offline.ACTOR))["checkpoint"] for s in source.SEEDS},
        examples="Use earliest successful two-round menu per fitting native opening, at most one window per original "
        "root. Uniformly choose an accomplished pair if several. Matched control is given a uniform feasible pair "
        "drawn independently of which succeeded; retain accidental matches. Same successful native actions in both roles. "
        "Uniformly subsample up to 64 distinct elective decisions across current and next turn at each start. Equal "
        "weight per original root. Includes non-goal buys, rearrangements, freeze, sale and timing decisions. "
        "Post-purchase qualification, ranks and paid outcomes never select the actual goal. Hindsight outcomes are "
        "training-only. They cannot show an effect of requesting an arbitrary pair in a new shop.",
        network="Each arm starts at same original full-menu history policy, with zero-initialized learned residual "
        "scores for all 245 actions. Symmetric goals, no instance IDs. State includes visible global and own zone "
        "summaries and the count of goal types on board, hand or shop. Action records whether its own visible source "
        "or target matches the goal and where both types are currently available. 32-unit MLP emits 16 family "
        "scores and 8 action-relation coefficients per family. Rescore full legal set through T+1; return to frozen "
        "parent at first T+2 observation. No forced economic decision in either learned arm. Same public causal "
        "repeated-menu reference, fixed capacity 32. Ten epochs AdamW .001 wd .001, norm 1.5, root-equal action "
        "NLL plus .03 KL(reference||option), bounded 8*tanh(residual/8), minibatch 256. Save each full epoch and "
        "optimizer. Fixed endpoints, no model choice on predictive metrics.",
        test="Four arms (fixed natural, simple buy/play, unrelated goal training, requested goal training); 1024 new "
        "normal full-native openings per seed from 185 training sources. One preassigned T4..10 per root, first "
        "eligible ordinary menu, uniformly choose a feasible pair before the future. All arms share turn, entire "
        "prefix and assigned pair; no offer implies no changes. Buy/play control prioritizes any requested type "
        "absent from visible board/hand when legally buyable, then plays a requested hand type not already fielded "
        "using highest base logit, otherwise parent. Stop both at T+2. Report all real ranks, first/top4/eighth, "
        "natural payments, same-entity utilization, actual acquisitions, missing T+2, and assembly. Primary binary "
        "is both printed types bought through T+1 and on same first observed elective ordinary T+2 board, zeros for "
        "unreached/unfinished goals. This is a skill under an explicitly assigned research goal, not free play.",
        gate="Each seed >=128 assigned and >=20 actual completed requested goals. Each requested learner improves "
        "all-opening completion rate over BOTH natural and same-budget unrelated policy. Equal-seed gains >=.035 vs "
        "each with lower bound positive in 98.33% opening bootstrap; lower bound >=-.04 vs simple buy/play. Each "
        "seed's requested mean rank no worse than natural by >.20. Only a pass permits learning when and which "
        "goal to pursue for terminal rank, with abstention. No promotion on completion frequency. Do not relax "
        "the gate if the simple policy matches or beats the learned one. No sealed or 40-source reads."))


def state_features(f,ids,goal,start,base):
    """Use both goal IDs only as set membership; swapping them leaves every input identical."""
    bid,hid,sid,cid=(base[source.slots(ids[None],z)[0]] for z in ("board","hand","shop","choice"))
    owned,hand,market=(set(x)-{0} for x in (bid,hid,sid))
    goals=set(goal)
    t=round(float(f[0])*20)
    ctx=np.array([1.,t/10,t-start,f[1],f[3],f[5],f[6],f[7],f[10],f[11],
        np.count_nonzero(bid)/7,np.count_nonzero(hid)/10,len(goals&owned)/2,len(goals&hand)/2,
        len(goals&market)/2,len(goals&(hand|owned))/2],np.float32)
    a=np.zeros(L.N_ACTIONS,np.int32)
    b=np.zeros_like(a)
    a[L.A_BUY:L.A_SELL]=sid
    a[L.A_SELL:L.A_ACTIVATE]=bid
    a[L.A_ACTIVATE:L.A_CHOOSE]=bid
    a[L.A_CHOOSE:L.A_PLAY]=cid
    a[L.A_PLAY:L.A_MAGNETIZE]=np.repeat(hid,L.N_POS)
    a[L.A_MAGNETIZE:L.A_MOVE]=np.repeat(hid,L.N_BOARD)
    b[L.A_MAGNETIZE:L.A_MOVE]=np.tile(bid,len(hid))
    a[L.A_MOVE+1:]=np.repeat(bid,L.N_BOARD)[1:]
    b[L.A_MOVE+1:]=np.tile(bid,L.N_BOARD)[1:]
    marks=np.zeros(L.N_ACTIONS,np.uint8)
    for g,mate in ((goal[0],goal[1]),(goal[1],goal[0])):
        flags=(1 | (4 if g not in owned else 0) | (8 if mate in owned else 0)
               | (16 if g in hand else 0) | (32 if mate in market else 0)
               | (64 if mate in hand else 0) | (128 if g in owned else 0))
        marks[a==g]|=flags
        marks[b==g]|=2
    return ctx,marks


class Option(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core=torch.nn.Sequential(torch.nn.Linear(16,32),torch.nn.SiLU(),torch.nn.Linear(32,16*9))
        torch.nn.init.zeros_(self.core[-1].weight)
        torch.nn.init.zeros_(self.core[-1].bias)
        self.register_buffer("family",FAMILIES.clone())
        self.register_buffer("bits",1<<torch.arange(8,dtype=torch.int32))

    def forward(self,reference,ctx,marks):
        weights=self.core(ctx).reshape(-1,16,9)[:,self.family]
        bits=(marks.int().unsqueeze(-1).bitwise_and(self.bits)!=0).float()
        delta=weights[:,:,0]+(weights[:,:,1:]*bits).sum(-1)
        return reference+8*(delta/8).tanh()


def materialize(seed,i,base,weights,lock):
    idx=source.DATA/str(seed)/f"data-{i:03}.json"
    if source.digest(idx)!=lock["data"][f"{seed}-{i}"]:
        raise ValueError("Original native receipt changed")
    rec=source.read(idx)
    captured=source.read(OUT/str(seed)/f"block-{i:03}.json")
    if captured["source"]!=source.digest(idx):
        raise ValueError("Goal capture uses different original native data")
    ref=captured["file"]
    rows=source.archive(Path(ref["path"]),ref["sha256"])
    windows={}
    for v in rows:
        if v["acquired_and_fielded"]:
            windows.setdefault(v["lane"],v)
    ref=rec["files"]["actor"]
    path=Path(ref["path"])
    fit.offline.checked(path,ref["sha256"])
    with np.load(path,allow_pickle=False) as d:
        f,ids,packed,hero,action,at,lane=(d[k] for k in ("f","ids","mask","hero","action","at","lane"))
    turns=np.rint(f[:,0]*20).astype(int)
    rows,prev,features,marks,tags=[],[],[],[],[]
    for h,w in windows.items():
        if w["root"]!=rec["ids"][h]:
            raise ValueError("Different underlying native game")
        rng=np.random.default_rng([seed,i,h,60821])
        requested=w["acquired_and_fielded"][rng.integers(len(w["acquired_and_fielded"]))]
        unrelated=w["offered"][np.random.default_rng([seed,i,h,59853]).integers(len(w["offered"]))]
        opts=np.flatnonzero((lane==h)&(at>=w["at"])&(turns<=w["turn"]+1))
        keep=set(rng.choice(opts,min(64,len(opts)),replace=False))
        if not keep:
            raise ValueError("Empty assembly window")
        seen={}
        for j in np.flatnonzero((lane==h)&(turns>=w["turn"])&(turns<=w["turn"]+1)):
            sig=(int(turns[j]),fit.signature(f[j],ids[j],packed[j],hero[j]))
            counts=seen.setdefault(sig,Counter())
            if j in keep:
                visit=np.zeros(L.N_ACTIONS,np.uint8)
                for k,n in counts.items():visit[k]=n
                vals=[state_features(f[j],ids[j],q,w["turn"],base) for q in (unrelated,requested)]
                bits,swapped=state_features(f[j],ids[j],requested[::-1],w["turn"],base)
                if not np.array_equal(bits,vals[1][0]) or not np.array_equal(swapped,vals[1][1]):
                    raise ValueError("Goal ordering changed inputs")
                features.append([v[0] for v in vals]);marks.append([v[1] for v in vals])
                rows.append(j);prev.append(visit);tags.append(h)
            counts[int(action[j])]+=1
    ix=np.asarray(rows,int)
    reference=[]
    clone,head=weights
    with torch.inference_mode():
        for k in range(0,len(ix),32):
            take=ix[k:k+32]
            fields=(f[take],ids[take].astype(np.int64),np.unpackbits(packed[take],axis=1,count=L.N_ACTIONS).astype(bool),hero[take].astype(np.int64))
            z=policy.fixed(clone,*(torch.from_numpy(v) for v in fields))
            score=policy.fixed(head,z,torch.from_numpy(np.stack(prev[k:k+32])),torch.from_numpy(np.stack([fit.context(f[j]) for j in take])))
            reference.append(score.numpy())
    if not reference:
        return None
    return dict(ref=np.concatenate(reference),ctx=np.asarray(features,np.float32),marks=np.asarray(marks,np.uint8),
                action=action[ix].astype(np.int64),root=np.asarray(rec["ids"],np.uint64)[tags])


def train_seed(seed,data):
    roots,group=np.unique(data.pop("root"),return_inverse=True)
    mass=1/np.bincount(group)[group];mass/=mass.mean()
    d={k:torch.from_numpy(v) for k,v in data.items()}
    w=torch.from_numpy(mass.astype(np.float32))
    for side,role in enumerate(ROLES):
        torch.manual_seed(seed+571)
        model=Option()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        for ep in range(1,EPOCHS+1):
            if policy.base.paused():return
            dest=OUT/str(seed)/role/f"epoch-{ep:02}.json"
            if dest.exists():
                if ep<EPOCHS and not (dest.parent/f"epoch-{ep+1:02}.json").exists():
                    ref=mix.read(dest)["checkpoint"];p=Path(ref["path"]);fit.offline.checked(p,ref["sha256"])
                    st=torch.load(p,map_location="cpu",weights_only=True)
                    if (st["seed"],st["role"],st["epoch"],st["design"])!=(seed,role,ep,r.train.sha(OUT/"learning-protocol.json")):
                        raise ValueError("Unmatched goal-conditioned optimizer checkpoint")
                    model.load_state_dict(st["model"]);opt.load_state_dict(st["optimizer"])
                continue
            batches=np.array_split(np.random.default_rng([seed,ep,31831]).permutation(len(w)),int(np.ceil(len(w)/256)))
            scores=[]
            for selected in batches:
                ix=torch.from_numpy(selected)
                z=d["ref"][ix]; lp=model(z,d["ctx"][ix,side],d["marks"][ix,side]).log_softmax(1)
                if ep==1 and not scores and (lp-z.log_softmax(1)).abs().max().item()!=0:
                    raise ValueError("New option changed the untrained policy")
                nll=-lp.gather(1,d["action"][ix,None]).flatten()
                q=z.log_softmax(1)
                loss=((nll+.03*(q.exp()*(q-lp)).sum(1))*w[ix]).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
                opt.step();scores.append((float(loss.detach()),float(grad)))
            path=RUN/str(seed)/role/f"epoch-{ep:02}.pt"
            store.durable(path,lambda fd:torch.save(dict(seed=seed,role=role,epoch=ep,
                model=model.state_dict(),optimizer=opt.state_dict(),design=r.train.sha(OUT/"learning-protocol.json")),fd))
            store.freeze(dest,dict(roots=len(roots),rows=len(w),steps=len(scores),loss_grad=np.mean(scores,axis=0).tolist(),
                checkpoint=dict(path=str(path),sha256=r.train.sha(path))))


def run():
    cat=policy.order.study.inputs()[1]
    lock=source.read(source.DATA/"data-lock.json")
    base=source.catalog()
    for s in source.SEEDS:
        if all((OUT/str(s)/role/f"epoch-{EPOCHS:02}.json").exists() for role in ROLES):
            continue
        weights=mid.actors(cat,s)
        parts=[]
        for i in range(1,129):
            if not i%8:continue
            if policy.base.paused():return
            d=materialize(s,i,base,weights,lock)
            if d is not None:parts.append(d)
        merged={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
        del parts
        train_seed(s,merged)
        del merged
        if policy.base.paused():return
    store.freeze(OUT/"locked.json",{f"{s}/{role}":mix.read(OUT/str(s)/role/f"epoch-{EPOCHS:02}.json")["checkpoint"]
                                    for s in source.SEEDS for role in ROLES})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","train"))
    args=p.parse_args()
    torch.set_num_threads(1)
    with mix.research.run_lock(OUT):
        protocol()
        if args.mode=="train":run()
