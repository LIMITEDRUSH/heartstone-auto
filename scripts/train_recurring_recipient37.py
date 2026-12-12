"""Fit target and sale decisions for a recurring native attachment with matched full-game returns."""
import argparse
from pathlib import Path
from unittest.mock import patch

import measure_recurring_recipient37 as evidence

order,study,base,c,mix,store,r,np,L=evidence.order,evidence.study,evidence.base,evidence.c,evidence.mix,evidence.store,evidence.r,evidence.np,evidence.L
torch=order.torch
OUT=order.OUT.parent/"recurring-recipient-policy-v1"
RUN=order.RUN.parent/OUT.name
KEYS={19001:801735037,29003:811735037}
END=128
WIDTH=18


def protocol():
    if not mix.read(evidence.OUT/"results.json")["qualifies"]:
        raise ValueError("Missing actual multi-recipient and mixed sale evidence")
    store.freeze(OUT/"protocol.json",dict(code=r.train.sha(Path(__file__)),evidence=r.train.sha(evidence.OUT/"results.json"),
        native=study.repair.NEW,parents={s:mix.read(order.receipt(s,"whole",64))["checkpoint"] for s in KEYS},
        keys=KEYS,updates=END,held=[821735037+64*j for j in range(12)],
        scope="Two separately fit policy heads on frozen whole64 operators. In ordinary new unscaled 185-source "
        "openings all economics and all other actions remain autonomous. Only after the base actually chooses "
        "a friendly recipient of Reverber Drake, or commits to a legal sale on a board where a prior explicitly "
        "selected recipient can still be sold, rescore the alternatives of that operation. Never initiate a sale, "
        "buy a particular unit or require paying or keeping it. Track own previously chosen EID + printed card within "
        "lobby; feed only counts, public own card/board numbers and learned parent scores. Never use private opponent "
        "data, engine attachment identity, future rolls or an original win to choose actions. Explicit identity change "
        "ends tracking of that identity. Direct observations include aggregate visible attachment counts.",
        learning="128 ordered updates of 32 new native origins per seed. Pair a greedy parent and sampled operating "
        "head on the same exogenous native and source schedule. Other decisions greedy and identically decoded. "
        "For each operating decision exact gradient of .90 softmax + .10 uniform on eligible choices, using "
        "centered bounded public feature vectors. Behavior's prior is .25 of clipped relative parent log score "
        "for targets and .70 for sales. Natural raw placement gain +2.1 per changed first is a root-level return; "
        "independent parent return is an action-independent baseline given the opening. Sum scores within a root, "
        "average over all 32, include untouched and lost games. Adam .022 with norm-1 clipping, .002 coefficient "
        "shrinkage. No reward for selecting particular entities, accumulating attachments, selling or upgrading. "
        "Store both action trajectories, decisions, returns, RNG key/index and full optimizer state.",
        screen="Fixed update 128, greedy deployment (sampling removed). 384 common new normal openings for both "
        "training seeds with parent, target only, sale only and joint. Compare ranks, first/top4/eighth, paid and "
        "same-entity use. Each joint must actually change >=6 games, have positive rank gain vs parent and no "
        "loss in first count. Pooled gain >=.08 and lower paired-root 95% >0, at least 8 truly higher-tier "
        "paid/bought/fielded games per seed. This is a local development gate only. Conditional eligible stats "
        "diagnostic. No sealed sources or automatic wider promotion."))


def candidates(board, slots, original, history, cid, f):
    m=board[slots]
    body=np.maximum(0,board[:,1]+board[:,2])
    v=body[slots]
    logbody=np.log1p(v)/3
    marked=np.log1p(history)/2
    affinity=np.asarray([(cid==cid[j]).sum()-1 for j in slots])/6
    pot=np.maximum(m[:,9],m[:,10])
    relative=v/max(1.,float(body.max()))
    return np.column_stack((logbody,np.log1p(np.maximum(0,m[:,1]))/3,np.log1p(np.maximum(0,m[:,2]))/3,
        relative,m[:,4],m[:,5],np.log1p(np.maximum(0,m[:,6])),m[:,7],m[:,9],m[:,10],m[:,17],
        marked,relative*pot,marked*pot,marked*relative,marked*float(f[0]),affinity,original)).clip(-4,4)


def distribution(x,prior,w):
    score=prior+x@w
    p=np.exp(score-score.max()); p/=p.sum()
    return score,p,.9*p+.1/len(p)


class Controller(torch.nn.Module):
    def __init__(self,actor,cat,seed,key,role,weights):
        super().__init__()
        self.actor,self.role,self.weights=actor,role,weights
        self.drakes={v["cid"] for v in cat.cards.values() if v["id"]==evidence.DRAKE or v.get("normal_id")==evidence.DRAKE}
        self.streams=[np.random.default_rng([seed,key,h,3071]) for h in range(32)]
        self.history=[{} for _ in range(32)]
        self.events=[[] for _ in range(32)]
        self.grad=np.zeros((32,2,WIDTH))

    def bind(self,env,obs,own):
        self.env,self.obs=env,obs
        self.active=own[obs["action_mask"][own].sum(1)>1]

    def forward(self,f,ids,mask,hero):
        # Constant batch shape makes the paired decoder invariant to the number of live lanes.
        pad=torch.arange(32).clamp(max=len(f)-1)
        z=self.actor(f[pad],ids[pad],mask[pad],hero[pad])[:len(f)].clone()
        for j,a in enumerate(z.argmax(1).tolist()):
            slot=int(self.active[j]); h=slot//8
            hist=self.history[h]
            target=L.A_CHOOSE<=a<L.A_PLAY
            sale=L.A_SELL<=a<L.A_ACTIVATE
            if not (target or (sale and hist)):
                continue
            raw=self.obs["features"][slot]
            cid=self.obs["cards"][slot,slice(*L.C["board"])]
            if target and (not raw[L.F["pending"][0]+4] or not any(v-1 in self.drakes for v in cid)):
                continue
            player=evidence.owner(self.env,h)
            b=player["board"]
            eid=[v["eid"] for v in b]
            if target:
                prompt=player["pending"][-1].get("Target",{})
                src=prompt.get("cont",{}).get("Activate",{}).get("eid")
                if src not in eid or b[eid.index(src)]["card"] not in self.drakes:
                    continue
                actions=(torch.where(mask[j,L.A_CHOOSE:L.A_PLAY])[0]+L.A_CHOOSE).numpy()
                slots=[eid.index(prompt["options"][v-L.A_CHOOSE]) for v in actions]
            else:
                actions=(torch.where(mask[j,L.A_SELL:L.A_ACTIVATE])[0]+L.A_SELL).numpy()
                slots=(actions-L.A_SELL).tolist()
            if any(b[k]["card"]+1!=cid[k] for k in slots):
                raise ValueError("Current public slot and native entity index disagree")
            previous=np.array([hist.get((eid[k],int(cid[k])),0) for k in slots])
            if sale and not previous.any():
                continue
            opt=int(np.flatnonzero(actions==a)[0]); chosen=opt
            group=int(sale)
            if len(slots)>1 and self.role in ("sample","joint","sale" if sale else "target"):
                board=raw[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
                x=candidates(board,slots,actions==a,previous,cid,raw)
                x-=x.mean(0)
                scores=z[j,actions].detach().numpy().astype(float)
                prior=(.70 if sale else .25)*np.clip(scores-scores.max(),-8.,0.)
                logits,p,q=distribution(x,prior,self.weights[group])
                if self.role=="sample":
                    chosen=int(self.streams[h].choice(len(q),p=q))
                    self.grad[h,group]+=.9*p[chosen]/q[chosen]*(x[chosen]-p@x)
                else:
                    chosen=int(np.argmax(logits))
            action=int(actions[chosen]); loc=slots[chosen]
            if target:
                key=(eid[loc],int(cid[loc]))
                hist[key]=hist.get(key,0)+1
            if action!=a:
                z[j,action]=z[j].max()+1
            self.events[h].append(dict(turn=round(20*float(raw[0])),kind="sale" if sale else "target",
                parent=a,chosen=action,entity=eid[loc],card=int(cid[loc]),previous=int(previous[chosen]),
                alternatives=len(slots)))
        return z


def play(field,actor,cat,seed,key,role,w):
    ctl=Controller(actor,cat,seed,key,role,w)
    observe=c.observation
    def bind(env,seats,live):
        obs,own,moves=observe(env,seats,live)
        ctl.bind(env,obs,own)
        return obs,own,moves
    with patch.object(c,"observation",bind):
        rows,cost,_=base.play(study.engine,field,ctl,key,32,False,seed)
    for g,ev in zip(rows,ctl.events,strict=True):
        g["operations"]=ev
    return rows,cost,ctl.grad


def check_pairs(a,b):
    base.source_parity({"base":[a],"alternative":[b]})
    for u,v in zip(a,b,strict=True):
        if u["native_seed"]!=v["native_seed"]:
            raise ValueError("Unmatched opening")
        changed=any(e["parent"]!=e["chosen"] for e in v["operations"])
        if not changed and (u["actions"]!=v["actions"] or u["placement"]!=v["placement"]):
            raise ValueError("An untouched policy diverged")


def utility(rows):
    ranks=np.array([g["placement"] for g in rows])
    return -ranks+2.1*(ranks==1)


def receipt(s,i):
    return OUT/str(s)/f"update-{i:03}.json"


def fixture():
    x=np.array([[.8,.1],[-.2,1.1],[.4,-.6]])
    z=np.array([-.1,0.,-1.])
    w=np.array([.1,-.2])
    _,p,q=distribution(x,z,w)
    expected=.9*p[1]/q[1]*(x[1]-p@x)
    d=1e-5*np.eye(2)
    measured=np.array([(np.log(distribution(x,z,w+e)[2][1])-np.log(distribution(x,z,w-e)[2][1]))/2e-5 for e in d])
    if not np.allclose(expected,measured,atol=1e-8):
        raise ValueError("Mismatch in mixture score gradient")
    store.freeze(OUT/"gradient-fixture.json",dict(expected=expected.tolist(),finite_difference=measured.tolist()))


def train(field,cat):
    parent={s:order.restore(cat,s,"whole",64)[0].eval() for s in KEYS}
    for i in range(1,END+1):
        for s in KEYS:
            if base.paused():
                return
            dest=receipt(s,i)
            if dest.exists():
                continue
            state=mix.read(receipt(s,i-1))["state"] if i>1 else {}
            key=KEYS[s]+128*i
            if state and state["next_key"]!=key:
                raise ValueError("Mismatched resume key")
            w,m,v=(np.array(state[k]) if state else np.zeros((2,WIDTH)) for k in ("w","m","v"))
            normal,cost_a,_=play(field,parent[s],cat,s,key,"parent",w)
            sampled,cost_b,scores=play(field,parent[s],cat,s,key,"sample",w)
            check_pairs(normal,sampled)
            if i==1:
                zero,_,_=play(field,parent[s],cat,s,key,"joint",w)
                check_pairs(normal,zero)
                if any(a["actions"]!=b["actions"] for a,b in zip(normal,zero,strict=True)):
                    raise ValueError("Zero-initialized greedy endpoint changed the base action")
            advantage=utility(sampled)-utility(normal)
            direction=(scores*advantage[:,None,None]).mean(0)-.002*w
            direction/=max(1.,np.linalg.norm(direction))
            m=.9*m+.1*direction
            v=.999*v+.001*direction**2
            w+=.022*m/(1-.9**i)/(np.sqrt(v/(1-.999**i))+1e-8)
            if not np.isfinite(w).all():
                raise ValueError("Nonfinite actor update")
            tape=RUN/str(s)/f"games-{i:03}.json.gz"
            sha=c.gzip_write(tape,dict(parent=normal,sample=sampled))
            store.freeze(dest,dict(seed=s,i=i,key=key,cost=[cost_a,cost_b],tape=dict(path=str(tape),sha256=sha),
                changed=sum(any(e["chosen"]!=e["parent"] for e in g["operations"]) for g in sampled),
                sample_score_norm=np.linalg.norm(scores.sum(0),axis=1).tolist(),
                actual_utility_gain=float(advantage.mean()),direction_norm=float(np.linalg.norm(direction)),
                state=dict(w=w.tolist(),m=m.tolist(),v=v.tolist(),next_key=key+128)))
            print(s,i,round(float(advantage.mean()),3),flush=True)
    store.freeze(OUT/"locked.json",{s:r.train.sha(receipt(s,END)) for s in KEYS})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","train"))
    mode=cli.parse_args().mode
    protocol();fixture()
    if mode=="train":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT),base.p.replay.recover.deferred_opponent_discover(),order.native_support():
            field,cat,_,_=study.inputs()
            train(field,cat)
