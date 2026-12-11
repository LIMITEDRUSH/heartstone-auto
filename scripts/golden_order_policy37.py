"""Learn two public state-dependent decisions around a naturally held golden minion."""
import qualify_golden_investment_order37 as support

np,L=support.np,support.L
ARMS=("parent","pay_base","pay_play","play_base","play_pay","play_other","play_hold_turn")


def choose_head(weights, key, x):
    w=np.asarray(weights[key])
    estimate=float(w @ np.asarray(x[:len(w)]))
    if not np.isfinite(estimate):
        raise ValueError("Non-finite public decision estimate")
    return estimate


def first_decision(weights,x,original):
    gain=choose_head(weights,"first",x)
    return original if abs(gain)<=.05 else int(gain>0)


def second_decision(weights,first,state):
    if state is None or not state["available"]:
        return "base"
    gain=choose_head(weights,"after_pay" if first else "after_play",state["x"])
    if first:
        return "play" if gain>.05 else "base"
    return "base" if abs(gain)<=.05 else "pay" if gain>0 else "other"


def public_context(f,z,paid,body):
    board=f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
    sh=f[slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
    pay=z[L.A_UPGRADE]
    other=np.concatenate((z[:L.A_UPGRADE],z[L.A_UPGRADE+1:])).max()
    gap=float(np.clip(pay-other,-4,4))/4 if np.isfinite(pay) and np.isfinite(other) else -1.
    return [1.,float((20*f[0]-7)/4),float(6*f[10]/4),float(f[5]+.5*f[6]),float(f[7]),
         float(f[11]),float(f[7]-f[11]),float(paid),float(board[:,0].mean()),float(f[34]),
         float(np.log1p(10*board[:,1:3].sum())/6),float(body),float(sh[:,1].sum()/8),gap]


class Policy:
    def __init__(self,expert,n,reward,arm,weights=None):
        self.expert,self.reward,self.arm,self.weights=expert,reward,arm,weights
        self.steps=np.zeros(n,int);self.paid=np.zeros(n,bool)
        self.roots=[None]*n;self.seconds=[None]*n
        self.first=np.full(n,-1,int);self.completed=np.zeros(n,bool)
        self.witness=[None]*n;self.hold_events=np.zeros(n,int)

    def __call__(self,f,ids,raw,lanes):
        base=self.expert(f,ids,raw,lanes)
        out=base.copy(); actual=base.argmax(1)
        turns=np.rint(20*f[:,0]).astype(int)
        keys=ids[:,slice(*L.C["hand"])]
        hands=f[:,slice(*L.F["hand"])].reshape(len(f),L.N_HAND,L.ITEM_F)
        fresh=np.array([self.roots[i] is None for i in lanes])
        ix=np.flatnonzero(fresh&(turns>=4)&(turns<=12))
        if len(ix):
            allowed,golden=support.offers(f[ix],keys[ix],base[ix])
            for k in np.flatnonzero(allowed):
                j=ix[k];lane=lanes[j];a=int(golden[k]);pos=support.hand_slot(a)
                original=int(actual[j]==L.A_UPGRADE)
                body=float(np.log1p(10*hands[j,pos,10:12].sum())/5)
                x=public_context(f[j],base[j],self.paid[lane],body)
                self.roots[lane]=dict(step=int(self.steps[lane]),turn=int(turns[j]),tier=int(round(6*f[j,10])),
                    price=int(round(10*f[j,11])),original=original,play=a,card=int(keys[j,pos]),body=body,
                    prior_paid=bool(self.paid[lane]),x=x,public=support.c.array_sha(f[j]),
                    menu=support.c.array_sha(ids[j]),legal=support.c.array_sha(np.isfinite(base[j])))
                first=first_decision(self.weights,x,original) if self.weights is not None else (
                      original if self.arm=="parent" else int(self.arm.startswith("pay_")))
                actual[j]=L.A_UPGRADE if first else a
                self.first[lane]=first
        for j in np.flatnonzero(~fresh):
            lane=lanes[j];root=self.roots[lane];t=turns[j]
            if t!=root["turn"] or not f[j,L.F["pending"][0]]:
                continue
            z=base[j];first=self.first[lane]
            if not self.completed[lane]:
                self.completed[lane]=True
                option=None
                if first:
                    slot=np.flatnonzero((keys[j]==root["card"])&(hands[j,:,1]>0)&(hands[j,:,14]>0))
                    if len(slot)==1:
                        h=int(slot[0]); aa=np.r_[np.arange(L.A_PLAY+h*L.N_POS,L.A_PLAY+(h+1)*L.N_POS),
                            np.arange(L.A_MAGNETIZE+h*L.N_BOARD,L.A_MAGNETIZE+(h+1)*L.N_BOARD)]
                        ok=aa[np.isfinite(z[aa])]
                        if len(ok):
                            # Use exactly the earlier placement/target coordinate when still legal.
                            old=root["play"]
                            old_pos=(old-L.A_PLAY)%L.N_POS if old<L.A_MAGNETIZE else (old-L.A_MAGNETIZE)%L.N_BOARD
                            same=L.A_PLAY+h*L.N_POS+old_pos if old<L.A_MAGNETIZE else L.A_MAGNETIZE+h*L.N_BOARD+old_pos
                            option=int(same if same in ok else ok[z[ok].argmax()])
                else:
                    if (round(6*f[j,10])==root["tier"] and f[j,11]>0 and np.isfinite(z[L.A_UPGRADE])
                         and np.isfinite(np.delete(z,L.A_UPGRADE)).any()):
                        option=L.A_UPGRADE
                state=dict(step=int(self.steps[lane]),available=option is not None,option=option,base=int(actual[j]),
                    price=int(round(10*f[j,11])),x=public_context(f[j],z,self.paid[lane],root["body"]),
                    public=support.c.array_sha(f[j]),menu=support.c.array_sha(ids[j]),legal=support.c.array_sha(np.isfinite(z)))
                self.seconds[lane]=state
                follow=second_decision(self.weights,first,state) if self.weights is not None else (
                     self.arm.split("_",1)[1] if self.arm!="parent" else "base")
                if option is not None:
                    if follow in ("play","pay"):
                        actual[j]=option
                    elif follow=="other":
                        alt=z.copy();alt[L.A_UPGRADE]=-np.inf
                        actual[j]=alt.argmax()
            if self.arm=="play_hold_turn" and actual[j]==L.A_UPGRADE and f[j,11]>0:
                alt=z.copy();alt[L.A_UPGRADE]=-np.inf
                if np.isfinite(alt).any():
                    actual[j]=alt.argmax();self.hold_events[lane]+=1
        for j,lane in enumerate(lanes):
            root=self.roots[lane]
            if root is None:
                continue
            step=int(self.steps[lane]); track=self.witness[lane]
            if track is not None and step==track["play_step"]+1:
                matches=np.flatnonzero(keys[j]==self.reward)
                if len(matches)==track["old_rewards"]+1:
                    tiers=np.rint(6*hands[j,matches,10]).astype(int).tolist()
                    remaining=tiers.copy()
                    for old in track["old_tiers"]:
                        if old in remaining:remaining.remove(old)
                    track["new_standard_reward_tier"]=remaining[0] if len(remaining)==1 else None
            h=support.hand_slot(actual[j])
            if (track is None and h is not None and turns[j]==root["turn"] and keys[j,h]==root["card"]
                    and hands[j,h,14]>0 and (keys[j]==root["card"]).sum()==1):
                matches=np.flatnonzero(keys[j]==self.reward)
                self.witness[lane]=dict(play_step=step,play=int(actual[j]),at_tier=int(round(6*f[j,10])),old_rewards=len(matches),
                    old_tiers=np.rint(6*hands[j,matches,10]).astype(int).tolist(),new_standard_reward_tier=None)
        changed=np.flatnonzero(actual!=base.argmax(1))
        if len(changed):
            if not np.isfinite(base[changed,actual[changed]]).all():
                raise ValueError("Learned golden decision selected outside effective action support")
            out[changed,actual[changed]]=base[changed].max(1)+1.
        self.paid[lanes]|=(actual==L.A_UPGRADE)&(f[:,11]>0)
        self.steps[lanes]+=1
        return out
