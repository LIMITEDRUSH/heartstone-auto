"""Two-turn correlated exploration of legal native recruitment decisions."""
import collect_goal_recruit37 as data

np,L=data.np,data.L
TURNS=tuple(range(5,11))
MIX=(.20,.50,.80)
AXES=("invest_or_shop","cycle_or_keep")
ROLES=("persistent","independent")
LIMIT=3
TILT=.80
ACTION_AXES=np.zeros((L.N_ACTIONS,2),np.float64)
ACTION_AXES[[L.A_UPGRADE,L.A_REFRESH],0]=1.
ACTION_AXES[L.A_BUY:L.A_SELL,0]=-1.
ACTION_AXES[L.A_SELL:L.A_ACTIVATE,1]=1.
ACTION_AXES[L.A_PLAY:L.A_MOVE,1]=1.
ACTION_AXES[L.A_BUY:L.A_SELL,1]=-1.
ACTION_AXES[L.A_END,1]=-1.


def contrasts(logits,actions):
    p=np.exp(logits.astype(np.float64)-logits.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    mu=p@ACTION_AXES
    d=TILT*(ACTION_AXES[actions]-mu)/(1.+np.abs(mu))
    # Legality support, not rarity or an outcome, determines participation.
    mask=np.isfinite(logits)
    hi=np.stack([np.max(np.where(mask,z,-9.),1) for z in ACTION_AXES.T],1)
    lo=np.stack([np.min(np.where(mask,z,9.),1) for z in ACTION_AXES.T],1)
    return d,(hi!=lo).any(1)


def context(f):
    board=f[slice(*L.F["board"])].reshape(L.N_BOARD,L.MINION_F)
    hand=f[slice(*L.F["hand"])].reshape(L.N_HAND,L.ITEM_F)
    shop=f[slice(*L.F["shop"])].reshape(L.N_SHOP,L.ITEM_F)
    return [1.,float(f[0]*2),float(f[3]),float(f[5]+.5*f[6]),float(f[7]),float(f[10]),float(f[11]),
        float(f[7]-f[11]),float(board[:,0].mean()),float(np.log1p(10*np.maximum(0.,board[:,1:3]).sum())/7),
        float(hand[:,0].mean()),float(hand[:,14].mean()),float(shop[:,1].mean())]


def ratios(d):
    # Conditional likelihood on exactly the accepted path. Intervening
    # mandatory or unmodified steps have probability ratio one.
    plus=(1+d).prod(0);minus=(1-d).prod(0)
    persistent=[1.];independent=[1.]
    for k in range(2):
        for g in MIX:
            persistent.append(g*plus[k]+(1-g)*minus[k])
            independent.append(np.prod(1+(2*g-1)*d[:,k]))
    return np.asarray([persistent,independent])


def route(weights,x):
    pred=np.asarray(x)@np.asarray(weights)
    idx=int(pred.argmax())
    return idx+1 if pred[idx]>.08 else 0


class Actor:
    def __init__(self,expert,n,key,role,weights=None):
        self.expert,self.role,self.weights=expert,role,weights
        # Dedicated policy RNGs shared across compared arms, independent of
        # simulator seeds, native draws, and training labels as observations.
        self.draw=[np.random.default_rng(np.random.SeedSequence([key,i,4331])) for i in range(n)]
        assign=[np.random.default_rng(np.random.SeedSequence([key,i,4409])) for i in range(n)]
        self.start=np.array([a.choice(TURNS) for a in assign]);self.coin=np.array([a.random() for a in assign])
        self.mode=np.full(n,-1,int);self.used=np.zeros((n,2),int);self.trace=[[] for _ in range(n)]

    def __call__(self,f,ids,raw,lanes):
        logits=self.expert(f,ids,raw,lanes).astype(np.float64)/.5
        noise=np.stack([self.draw[i].gumbel(size=L.N_ACTIONS) for i in lanes])
        base=(logits+noise).argmax(1)
        turn=np.rint(20*f[:,0]).astype(int)
        offsets=turn-self.start[lanes]
        ordinary=(f[:,1]==0)&(f[:,L.F["pending"][0]]>0)&(offsets>=0)&(offsets<=1)
        ix=np.flatnonzero(ordinary)
        if self.weights is not None and len(ix):
            _,eligible=contrasts(logits[ix],base[ix])
            for j in ix[eligible]:
                i=lanes[j];age=offsets[j]
                if self.mode[i]<0 and age==0:self.mode[i]=route(self.weights,context(f[j]))
                m=self.mode[i]
                if m<0 or self.used[i,age]>=LIMIT:continue
                self.used[i,age]+=1
                if m==0:continue
                axis,setting=divmod(m-1,len(MIX));g=MIX[setting]
                p=np.exp(logits[j]-logits[j].max());p/=p.sum()
                values=ACTION_AXES[:,axis];mu=p@values
                d=TILT*(values-mu)/(1+abs(mu))
                sign=(1. if self.coin[i]<g else -1.) if self.role=="persistent" else 2*g-1
                ratio=1+sign*d
                if abs(p@ratio-1.)>1.e-6 or (ratio<=0).any():
                    raise ValueError("Invalid conditional action probability")
                logits[j]+=np.log(ratio)
                actual=int((logits[j]+noise[j]).argmax())
                self.trace[i].append([int(turn[j]),int(base[j]),actual])
        return logits+noise
