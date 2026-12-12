"""A deployable narrow recruit policy for paying to see another shop before buying."""
import qualify_paid_shop_redraw37 as support
import shop_carry_policy37 as carry

d,np,L=support.d,support.np,support.L
FEATURES=("intercept","gold_after_standard_buy","roll_fee","turn","tier","life","used_rolls",
          "board_size","hand_size","buy_tier_relative","same_base_visible","own_tribe_fit",
          "printed_scaling","printed_protection","relative_body","shop_minions","buy_headroom","refresh_gap")
BASIC=7
INITIAL=-1.


class Cards(carry.Market):
    def __init__(self,cat):
        super().__init__(cat)
        base_ids={v["id"]:key for key,v in cat.cards.items()}
        self.normal=np.zeros_like(self.tiers,dtype=int)
        self.races=np.zeros_like(self.normal)
        tribes=sorted({race for v in cat.cards.values() for race in v["races"] if race not in ("ALL","INVALID")})
        for i,v in cat.cards.items():
            self.normal[i]=base_ids.get(v["normal_id"],i)
            self.races[i]=(1<<len(tribes))-1 if "ALL" in v["races"] else sum(1<<k for k,t in enumerate(tribes) if t in v["races"])

    def features(self,f,ids,z,used):
        n=len(f);row=np.arange(n)
        board=f[:,slice(*L.F["board"])].reshape(n,L.N_BOARD,L.MINION_F)
        hand=f[:,slice(*L.F["hand"])].reshape(n,L.N_HAND,L.ITEM_F)
        shop=f[:,slice(*L.F["shop"])].reshape(n,L.N_SHOP,L.ITEM_F)
        slot=z.argmax(1)-L.A_BUY
        card=ids[:,slice(*L.C["shop"])][row,slot]
        b=ids[:,slice(*L.C["board"])];h=ids[:,slice(*L.C["hand"])]
        copies=((self.normal[b]==self.normal[card,None])&(board[:,:,0]>0)).sum(1)
        copies+=((self.normal[h]==self.normal[card,None])&(hand[:,:,1]>0)).sum(1)
        tribal=(((self.races[b]&self.races[card,None])!=0)&(board[:,:,0]>0)).sum(1)
        body=10*(shop[row,slot,10]+shop[row,slot,11])
        own=10*board[:,:,1:3].sum((1,2))/np.maximum(1,(board[:,:,0]>0).sum(1))
        buy=z[:,L.A_BUY:L.A_SELL].copy()
        buy[row,slot]=-np.inf
        top=z[row,slot+L.A_BUY]
        headroom=np.minimum(6.,top-buy.max(1))/6
        return np.column_stack((np.ones(n),(10*f[:,7]-3*f[:,13])/7,2*f[:,12]-1,
            (20*f[:,0]-9)/3,(6*f[:,10]-3)/3,f[:,5]+.5*f[:,6]-.5,used/2,
            board[:,:,0].sum(1)/7,hand[:,:,0].sum(1)/10,
            (self.tiers[card]-6*f[:,10])/4,np.minimum(2,copies)/2,tribal/7,
            self.scaling[card],self.protection[card],np.tanh((np.log1p(np.maximum(0,body))-np.log1p(np.maximum(0,own)))/2),
            shop[:,:,1].sum(1)/7,headroom,np.minimum(12.,top-z[:,L.A_REFRESH])/12)).clip(-2,2)


def initial():
    w=np.zeros(len(FEATURES));w[0]=INITIAL
    return w


class Policy:
    def __init__(self,expert,market,n,key,w,role,side=None):
        self.expert,self.market,self.w,self.role=expert,market,w,role
        self.train=side is not None
        self.rng=[np.random.default_rng(np.random.SeedSequence([key,i,int(side or 0),1709])) for i in range(n)]
        self.gradient=np.zeros((n,len(w)));self.paid=np.zeros(n,bool)
        self.turn=np.full(n,-1,int);self.used=np.zeros(n,int);self.steps=np.zeros(n,int)
        self.events=[[] for _ in range(n)]
        self.redraw_purchase=[[] for _ in range(n)]
        self.awaiting=np.full(n,-1,int)

    def __call__(self,f,ids,z,lanes):
        base=self.expert(f,ids,z,lanes)
        turns=np.rint(20*f[:,0]).astype(int)
        self.used[lanes[turns!=self.turn[lanes]]]=0
        self.awaiting[lanes[turns!=self.turn[lanes]]]=-1
        self.turn[lanes]=turns
        k=np.flatnonzero(support.contest(f,base,self.paid[lanes])&(self.used[lanes]<2))
        out=base.copy()
        if len(k):
            ll=lanes[k];x=self.market.features(f[k],ids[k],base[k],self.used[ll])
            if self.role=="treasury":x[:,BASIC:]=0
            eta=x@self.w
            if not np.isfinite(eta).all():raise ValueError("Invalid redraw score")
            prob=1/(1+np.exp(-np.clip(eta,-55,55)))
            if self.train:
                p=.08+.84*prob
                chosen=np.array([self.rng[i].random() for i in ll])<p
                self.gradient[ll]+=x*((chosen-p)*(.84*prob*(1-prob))/(p*(1-p)))[:,None]
            else:chosen=eta>0
            idx=k[chosen];out[idx,L.A_REFRESH]=base[idx].max(1)+1.
            for j,lane in enumerate(ll):
                self.events[lane].append([int(self.steps[lane]),int(turns[k[j]]),int(base[k[j]].argmax()),
                    bool(chosen[j]),round(float(eta[j]),6),int(round(2*f[k[j],12]))])
            self.used[ll]+=chosen.astype(int)
        act=out.argmax(1)
        bought=(act>=L.A_BUY)&(act<L.A_SELL)&(self.awaiting[lanes]>=0)
        for j in np.flatnonzero(bought):
            lane=lanes[j];slot=act[j]-L.A_BUY
            cid=int(ids[j,L.C["shop"][0]+slot])
            self.redraw_purchase[lane].append([int(self.awaiting[lane]),int(self.steps[lane]),int(turns[j]),
                int(act[j]),cid,int(self.market.tiers[cid])])
        self.awaiting[lanes[bought | (act==L.A_REFRESH)]]=-1
        if len(k):
            rolled=lanes[k[chosen]]
            self.awaiting[rolled]=self.steps[rolled]
        self.paid[lanes]|=(act==L.A_UPGRADE)&(f[:,11]>0)
        self.steps[lanes]+=1
        return out
