"""Causal public round summaries and a native policy with optional four-round memory."""
import train_goal_recruit37 as original

d, np, torch, L = original.data, original.np, original.torch, original.L
nn = torch.nn
HISTORY, WIDTH = 4, 32
FAMILY = np.digitize(np.arange(L.N_ACTIONS),[1,2,3,4,5,6,7,L.A_BUY,L.A_SELL,L.A_ACTIVATE,L.A_CHOOSE,L.A_PLAY,L.A_MAGNETIZE,196,197])


class Memory:
    def __init__(self,n):
        self.completed = np.zeros((n,HISTORY,WIDTH),np.float32)
        self.last = np.zeros((n,WIDTH),np.float32)
        self.turn = np.full(n,-1,int)
        self.phase = np.zeros(n,bool)
        self.counts = np.zeros((n,12),np.float32)
        self.paid = np.zeros(n,int)

    def before(self,f,lanes):
        turn = np.rint(20*f[:,0]).astype(int)
        hero = f[:,1] > 0
        changes = (self.turn[lanes] != turn) | (self.phase[lanes] != hero)
        prior = lanes[changes & ~self.phase[lanes] & (self.turn[lanes] >= 0)]
        if len(prior):
            self.completed[prior,:-1] = self.completed[prior,1:]
            self.completed[prior,-1] = self.last[prior]
        self.counts[lanes[changes]] = 0
        self.turn[lanes],self.phase[lanes] = turn,hero
        b = f[:,slice(*L.F["board"])].reshape(len(f),L.N_BOARD,L.MINION_F)
        h = f[:,slice(*L.F["hand"])].reshape(len(f),L.N_HAND,L.ITEM_F)
        sh = f[:,slice(*L.F["shop"])].reshape(len(f),L.N_SHOP,L.ITEM_F)
        stats = np.maximum(0.,10*b[:,:,1:3])
        x = np.column_stack((np.ones(len(f)),f[:,0],f[:,3],f[:,5],f[:,6],f[:,7],f[:,10],f[:,11],
             b[:,:,0].sum(1)/7,np.log1p(stats.sum((1,2)))/6,np.log1p(stats.sum(2).max(1))/5,
             b[:,:,5].sum(1)/3,h[:,:,0].sum(1)/10,sh[:,:,0].sum(1)/8,f[:,27],f[:,28],
             f[:,29],f[:,30],self.paid[lanes]/4,np.maximum(0,50-self.counts[lanes,0])/50,
             self.counts[lanes]/np.array([50,8,8,8,4,3,8,8,6,6,8,8])))
        x = np.clip(x,-5,5).astype(np.float32)
        if x.shape != (len(lanes),WIDTH):
            raise ValueError("Round summary width changed")
        self.last[lanes] = x
        return np.concatenate((self.completed[lanes],x[:,None,:]),axis=1)

    def record(self,f,actions,lanes):
        k = FAMILY[actions]
        paid = (actions == L.A_UPGRADE) & (f[:,11] > 0)
        updates = np.column_stack((np.ones(len(k)),k==8,k==9,k==12,k==13,paid,k==1,k==11,
                                  k==15,actions==196,(k==4)|(k==5),k==10))
        self.counts[lanes] += updates
        self.paid[lanes] += paid
        # Include the final accepted action when this vector is later moved to
        # completed history. Current policy inputs have already been materialized.
        self.last[lanes,18] = self.paid[lanes]/4
        self.last[lanes,19] = np.maximum(0,50-self.counts[lanes,0])/50
        self.last[lanes,20:] = np.clip(self.counts[lanes]/np.array([50,8,8,8,4,3,8,8,6,6,8,8]),0,5)


class Actor(original.GoalActor):
    def __init__(self,catalog,with_history):
        super().__init__(catalog)
        self.with_history = with_history
        self.memory_cell = nn.GRUCell(WIDTH,24)
        self.combine = nn.Sequential(nn.Linear(24+32,32),nn.SiLU())
        self.value = nn.Linear(32,8)
        self.aux = nn.Linear(32,3)
        self.register_buffer("utility",torch.tensor([(4.5-k+2.1*(k==1))/4 for k in range(1,9)],dtype=torch.float32))
        self.register_buffer("family",torch.from_numpy(FAMILY))
        self.context_bias = nn.Linear(32,16)
        nn.init.zeros_(self.context_bias.weight)
        nn.init.zeros_(self.context_bias.bias)

    def forward(self,f,ids,history):
        n=len(f)
        memory = f.new_zeros(n,24)
        # Run the same recurrent operator in both arms. In the control the four
        # previous turns have no presence bit, leaving an exact zero hidden state.
        for t in range(HISTORY+1):
            x = history[:,t]
            if not self.with_history and t < HISTORY:
                x = torch.zeros_like(x)
            new = self.memory_cell(x,memory)
            memory = torch.where(x[:,:1] > 0,new,memory)
        zones, pool = [],[]
        for zone in original.ZONES:
            a,b = L.C[zone]
            key = ids[:,a-L.C["board"][0]:b-L.C["board"][0]].long()
            row = f[:,slice(*L.F[zone])].reshape(n,b-a,-1)
            present = row[:,:,0] > 0
            if zone=="board":
                row=nn.functional.pad(row,(L.ITEM_F-L.MINION_F,0))
            emb=self.unit(torch.cat((torch.asinh(row),self.card(key),self.printed[key]),-1))
            zones.append(emb)
            pool.append((emb*present[:,:,None]).sum(1)/present.sum(1,keepdims=True).clamp(min=1))
        current = self.context(torch.cat((torch.asinh(f[:,:L.F["board"][0]]),*pool),1))
        ctx = self.combine(torch.cat((current,memory),1))
        groups = self.global_head(ctx).reshape(n,16,2)

        def singles(name,index,zone):
            local=torch.cat((zones[zone],ctx[:,None,:].expand(-1,zones[zone].shape[1],-1)),2)
            return self.entity[name](local).reshape(n,-1,2)+groups[:,index:index+1]

        def pairs(name,index,left,right):
            a,b=zones[left],zones[right]
            x=torch.cat((a[:,:,None,:].expand(-1,-1,b.shape[1],-1),b[:,None,:,:].expand(-1,a.shape[1],-1,-1),
                         ctx[:,None,None,:].expand(-1,a.shape[1],b.shape[1],-1)),-1)
            return self.pair[name](x).reshape(n,-1,2)+groups[:,index:index+1]

        codes=torch.cat((groups[:,:8],singles("buy",8,2),singles("sell",9,0),singles("activate",10,0),
            singles("choice",11,3),singles("play",12,1),pairs("mag",13,1,0),groups[:,14:15],pairs("move",15,0,0)[:,1:]),1)
        # Both columns now have jobs: residual action preference and a
        # prediction conditioned on the actually chosen action's next-round growth.
        correction = 2*torch.tanh(codes[:,:,0]+self.context_bias(ctx)[:,self.family])
        return correction, self.value(ctx), self.aux(ctx), codes[:,:,1]
