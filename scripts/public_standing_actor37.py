"""Native on-policy actor and rank critic conditioned on a causal public forecast."""
import qualify_public_standings37 as study
import train_round_memory_ppo37 as ppo

np,torch,mem=ppo.np,ppo.torch,ppo.mem
nn=torch.nn


class ForecastMemory(mem.Memory):
    def __init__(self,n,weights,rich):
        super().__init__(n)
        self.weights=np.asarray(weights).reshape(len(study.TURNS),-1,2)
        self.rich=rich
        self.milestone=np.full(n,-100,int)
        self.forecast=np.zeros((n,2),np.float32)
        self.issued=0

    def before(self,f,lanes):
        history=super().before(f,lanes)
        turns=np.rint(20*f[:,0]).astype(int)
        due=np.isin(turns,study.TURNS)&(f[:,1]==0)&(turns!=self.milestone[lanes])
        for j in np.flatnonzero(due):
            t,lane=turns[j],lanes[j]
            own,rivals=study.features(f[j])
            x=np.asarray(own+rivals if self.rich else own)
            value=np.r_[1.,x,x*x]@self.weights[study.TURNS.index(t)]
            rank,hazard=np.clip(value,[1.,0.],[8.,1.])
            self.forecast[lane]=[(4.5-rank)/3.5,hazard]
            self.milestone[lane]=t
            self.issued+=1
        age=turns-self.milestone[lanes]
        active=(age>=0)&(age<2)
        extra=np.zeros((*history.shape[:2],4),np.float32)
        extra[active,-1,0]=1.
        extra[active,-1,1:3]=self.forecast[lanes[active]]
        extra[active,-1,3]=age[active]
        return np.concatenate((history,extra),axis=2)


class Actor(mem.Actor):
    def __init__(self,cat):
        super().__init__(cat,False)
        self.pressure=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,16))
        nn.init.zeros_(self.pressure[-1].weight)
        nn.init.zeros_(self.pressure[-1].bias)
        self.register_buffer("ranks",torch.arange(1.,9.))

    def forward(self,f,ids,history):
        correction,rank,aux,effect=super().forward(f,ids,history[:,:,:mem.WIDTH])
        x=history[:,-1,mem.WIDTH:]
        context=torch.cat((x,f[:,[0,5,6,7,10,11]]),1)
        correction=correction+x[:,:1]*self.pressure(context)[:,self.family]
        center=4.5-3.5*x[:,1:2]
        # This ordinal prior is a deterministic critic input and receives no
        # gradient from action selection. Its residual rank logits still learn.
        rank=rank-x[:,:1]*(self.ranks-center).square()/(2*2.5**2)
        return correction,rank,aux,effect


class Controller(ppo.Controller):
    def __init__(self,expert,model,n,key,train=False,inspector=None,*,weights,rich):
        super().__init__(expert,model,n,key,train,inspector)
        self.memory=ForecastMemory(n,weights,rich)

    def finish(self,rows):
        data=super().finish(rows)
        utility=self.model.utility.detach().cpu().numpy()
        for lane,game in enumerate(rows):
            where=np.flatnonzero(data["lane"]==lane)
            previous_adv=0.
            next_value=0.
            next_turn=None
            for j in where[::-1]:
                t=data["turn"][j]
                reward=utility[game["placement"]-1] if next_turn is None else 0.
                lam=1. if next_turn is None or next_turn==t else .70
                delta=reward+next_value-data["value"][j]
                previous_adv=delta+lam*previous_adv
                data["adv"][j]=previous_adv
                data["ret"][j]=previous_adv+data["value"][j]
                next_value=data["value"][j]
                next_turn=t
            if not np.isclose(data["ret"][where[-1]],utility[game["placement"]-1],atol=1.e-6):
                raise ValueError("Terminal return lost raw rank utility")
        return data
