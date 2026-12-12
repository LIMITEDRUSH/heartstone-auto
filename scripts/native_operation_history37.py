"""Expose the preceding accepted learner operation and fit guidance only within mapped legal moves."""
from contextlib import ExitStack
from unittest.mock import patch

import train_compact_native37 as base
from fit_recorded_operation_prior37 import OPS


L, torch, np = base.L, base.torch, base.np
INDEX = {name:i+1 for i,name in enumerate(OPS)}


def families(f):
    """0 denotes unmapped. An item is a native minion or spell; legal slots are masked separately."""
    n = len(f)
    result = torch.zeros((n,245), dtype=torch.long, device=f.device)
    result[:,L.A_REFRESH] = INDEX["refresh"]
    result[:,L.A_SELL:L.A_ACTIVATE] = INDEX["sell"]
    for zone, start, width, copies, minion, spell in (
        ("shop",L.A_BUY,L.N_SHOP,1,"buy_minion","buy_spell"),
        ("hand",L.A_PLAY,L.N_HAND,L.N_POS,"play_minion","cast_spell"),
    ):
        items = f[:,slice(*L.F[zone])].reshape(n,width,L.ITEM_F)
        ids = torch.where(items[:,:,1]>0,INDEX[minion],INDEX[spell]) * (items[:,:,0]>0)
        result[:,start:start+width*copies] = ids.repeat_interleave(copies,1)
    return result


class HistoryPolicy(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.previous_scores = torch.nn.Embedding(len(OPS)+1,len(OPS),padding_idx=0)
        torch.nn.init.zeros_(self.previous_scores.weight)

    def forward(self,f,ids,mask,hero):
        public, previous = f[:,:-1], f[:,-1].long()
        original = self.actor(public,ids,mask,hero)
        bonus = torch.nn.functional.pad(self.previous_scores(previous), (1,0))
        return original + bonus.gather(1,families(public))

    def value(self,f):
        return self.actor.value(f[:,:-1])


class History:
    def __init__(self,n):
        self.turn = np.full(n,-1,int)
        self.previous = np.zeros(n,np.int32)
        self.orig_observe = base.c.observation
        self.orig_step = base.c.step
        self.orig_public = base.d.public
        self.own = np.empty(0,int)

    def observe(self,env,seats,live):
        obs, self.own, moves = self.orig_observe(env,seats,live)
        return obs,self.own,moves

    def public(self,f,ids):
        original,cards = self.orig_public(f,ids)
        lane = self.own//8
        turn = np.rint(20*f[:,0]).astype(int)
        tier = np.rint(6*f[:,10]).astype(int)
        valid = (self.turn[lane]==turn)&(turn<=10)&(tier>=2)&(f[:,L.F["pending"][0]]>0)
        previous = np.where(valid,self.previous[lane],0).astype(np.float32)
        return np.column_stack([original,previous]),cards

    def step(self,env,live,moves,obs):
        # Extract from the preaction snapshot; commit history only after the native step succeeds.
        own = self.own
        if len(own):
            f = obs["features"][own]
            turn = np.rint(20*f[:,0]).astype(int)
            group = families(torch.from_numpy(f)).numpy()[np.arange(len(own)),moves[own]]
            group = np.where(f[:,L.F["pending"][0]]>0,group,0)
        result = self.orig_step(env,live,moves,obs)
        if len(own):
            self.turn[own//8], self.previous[own//8] = turn,group
        return result


def play(engine,field,model,key,n,training,s):
    history = History(n)
    with ExitStack() as stack:
        for obj,name,function in ((base.c,"observation",history.observe),(base.c,"step",history.step),
                                  (base.d,"public",history.public)):
            stack.enter_context(patch.object(obj,name,function))
        return base.play(engine,field,model,key,n,training,s)


def guide(model,optimizer,data,priors,contextual,key,enabled):
    f,mask = data["f"],data["mask"]
    cid = families(f)
    legal = torch.zeros((len(f),len(OPS)+1)).scatter_add_(1,cid,mask.float())[:,1:] > 0
    previous = f[:,-1].long()
    eligible = torch.where((previous>0)&(legal.sum(1)>=2))[0]
    metric = dict(eligible=len(eligible),draws=0,loss=None,prior_gradient=None)
    if not enabled or not len(eligible):
        return metric
    rng = np.random.default_rng([key,8273])
    idx = eligible[rng.permutation(len(eligible))[:512]]
    turn = (20*f[idx,0]).round().long()
    tier = (6*f[idx,10]).round().long()
    if contextual:
        target = priors[1][turn,tier,previous[idx]-1]
    else:
        target = priors[0][turn,tier]
    target = target * legal[idx]
    target = target / target.sum(1,keepdim=True)
    logits = model(*(data[k][idx] for k in ("f","ids","mask","hero")))
    selected = mask[idx] & (cid[idx]>0)
    # Normalize within the six supported families. Unmapped codes receive no direct gradient.
    probs = logits.masked_fill(~selected,-1e9).softmax(1)
    mass = torch.zeros_like(logits[:,:len(OPS)+1]).scatter_add_(1,cid[idx],probs)[:,1:]
    loss = -(target*mass.clamp_min(1e-20).log()).sum(1).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):
        raise ValueError("Nonfinite operation guidance")
    grad = float(model.previous_scores.weight.grad.abs().sum())
    optimizer.step()
    return dict(eligible=len(eligible),draws=len(idx),loss=float(loss.detach()),prior_gradient=grad)
