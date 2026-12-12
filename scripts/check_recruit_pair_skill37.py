"""Reproduce the cold policy, common goal assignment, and actual goal training gradient."""
from pathlib import Path

import evaluate_recruit_pair_goals37 as ev

train,policy,torch,np=ev.train,ev.policy,ev.torch,ev.np


def check():
    field,cat,_,_=policy.order.study.inputs()
    base=train.source.catalog()
    data=train.source.read(train.source.DATA/"data-lock.json")
    for s in train.source.SEEDS:
        out=train.OUT/str(s)/"skill-engineering.json"
        if out.exists():continue
        warm,head=train.mid.actors(cat,s)
        x=train.materialize(s,1,base,(warm,head),data)
        if x is None or not np.any(x["marks"][:,0]!=x["marks"][:,1]):
            raise ValueError("Different requested goals never reached the action scorer")
        torch.manual_seed(s+571)
        model=train.Option()
        z=torch.from_numpy(x["ref"])
        pred=model(z,torch.from_numpy(x["ctx"][:,1]),torch.from_numpy(x["marks"][:,1]))
        if not torch.equal(z,pred):
            raise ValueError("Nonzero initial score adjustment")
        loss=torch.nn.functional.cross_entropy(pred,torch.from_numpy(x["action"]))
        loss.backward()
        grads=model.core[-1].weight.grad.reshape(16,9,-1)[:,1:].norm().item()
        if grads<=0 or not np.isfinite(grads):
            raise ValueError("No gradient on goal-dependent action terms")
        k=policy.mid.prior.KEYS[0]
        direct,control=ev.exam.play(field,cat,policy.FixedHead(warm),policy.FixedHead(head),k,s)
        a,costa=ev.play(field,cat,warm,head,model,"requested",k,0,base,s)
        b,costb=ev.play(field,cat,warm,head,None,"simple",k,0,base,s)
        for g,h,j in zip(a,direct,b,strict=True):
            if any(g[t]!=h[t] for t in ("actions","sources","upgrades","placement","acquisitions","cap_closes")):
                raise ValueError("Zero residual failed to reproduce intact parent")
            if ev.prefix(g)!=ev.prefix(j):
                raise ValueError("Buy/play altered pre-goal history")
        reached=sum(bool(g["goal"]) for g in a)
        if not reached or not any(g["overridden"] for g in b):
            raise ValueError("Fixture did not exercise prospective option assignment")
        train.store.freeze(out,dict(code=train.r.train.sha(Path(__file__)),design=train.r.train.sha(train.OUT/"learning-protocol.json"),
            sampled_training_rows=len(z),goal_gradient=grads,exact_parent=len(a),common_prefixes=len(b),assigned=reached,
            changed_simple=sum(g["overridden"]>0 for g in b),costs=dict(parent=control,zero=costa,simple=costb)))


if __name__=="__main__":
    torch.set_num_threads(1)
    train.protocol()
    with policy.base.p.replay.recover.deferred_opponent_discover(),policy.order.native_support():
        check()
