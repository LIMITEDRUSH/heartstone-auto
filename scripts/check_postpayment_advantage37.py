"""Exercise the real postpayment PPO tape builder with four known outcomes per opening."""
from itertools import product
from pathlib import Path
from unittest.mock import patch

import train_postpayment_ppo37 as training


def check():
    np=training.np
    ranks=np.array([1,3,6,8])
    u=training.base.UTILITY.numpy()[ranks-1]
    def fake(field,cat,net,head,s,key,copy,train):
        rows=[dict(native_seed=h,first_fee=dict(at=0,turn=3,fee=2),prefix_hash="fixture",actions=[3,10+copy],
                   placement=int(ranks[copy]),v0=.125,sources=[[3,1,"fixture"]]) for h in range(32)]
        return rows,dict(origins=32),dict(lane=np.arange(32),v=np.full(32,.125))
    with patch.object(training,"play",fake):
        result={}
        for role in training.ROLES:
            _,_,batch=training.panel(None,None,None,None,19001,0,role)
            a=batch["adv"].numpy().reshape(4,32)
            expected=u-.125 if role=="public" else np.array([u[i]-np.delete(u,i).mean() for i in range(4)])
            np.testing.assert_allclose(a,np.broadcast_to(expected[:,None],a.shape),atol=1e-6)
            result[role]=a[:,0].tolist()
    # Fixed root, independent policy coins. Compare exact expected logit gradient to d E[U]/d logit.
    p=.37
    gradient=0.
    for draws in product((0,1),repeat=4):
        acts=np.array(draws)
        mass=float(np.prod(np.where(acts,p,1-p)))
        rival=(acts.sum()-acts)/3
        gradient+=mass*np.mean((acts-p)*(acts-rival))
    if abs(gradient-p*(1-p))>1e-12:raise ValueError("Sibling baseline changed the exact expected gradient")
    training.store.freeze(training.OUT/"advantage-fixture.json",dict(code=training.r.train.sha(Path(__file__)),
        design=training.r.train.sha(training.OUT/"protocol.json"),real_tape_cases=result,
        exact_bernoulli_gradient=gradient,expected=p*(1-p),training_updates=0,native_lobbies=0))


if __name__=="__main__":
    check()
