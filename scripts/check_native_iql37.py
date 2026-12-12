"""Check the real paired actor/critic rows and gradients before the full offline fit."""
from pathlib import Path

import train_native_iql37 as fit


def main():
    fit.torch.set_num_threads(1)
    _,cat,_,_=fit.dataset.study.inputs()
    results={}
    for s in fit.dataset.SEEDS:
        meta=fit.mix.read(fit.dataset.receipt(s,1))
        model=fit.critic_model(s,"cpu")
        actor=fit.order.restore(cat,s,"whole",64)[0]
        with fit.shard(s,1,"actor") as a,fit.shard(s,1,"critic") as b:
            st,ac,mc,done,_=fit.critic_inputs(b,"cpu")
            lane,at=a["lane"],a["at"]
            ix=fit.np.arange(len(lane)-1)[~done.numpy()[:-1]]
            assert (lane[ix]==lane[ix+1]).all() and (at[ix+1]>at[ix]).all()
            assert len(fit.np.unique(lane[done.numpy()]))==32
            paid=(a["action"]==fit.L.A_UPGRADE)&(a["f"][:,11]>0)
            expected=fit.np.array(meta["ranks"])[lane]
            assert fit.np.allclose(mc.numpy(),(4.5-expected+2.1*(expected==1))/4)
            rng=fit.np.random.default_rng(s)
            j=fit.np.unique(fit.np.r_[rng.choice(len(lane),128,replace=False),fit.np.flatnonzero(paid)[:16],
                                    fit.np.flatnonzero(done)])
            f,ids,hero,act=(fit.torch.from_numpy(a[k][j]) for k in ("f","ids","hero","action"))
            mask=fit.torch.from_numpy(fit.np.unpackbits(a["mask"][j],axis=1,count=245).astype(bool))
            assert mask[fit.torch.arange(len(j)),act.long()].all()
            x,y=fit.dataset.encode(actor.actor,f.numpy(),ids.numpy(),mask.numpy(),hero.numpy(),act.long().numpy())
            # Replacing the current action changes Q's action descriptor but cannot change V or actor inputs.
            other=mask.int().argmax(1).numpy()
            x2,y2=fit.dataset.encode(actor.actor,f.numpy(),ids.numpy(),mask.numpy(),hero.numpy(),other)
            assert fit.np.allclose(x,st[j].numpy(),atol=.0002) and fit.np.allclose(y,ac[j].numpy(),atol=.0002)
            assert fit.np.array_equal(x,x2) and fit.np.abs(y-y2).max()>0
            qa,qb=model.q(st[j],ac[j]);v=model.v(st[j])
            loss=((qa-mc[j]).square()+(qb-mc[j]).square()+(v-mc[j]).square()).mean()
            loss.backward()
            critic_grad=float(fit.torch.nn.utils.clip_grad_norm_(model.parameters(),2))
            logp=actor(f,ids.long(),mask,hero.long()).log_softmax(1)
            weights=(8*(fit.torch.minimum(qa,qb)-v)).detach().clamp(-2.3,2.7).exp()
            weighted=-(weights*logp.gather(1,act.long()[:,None]).flatten()).sum()/weights.sum()
            weighted.backward()
            actor_grad=float(fit.torch.nn.utils.clip_grad_norm_(actor.parameters(),1))
            assert 0<critic_grad<1e6 and 0<actor_grad<1e6 and paid.any()
            results[s]=dict(roots=32,elective=len(lane),terminal_count=int(done.sum()),
                paid=int(paid.sum()),real_fixture_rows=len(j),critic_gradient=critic_grad,actor_gradient=actor_grad,
                unique_next_links=len(ix),state_independent_of_current_action=True)
    fit.store.freeze(fit.OUT/"real-transition-fixture.json",dict(code=fit.r.train.sha(Path(__file__)),results=results))


if __name__=="__main__":
    main()
