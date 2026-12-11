"""Complete native lobbies with both unscaled recorded rivals and on-policy seats at one table."""
from dataclasses import replace
import sys

import resume_peer_recruit37 as concurrent
import train_economic_residual37 as residual

train,c,np,torch,mix=residual.train,residual.c,residual.np,residual.torch,residual.mix
L=concurrent.L


class FullTableSeats(mix.FieldSeats):
    def end_finished(self,dones):
        # All eight actual native ranks are needed, including the final two recorded rivals.
        pass


class RecordedMenuRetry:
    def __init__(self,native,col,events):
        self.native,self.col,self.events=native,col,events

    def __getattr__(self,key):
        return getattr(self.native,key)

    def step(self,actions):
        rewards,done,info=self.native.step(actions)
        old=self.col.obs
        changed=np.flatnonzero(info["rejected"] & old["ready"] & ~self.col.learner)
        if len(changed):
            now=self.native.observe()
            for slot in changed:
                lane,seat=divmod(int(slot),8)
                a=int(actions[slot])
                menu=np.flatnonzero(now["action_mask"][slot])
                if (old["features"][slot,L.F["pending"][0]]>0 and old["action_mask"][slot,a]
                    and now["ready"][slot] and len(menu) and np.all((menu>=L.A_CHOOSE)&(menu<L.A_PLAY))
                    and not now["action_mask"][slot,a] and not done[slot] and done[lane*8:lane*8+8].any()
                    and self.native.illegal_penalty<0 and np.isclose(rewards[slot],self.native.illegal_penalty)):
                    self.events.append(dict(lane=lane,seat=seat,proposed=a,legal_next_menu=menu.tolist()))
                    rewards[slot]=0
                    info["rejected"][slot]=False
                else:
                    raise ValueError("An unexpected scripted-seat proposal was rejected")
        return rewards,done,info


def collect(model,cfg,field,key,recorded,n_games=8):
    # Recording positions rotate between cohorts; seat zero is always autonomous.
    rr=np.random.default_rng(np.random.SeedSequence([key,5634]))
    fixed=sorted(rr.choice(np.arange(1,8),size=recorded,replace=False).tolist())
    learners=tuple(i for i in range(8) if i not in fixed)
    local=replace(cfg,seed=key,n_games=n_games,opponents="league",learner_seats=learners,
                  snapshot_seats=tuple(range(1,8)),decisions_per_iter=sys.maxsize)
    col=train.base.season_collector(local,torch.device("cuda"))
    scripted=[];retries=[]
    boundary=concurrent.ConcurrentDiscover(RecordedMenuRetry(col.env,col,scripted),col,retries)
    env=col.env=concurrent.peers.PeerTerminals(boundary,local)
    seats=col.library_seats=FullTableSeats(env,recorded,*field,key)
    seats.mask=np.isin(np.arange(env.n_slots)%8,fixed)
    if not np.array_equal(seats.mask,~col.learner) or tuple(env.controlled)!=tuple(range(8)):
        raise ValueError("Overlapping or missing roster")
    col.filter=c.action_filter(model,env.n_slots)
    col.obs=env.observe()
    episodes,_=col.collect(model)
    if (env.alive.any() or len(env.finishes)!=8*n_games or len(episodes)!=len(learners)*n_games
        or any(col.open) or col.rejected or col.dropped or col.n_forced or not seats.seen
        or col.n_actions!=sum(len(e) for e,_ in episodes)):
        raise ValueError("Incomplete mixed-table trajectories or accidental scripted actions")
    finishes=[(slot,r) for slot,r in env.finishes if col.learner[slot]]
    log=[]
    for (steps,rank),(slot,native_rank) in zip(episodes,finishes,strict=True):
        if (not steps or rank!=native_rank or any(t[6] for t in steps[:-1]) or any(t[7] for t in steps)
            or not np.isclose(steps[-1][6],train.ppo.linear_reward(rank))):
            raise ValueError("Learner samples contain a forced action or incorrect native return")
        paid=sum(t[3]==L.A_UPGRADE and t[0][11]>0 for t in steps)
        log.append(dict(lane=slot//8,seat=slot%8,rank=rank,steps=len(steps),paid=int(paid),
                        high=sum(int(t[0][10]>=.49) for t in steps)))
    halls=[]
    for lane,native in enumerate(env.starts):
        by_rank={r:slot%8 for slot,r in env.finishes if slot//8==lane}
        if sorted(by_rank)!=list(range(1,9)):
            raise ValueError("An eight-seat final order was not observed")
        halls.append(dict(native=native,finish_order=[by_rank[r] for r in range(1,9)],
                          learner_won=by_rank[1] in learners,recorded_second=by_rank[2] in fixed))
    return episodes,dict(key=key,recorded_positions=fixed,unscaled_opponent_sources=dict(seats.seen),
        halls=halls,learners=log,withdrawn_learner_proposals=retries,withdrawn_recorded_proposals=scripted)
