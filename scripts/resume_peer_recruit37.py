"""Retry stale recruit proposals when another self-play seat opens a death Discover."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import train_peer_recruit37 as experiment

np, peers, base = experiment.np, experiment.peers, experiment.base
L = base.donor.war.L


class ConcurrentDiscover:
    def __init__(self, native, collector, events):
        self.native = native
        self.collector = collector
        self.events = events

    def __getattr__(self, key):
        return getattr(self.native,key)

    def step(self, actions):
        col = self.collector
        old = col.obs
        rewards,dones,info = self.native.step(actions)
        changed = np.flatnonzero(info["rejected"] & old["ready"])
        if not len(changed):
            return rewards,dones,info
        now = self.native.observe()
        for slot in changed:
            lane, seat = divmod(int(slot),8)
            action = int(actions[slot])
            same_lobby = slice(8*lane,8*lane+8)
            next_actions = np.flatnonzero(now["action_mask"][slot])
            # Before the proposal there was no choice prompt. A simultaneous death
            # opened Discover before its native seat index could be processed.
            # Quarantine all other rejection or reward conditions in the original guard.
            if not (old["features"][slot,L.F["pending"][0]] > 0 and old["action_mask"][slot,action]
                    and now["ready"][slot] and len(next_actions)>0
                    and np.all((next_actions>=L.A_CHOOSE)&(next_actions<L.A_PLAY))
                    and not now["action_mask"][slot,action] and not dones[slot]
                    and dones[same_lobby].any() and np.isclose(rewards[slot],self.native.illegal_penalty)
                    and self.native.illegal_penalty < 0):
                continue
            attempted = col.open[slot][-1]
            if attempted[3] != action or not np.array_equal(attempted[1],old["cards"][slot]):
                raise ValueError("Failed to identify the exact superseded action")
            col.open[slot].pop()
            col.n_actions -= 1
            col.n_moves -= int(action>=L.A_MOVE)
            col.filter.moves[slot] -= int(action>=L.A_MOVE)
            col.filter.cancels[slot] -= int(action==L.A_CANCEL)
            turn = round(20*float(old["features"][slot,0]))
            if action==L.A_END:
                col.n_end_turns -= 1
                if turn in col.end_turn:
                    # These are cohort-wide diagnostics. Remove the matching row,
                    # preserving other seats that also ended on this batch step.
                    f=old["features"][slot]
                    col.end_turn[turn].remove((f[33]*7,f[10]*6,f[7]*10))
            self.events.append(dict(lane=lane,seat=seat,turn=turn,action=action,
                                    native_penalty=float(rewards[slot]),next_choices=next_actions.tolist(),
                                    seats_finished=np.flatnonzero(dones[same_lobby]).tolist()))
            rewards[slot] = 0
            info["rejected"][slot] = False
        return rewards,dones,info


def collect(model,cfg,key,n_games=8):
    events=[]
    standard=peers.training.train.base.season_collector

    def make(*args,**kwargs):
        col=standard(*args,**kwargs)
        col.env=ConcurrentDiscover(col.env,col,events)
        return col

    with patch.object(peers.training.train.base,"season_collector",make):
        episodes,receipt=original_collect(model,cfg,key,n_games=n_games)
    receipt["superseded_proposals"]=events
    receipt["collector_amendment"]=amendment_hash()
    return episodes,receipt


original_collect=peers.collect


def amendment_hash():
    return experiment.train.sha(experiment.OUT/"collector-amendment.json")


def register():
    failure=experiment.OUT/"peer-step-failure-29003-025.json"
    receipt=experiment.mix.read(failure)
    experiment.store.freeze(experiment.OUT/"collector-amendment.json",dict(
        previous_protocol=experiment.train.sha(experiment.OUT/"protocol.json"),
        starting_after_accepted_updates={"19001":25,"29003":24},
        code=experiment.train.sha(Path(__file__)),trigger=experiment.train.sha(failure),
        behavior="Same original checkpoint, RNG namespace, optimization and opponent rosters. Native action 54 was legal in the old view. Seat 1's death opened a Discover for Mr. Bigglesworth before seat 6's proposal could apply. Only superseded observations verified via native rejection, old support, new mandatory choice and same-step other-seat terminal are withdrawn. Preserve counter, reward and filter accounting for all applied actions. Original guard still rejects other cases.",
        replay_snapshot=receipt["problems"][0]["sha256"]))


def fixture():
    seed=29003
    failure=experiment.mix.read(experiment.OUT/"peer-step-failure-29003-025.json")
    ck=experiment.RUN/str(seed)/"resume-0.pt"
    experiment.train.old.expect_sha(ck,failure["from_ck"])
    _,_,catalog,_,_=experiment.train.field.inputs()
    raw=experiment.mix.read(base.c.direct.pilot.DATA/"banks/train.json")
    prior=base.donor.war.Composition(catalog,raw)
    head=experiment.mix.read(base.donor.HEAD)
    net=base.Composed(base.c.load_policy(head["path"],"cuda"),prior,experiment.mix.read(base.donor.ANCHOR)["weights"])
    saved=experiment.torch.load(ck,weights_only=True,map_location="cpu",mmap=True)
    net.backbone.load_state_dict(saved["model"])
    experiment.torch.set_num_threads(2)
    key=failure["native_cohort_key"]
    experiment.train.old.stage1.set_seed(key)
    episodes,receipt=collect(net.eval(),base.config(seed),key)
    retry=receipt["superseded_proposals"]
    if len(retry)!=1 or (retry[0]["lane"],retry[0]["seat"],retry[0]["action"])!=(5,6,54):
        raise ValueError("Did not reproduce the observed cross-seat state change")
    if len(episodes)!=64 or receipt["placement_hist"]!=[8]*8:
        raise ValueError("Incomplete post-recovery lobbies")
    experiment.store.freeze(experiment.OUT/"collector-amendment-fixture.json",dict(
        engineering_only=True,optimized_decisions=0,completed_trajectories=len(episodes),cohort=receipt,
        decision_count=sum(len(steps) for steps,_ in episodes),
        distribution=dict(Counter(r for _,r in episodes))))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture",action="store_true")
    args=parser.parse_args()
    register()
    if args.fixture:
        fixture()
    else:
        report=experiment.mix.read(experiment.OUT/"collector-amendment-fixture.json")
        if report["cohort"]["collector_amendment"]!=amendment_hash():
            raise ValueError("Corrected collector has not passed the reproducing cohort")
        with patch.object(peers,"collect",collect):
            experiment.main()
