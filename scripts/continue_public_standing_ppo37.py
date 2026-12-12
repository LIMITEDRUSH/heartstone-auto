"""Resume the frozen study after verifying a simultaneous cross-seat Discover fixture."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import train_public_standing_ppo37 as t

r, mix, c, np = t.r, t.mix, t.c, t.np
L = mix.games.L


@contextmanager
def deferred_opponent_discover():
    original = c.step
    events = []

    def checked(env, live, actions, obs):
        # The native batch already declined the stale opponent action. Only allow the
        # ordinary next observe/prepare/act cycle to answer the newly created prompt.
        class NativeStep:
            def step(self, actions):
                reward, done, info = env.step(actions)
                active_bad = np.flatnonzero(info["rejected"] & np.repeat(live, 8))
                if not len(active_bad):
                    return reward, done, info
                after = env.observe()
                cleared = info["rejected"].copy()
                for slot in active_bad:
                    lane, seat = divmod(int(slot), 8)
                    mask = after["action_mask"][slot]
                    options = np.flatnonzero(mask)
                    if (not seat or not done[lane*8] or not 1<=info["placement"][lane*8]<=8
                            or actions[slot] != L.A_END or not obs["ready"][slot]
                            or not obs["action_mask"][slot,L.A_END] or not after["ready"][slot]
                            or not len(options) or options.min() < L.A_CHOOSE
                            or options.max() >= L.A_CHOOSE+L.N_CHOICE
                            or obs["features"][slot,0] != after["features"][slot,0]):
                        raise ValueError("Unexplained native rejection outside the checked opponent Discover case")
                    game = c.orjson.loads(env.save(lane))["game"]
                    pending = game["players"][seat]["pending"]
                    if not pending or "Discover" not in pending[-1]:
                        raise ValueError("Deferred action has no actual native Discover prompt")
                    events.append(dict(native=game["seed"],turn=game["turn"],seat=seat,options=options.tolist()))
                    cleared[slot] = False
                return reward, done, dict(info, rejected=cleared)

        return original(NativeStep(),live,actions,obs)

    with patch.object(c,"step",checked):
        yield events


def fixture(engine, evidence):
    archive = Path(evidence["snapshot"])
    r.train.old.expect_sha(archive,evidence["snapshot_sha"])
    state = c.read_gz(archive)
    game = engine.Game.from_json(c.orjson.dumps(state["game"]).decode())
    before = bytes(game.legal_mask(7))
    assert before[L.A_END] and game.needs_action(7)
    game.step(0,50)
    after = np.flatnonzero(np.frombuffer(game.legal_mask(7),np.uint8)).tolist()
    assert after == [30,31,32] and not game.legal_mask(7)[L.A_END]
    pre_reject = game.state_json()
    try:
        game.step(7,L.A_END)
    except ValueError as exc:
        error = str(exc)
    else:
        raise ValueError("Stale end unexpectedly succeeded")
    assert game.state_json()==pre_reject and "choice" in error
    # Native BatchEnv must advance identically to the actual snapshot when this
    # single stale opponent end is deferred. The struck seat remains ready.
    env=mix.dev.exam.fnd.env_at(engine,1,19)
    env.load(0,c.orjson.dumps(state).decode())
    live=np.ones(1,bool)
    actions=np.array(evidence["lane_actions"],np.int64)
    with deferred_opponent_discover() as events:
        stop,info=c.step(env,live,actions,env.observe())
        if stop.tolist()!=[0] or int(info["placement"][0])!=6 or len(events)!=1:
            raise ValueError("Did not recover exactly the native fixture")
        raw=c.orjson.loads(env.save(0))["game"]
        if raw!=c.orjson.loads(pre_reject):
            raise ValueError("Engine state mutated by the rejected stale action")
        obs=env.observe()
        game.step(7,after[0])
        if raw["players"][7]["pending"]==c.orjson.loads(game.state_json())["players"][7]["pending"]:
            raise ValueError("The ordinary next choice did not consume the Discover")
        assert obs["ready"][7] and obs["action_mask"][7,after[0]]
    return dict(turn=raw["turn"],events=events,error=error,states_identical=True,learner_terminal_rank=6)


def main(mode):
    evidence=mix.read(t.OUT/"diagnostic-reproduction.json")
    t.store.freeze(t.OUT/"protocol-v3.json",dict(previous=r.train.sha(t.OUT/"protocol-v2.json"),
        evidence=r.train.sha(t.OUT/"diagnostic-reproduction.json"),code=r.train.sha(Path(__file__)),
        change="On the learner's native terminal step only, a recorded opponent's pre-observed legal EndTurn can become illegal when an earlier seat gives it a Discover. Preserve the unmodified native transition, learner reward and rank; the opponent is still at a real choice. Require the complete native fixture to match the sequential post-state. Other rejections remain fatal. Identical rule for every policy. Replay every parent/economic canonical block first and verify its archived trajectory. No weights, games, draws, rewards, checkpoints or thresholds replaced."))
    engine,bank,cat,parents,_ = r.train.field.inputs()
    proof=fixture(engine,evidence)
    t.store.freeze(t.OUT/"diagnostic-resolved.json",proof)
    if mode=="fixture":
        return
    field=mix.fields(bank,mix.read(c.direct.pilot.DATA/"banks/train.json"))[0][0]
    net=c.load_policy(mix.read(r.base.donor.HEAD)["path"],"cuda")
    experts=t.ppo.d.controls.experts(cat,mix.read(c.direct.pilot.DATA/"banks/train.json"))
    with mix.research.run_lock(t.OUT):
        for s,(path,h) in parents.items():
            r.train.old.expect_sha(path,h)
            parent=c.load_policy(path,"cuda")
            for role in ("economic","parent"):
                for key in mix.DEV_BLOCKS:
                    if t.paused():return
                    dest=t.OUT/"baseline-replay"/f"{s}-{role}-{key}.json"
                    if dest.exists():continue
                    ref=(r.opening.OUT/"dev"/f"24-{s}" if role=="economic" else mix.OUT/"dev"/f"parent-{s}")/f"{key}.json.gz"
                    with deferred_opponent_discover() as events:
                        _,_,rows=mix.games.rollout(engine,field[0],net if role=="economic" else parent,key,t.ppo.N,
                            experts[s] if role=="economic" else None,trace=True,source_order=field[1])
                    for old,new in zip(c.read_gz(ref),rows,strict=True):
                        if (not new["sources"] or (old["sources"] and old["sources"]!=new["sources"])
                                or any(old[k]!=new[k] for k in old if k!="sources")):
                            raise ValueError("Matched control changed on recovery")
                    t.store.freeze(dest,dict(games=len(rows),old=r.train.sha(ref),events=events,
                        data_sha=c.sha(c.canonical(rows))))
    with deferred_opponent_discover() as events:
        try:
            t.main("train")
        finally:
            if events:
                t.store.freeze(t.OUT/"deferred"/(c.sha(c.canonical(events))+".json"),events)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fixture","train"))
    t.torch.set_num_threads(1)
    main(parser.parse_args().mode)
