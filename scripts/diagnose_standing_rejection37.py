"""Replay the original blocked training-field block; keep failed pre-state for exact diagnosis."""
from unittest.mock import patch
import train_public_standing_ppo37 as t

r, mix, c, np = t.r, t.mix, t.c, t.np
SEED, KEY, N = 29003, 1442000320, t.ppo.N


def main():
    engine, bank, cat, _, _ = r.train.field.inputs()
    raw = mix.read(c.direct.pilot.DATA / "banks/train.json")
    field = mix.fields(bank, raw)[0][0]
    net = c.load_policy(mix.read(r.base.donor.HEAD)["path"], "cuda")
    expert = t.ppo.d.controls.experts(cat, raw)[SEED]
    model, _ = t.create(cat, SEED)
    t.read_checkpoint(mix.read(t.OUT / "lock-032.json")[f"{SEED}-standings"], model, None, SEED, "standings", 32)
    model.eval()
    models = mix.read(t.study.OUT / "locked.json")
    problem = {}

    def replay(capture):
        step = 0

        def inspect(env, live, acts, obs):
            nonlocal step
            active = np.repeat(live, 8)
            ready = active & obs["ready"]
            if not obs["action_mask"][np.where(ready)[0], acts[ready]].all():
                raise ValueError("Observed a different, pre-step mask failure")
            if capture and step == problem["step"]:
                lane = problem["lane"]
                blob = c.orjson.loads(env.save(lane))
                path = t.RUN / "diagnostic" / "failed-pre.json.gz"
                snap = c.gzip_write(path, blob)
                problem.update(snapshot=str(path), snapshot_sha=snap, native=blob["game"]["seed"],
                    lane_actions=acts[8*lane:8*lane+8].tolist(),
                    lane_ready=obs["ready"][8*lane:8*lane+8].tolist())
            _, done, info = env.step(acts)
            bad = np.flatnonzero(active & info["rejected"])
            if len(bad):
                slot = int(bad[0])
                identity = dict(step=step, slot=slot, lane=slot//8, seat=slot%8,
                    action=int(acts[slot]), ready=bool(ready[slot]),
                    mask_legal=bool(obs["action_mask"][slot,acts[slot]]), rejected=bad.tolist())
                if capture and any(problem[k]!=v for k,v in identity.items()):
                    raise ValueError("Replay did not reproduce failure")
                problem.update(identity)
                raise Reproduced
            stop = np.flatnonzero(live & done[::8])
            live[stop] = False
            step += 1
            return stop, info

        actor = t.factory(models, SEED, "standings")(expert, model, N, KEY)
        try:
            with patch.object(c,"step",inspect):
                mix.games.rollout(engine,field[0],net,KEY,N,actor,trace=True,source_order=field[1])
        except Reproduced:
            return
        raise ValueError("Original block completed without the reported rejection")

    for capture in (False, True):
        replay(capture)
    t.store.freeze(t.OUT/"diagnostic-reproduction.json",dict(seed=SEED,block=KEY,**problem))
    print(problem, flush=True)


class Reproduced(Exception):
    pass


if __name__ == "__main__":
    t.torch.set_num_threads(1)
    main()
