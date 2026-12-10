"""Capture complete pre-action states on the 37.2 validation field without changing the policy."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import orjson
import torch

import evaluate_direct_full37 as direct
from curriculum37_model import action_filter, load_policy
from optimize_recorded_boards import RecordedSeats


REPORT = direct.REPORT.parent / "upgrade-forks"
LOCAL = direct.ROOT.parent / "upgrade-forks-v1"
START = 1_791_000_000
HALLS = 48
MODELS = (19001, 29003)
WINDOWS = ("early_paid_or_free", "middle_paid", "late_paid", "free")
WIDTH = 8
INFERENCE = 32
STATES_PER_SHARD = 4
storage = direct.run


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return orjson.dumps(obj, option=orjson.OPT_SORT_KEYS | orjson.OPT_NON_STR_KEYS)


def array_sha(x):
    return sha(np.ascontiguousarray(x).tobytes())


def gzip_write(path, data):
    payload = gzip.compress(orjson.dumps(data, option=orjson.OPT_NON_STR_KEYS), compresslevel=4, mtime=0)
    storage.durable(path, lambda f: f.write(payload))
    return sha(payload)


def read_gz(path):
    return orjson.loads(gzip.decompress(path.read_bytes()))


def native_seed(hall):
    mix = direct.audit.splitmix64
    return mix(mix(START ^ mix(hall)))


class MappedSeats(RecordedSeats):
    """A cloned lane sees precisely the draw keyed to its original hall and future."""
    def __init__(self, env, bank, original_halls, draw_seeds):
        super().__init__(env, tuple(range(1, 8)), bank, START)
        self.original_halls = original_halls
        self.draw_seeds = draw_seeds

    def draw(self, game, episode, seat, turn, label, count):
        original = self.original_halls[game]
        seed = self.draw_seeds[game]
        key = f"{seed}/{original}/{episode}/{seat}/{turn}/{label}".encode()
        return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % count


def observation(env, seats, live):
    obs = env.observe()
    active = np.repeat(live, WIDTH)
    if seats.prepare(obs, active):
        obs = env.observe()
    ready = obs["ready"] & active
    own = WIDTH * np.flatnonzero(ready[::WIDTH])
    ready[::WIDTH] = False
    other = np.flatnonzero(ready)
    actions = np.zeros(env.n_slots, dtype=np.int64)
    actions[other] = seats.actions(obs, other)
    return obs, own, actions


@torch.inference_mode()
def policy_scores(net, obs, slots, filt):
    feats, cards = obs["features"][slots], obs["cards"][slots]
    mask = filt.apply(feats, obs["action_mask"][slots], slots)
    scores = np.empty(mask.shape, np.float32)
    for pos in range(0, len(slots), INFERENCE):
        size = min(INFERENCE, len(slots)-pos)
        # Constant input shape across collection and fork arms yields stable greedy tie breaking.
        ix = pos + np.minimum(np.arange(INFERENCE), size-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(*(torch.from_numpy(x[ix]).to("cuda") for x in (feats, cards, mask)))[0]
        scores[pos:pos+size] = out[:size].float().cpu().numpy()
    if len(slots) and (not np.array_equal(np.isfinite(scores), mask) or not mask.any(axis=1).all()):
        raise ValueError("Policy scores and effective legal mask disagree")
    return mask, scores


def step(env, live, actions, obs):
    active = np.repeat(live, WIDTH)
    active_ready = np.flatnonzero(active & obs["ready"])
    if not obs["action_mask"][active_ready, actions[active_ready]].all():
        raise ValueError("Illegal action on a live native seat")
    reward, done, info = env.step(actions)
    if info["rejected"][active].any():
        raise ValueError("Rejected action on a live native seat")
    stopped = np.flatnonzero(live & done[::WIDTH])
    if not np.allclose(reward[::WIDTH][live & ~done[::WIDTH]], 0):
        raise ValueError("Nonterminal learner reward")
    if len(stopped):
        ranks = info["placement"][stopped*WIDTH]
        if not ((ranks >= 1) & (ranks <= 8)).all() or not np.allclose(reward[stopped*WIDTH], 1-2*(ranks.astype(float)-1)/7):
            raise ValueError("Terminal reward or placement changed")
    live[stopped] = False
    return stopped, info


def seal_lane(env, lane, filt, seats):
    slots = slice(lane*WIDTH, (lane+1)*WIDTH)
    return dict(native=orjson.loads(env.save(lane)), logical_hall=seats.original_halls[lane],
                sampler_seed=seats.draw_seeds[lane], sampler_rng=seats.rng.bit_generator.state,
                sampler_done=[seats.done.get(lane*WIDTH+s) for s in range(WIDTH)],
                filter={key:getattr(filt, key)[slots].tolist() for key in ("turn","moves","cancels")})


def lane_hash(data):
    # JSON stdlib preserves NumPy PCG's 128-bit state while orjson only supports u64.
    return sha(json.dumps(data, separators=(",",":"), sort_keys=True).encode())


def windows(turn, price):
    if turn <= 3:
        return "early_paid_or_free", 1, 3
    if turn <= 8 and price == 0:
        return "free", 4, 8
    if turn <= 5:
        return "middle_paid", 4, 5
    if turn <= 8:
        return "late_paid", 6, 8
    return None


def fresh(engine, n):
    return engine.BatchEnv(n, seed=START, controlled=tuple(range(8)), config=storage.old.full_rules(), threads=6)


def collect(seed, engine, policy, bank, catalog, helper, n=HALLS):
    public_path = REPORT / f"states-{seed}.json"
    path = LOCAL / f"states-{seed}.json.gz"
    if public_path.exists():
        public = direct.audit.read(public_path)
        if public["native_snapshots_sha256"] != storage.FINGERPRINT(path):
            raise ValueError("A captured state archive differs")
        return public, read_gz(path)
    env = fresh(engine, n)
    seats = MappedSeats(env, bank, list(range(n)), [START]*n)
    filt = action_filter(policy, env.n_slots)
    live = np.ones(n, bool)
    sources = []
    for h in range(n):
        raw = env.save(h).encode()
        st = orjson.loads(raw)
        if (st["game"]["seed"] != native_seed(h) or st["index"] or len(st["game"]["players"]) != 8
                or any(p["previous_warband"] for p in st["game"]["players"])
                or not st["game"]["cfg"]["timewarp_enabled"]):
            raise ValueError("Unexpected recorded-diagnostic cold start")
        sources.append(dict(hall=h, hall_native_seed=native_seed(h), initial_sha256=sha(raw),
                            actions=[], placement=None))
    retained = {}
    steps_per_turn = Counter()
    for _ in range(4000):
        obs, own, act = observation(env, seats, live)
        mask, scores = policy_scores(policy, obs, own, filt)
        chosen = scores.argmax(1)
        for j, slot in enumerate(own):
            h = int(slot)//WIDTH
            f, cards = obs["features"][slot], obs["cards"][slot]
            turn = int(round(float(f[0])*20))
            preferred = int(chosen[j])
            index = len(sources[h]["actions"])
            sources[h]["actions"].append(preferred)
            ordinal = steps_per_turn[h,turn]
            steps_per_turn[h,turn] += 1
            price = round(float(f[11])*10)
            group = windows(turn, price) if not f[1] and mask[j,3] and mask[j].sum()>1 else None
            if group is None:
                continue
            window, start, end = group
            target_turn = start + h % (end-start+1)
            target_decision = (0,3,7)[(h//(end-start+1)) % 3]
            priority = (preferred != 3, abs(turn-target_turn), abs(ordinal-target_decision), index)
            key = (h,window)
            if key in retained and priority >= retained[key][0]:
                continue
            alternate = scores[j].copy()
            alternate[3] = -np.inf
            non = int(alternate.argmax())
            sealed = seal_lane(env, h, filt, seats)
            state_id = f"{seed}.{h:02d}.{window}"
            meta = dict(seed=seed, hall=h, hall_native_seed=native_seed(h), state_id=state_id,
                        state_sha256=lane_hash(sealed), initial_sha256=sources[h]["initial_sha256"],
                        action_index=index, window=window, turn=turn, decision_in_turn=ordinal,
                        target_turn=target_turn, target_decision=target_decision, price=price,
                        preferred_upgrade=preferred==3, preferred_action=preferred, best_non_upgrade_action=non,
                        preferred_score=float(scores[j,preferred]), upgrade_score=float(scores[j,3]),
                        non_upgrade_score=float(scores[j,non]), score_sha256=array_sha(scores[j]),
                        filtered_mask_sha256=array_sha(mask[j]), native_mask_sha256=array_sha(obs["action_mask"][slot]),
                        legal_actions=int(mask[j].sum()), root=helper.visible_snapshot(f, cards, catalog))
            # Store all behaviorally relevant bytes including external sampler bookkeeping.
            # Its unused PCG state contains 128-bit integers; serialize it losslessly.
            sealed["sampler_rng_json"] = json.dumps(sealed.pop("sampler_rng"),sort_keys=True)
            retained[key] = (priority, meta, sealed)
        filt.record(own, chosen)
        act[own] = chosen
        stopped, info = step(env, live, act, obs)
        for h in stopped:
            sources[h]["placement"] = int(info["placement"][h*WIDTH])
        if not live.any():
            break
    if live.any():
        raise ValueError("Unfinished capture")
    ordered = sorted(retained, key=lambda k:(k[0], WINDOWS.index(k[1])))
    archive = {retained[k][1]["state_id"]:retained[k][2] for k in ordered}
    snapshot_sha = gzip_write(path, archive)
    public = dict(seed=seed, original_hall_count=n, source_games=sources,
                  states=[retained[k][1] for k in ordered], native_snapshots_sha256=snapshot_sha,
                  archive_path=path.name, capture_source_sha256=storage.FINGERPRINT(Path(__file__)))
    storage.freeze(public_path, public)
    return public, archive
