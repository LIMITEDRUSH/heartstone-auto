"""Collect complete eight-seat self-play games with the current public recruit policy."""
from dataclasses import replace
from pathlib import Path
import sys

import train_anchored_recruit37 as training

np, torch, mix = training.np, training.torch, training.mix
ALL_SEATS = tuple(range(8))
OUT = mix.research.OUT / "peer-recruit-v1"


class PeerTerminals:
    def __init__(self, native, cfg):
        self.native = native
        self.cfg = cfg
        if tuple(native.controlled) != ALL_SEATS:
            raise ValueError("Self-play requires all eight seats")
        self.alive = np.ones(native.n_slots, bool)
        self.finishes = []
        self.starts = []
        for lane in range(cfg.n_games):
            saved = training.c.orjson.loads(native.save(lane))
            if saved["index"] != 0 or any(p["previous_warband"] for p in saved["game"]["players"]):
                raise ValueError("Expected a fresh native lobby")
            self.starts.append(saved["game"]["seed"])

    def __getattr__(self, key):
        return getattr(self.native, key)

    def observe(self):
        for lane in np.flatnonzero(self.alive.reshape(-1, 8).any(1)):
            if self.native.episode_index(int(lane)) != 0:
                raise ValueError("A new game started before all eight placements were read")
        self.last = self.native.observe()
        self.last["ready"] &= self.alive
        return self.last

    def step(self, actions):
        idx = np.flatnonzero(self.last["ready"])
        if not self.last["action_mask"][idx, actions[idx]].all():
            raise ValueError("Self-play selected an action outside the native mask")
        rewards, dones, info = self.native.step(actions)
        if info["rejected"][self.alive].any() or np.any(rewards[self.alive & ~dones]):
            raise ValueError("Unexpected rejection or nonterminal native reward")
        dones &= self.alive
        rewards[~self.alive] = 0
        info["rejected"][~self.alive] = False
        for slot in np.flatnonzero(dones):
            rank = int(info["placement"][slot])
            if not 1 <= rank <= 8 or not np.isclose(rewards[slot], 1 - 2 * (rank-1) / 7):
                raise ValueError("Native terminal and placement reward disagree")
            self.finishes.append((int(slot), rank))
        self.alive[dones] = False
        if not self.alive.any():
            self.cfg.decisions_per_iter = 0
        return rewards, dones, info


def collect(model, cfg, key, n_games=8):
    local = replace(cfg, seed=key, n_games=n_games, opponents="league", learner_seats=ALL_SEATS,
                    snapshot_seats=ALL_SEATS[1:], decisions_per_iter=sys.maxsize)
    col = training.train.base.season_collector(local, torch.device("cuda"))
    if not col.learner.all() or col.library_seats is not None or col.level is not None:
        raise ValueError("Another controller is enrolled in peer self-play")
    col.env = env = PeerTerminals(col.env, local)
    col.filter = training.c.action_filter(model, env.n_slots)
    col.obs = env.observe()
    episodes, _ = col.collect(model)
    if (env.alive.any() or len(episodes) != 8 * n_games or any(col.open) or col.rejected or
            col.dropped or col.n_forced or col.n_actions != sum(len(e) for e, _ in episodes)):
        raise ValueError("Incomplete peer rollout")
    seats = []
    for (steps, rank), (slot, actual) in zip(episodes, env.finishes, strict=True):
        if (rank != actual or any(t[6] for t in steps[:-1]) or any(t[7] for t in steps) or
                not np.isclose(steps[-1][6], 1 - 2 * (rank-1) / 7)):
            raise ValueError("A trajectory contains a non-autonomous action or an incorrect return")
        paid = sum(int(t[3] == 3 and t[0][11] > 0) for t in steps)
        seats.append(dict(lane=slot//8, seat=slot%8, placement=rank, decisions=len(steps), paid=paid,
                          peak_tier=max(round(6*float(t[0][10])) for t in steps)))
    if any(sorted(s["placement"] for s in seats if s["lane"] == lane) != list(range(1,9))
           for lane in range(n_games)):
        raise ValueError("Self-play did not produce one complete ranking per enrolled lobby")
    return episodes, dict(native_keys=env.starts, seats=seats, seed=key, replay_seats=0,
                          placement_hist=np.bincount([r for _,r in episodes], minlength=9)[1:].tolist())


def smoke():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    _, _, catalog, _, ref = training.train.field.inputs()
    raw = mix.read(training.c.direct.pilot.DATA / "banks/train.json")
    prior = training.donor.war.Composition(catalog, raw)
    head = mix.read(training.donor.HEAD)
    training.train.old.expect_sha(Path(head["path"]), head["sha256"])
    net = training.Composed(training.c.load_policy(head["path"], "cuda"), prior,
                            mix.read(training.donor.ANCHOR)["weights"]).eval()
    key = 1_101_000_000
    training.train.old.stage1.set_seed(key)
    episodes, receipt = collect(net, training.config(19001), key, n_games=4)
    training.store.freeze(OUT / "collector-smoke.json", dict(**receipt, enrolled_lobbies=4,
        training_decisions=sum(len(e) for e,_ in episodes), source="native engineering self-play",
        transfer_evaluation=False, forced_actions=0, original_records_injected=0,
        donor=head["sha256"], prior=training.train.sha(training.donor.ANCHOR),
        training_bank_for_fixed_prior=ref["replay_banks"]["warmstart"], code=training.train.sha(Path(__file__))))
    print("Verified four native lobbies, eight complete peer trajectories each", flush=True)


if __name__ == "__main__":
    smoke()
