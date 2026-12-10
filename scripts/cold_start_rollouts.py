"""Collect whole cohorts of episode-zero A1 trajectories on the restricted 37.2 task."""
import json
import sys
from dataclasses import replace

import numpy as np


def season_collector(cfg, device):
    import taverngym
    from bgagent.ppo import Collector
    from bgagent.rules import rules_config
    c = Collector(cfg, device)
    controls = tuple(sorted({0, *cfg.snapshot_seats}))
    # The Rust serde default for timewarp_enabled differs from the native default
    # when deserializing the upstream trainer's partial rules dictionary.
    overrides = {**rules_config("full"), "timewarp_enabled": True}
    c.env = taverngym.BatchEnv(cfg.n_games, seed=cfg.seed, controlled=controls,
                               config=overrides, threads=cfg.threads)
    default = json.loads(taverngym.BatchEnv(1, seed=0, controlled=(0,)).save(0))["game"]["cfg"]
    expected = {**default, "turn_action_caps": [50]}
    actual = json.loads(c.env.save(0))["game"]["cfg"]
    if actual != expected or actual["timewarp_enabled"] is not True or actual["timewarp_turns"] != [6, 9]:
        raise RuntimeError("Trainer rules differ from native 37.2 defaults plus the 50-action cap")
    c.obs = c.env.observe()
    return c


class FirstEpisode:
    """Mask a lane after its first learner terminal while the rest of the cohort finishes."""
    def __init__(self, env, config):
        self.native = env
        self.cfg = config
        self.width = len(env.controlled)
        self.active = np.ones(config.n_games, dtype=bool)
        self.timewarp_games = {6: set(), 9: set()}
        from bgagent import layout
        self.timewarp_bit = layout.F["pending"][0] + 8
        for g in range(config.n_games):
            state = json.loads(env.save(g))
            players = state["game"]["players"]
            if (state["index"] != 0 or len(players) != 8 or
                    any(p["previous_warband"] != [] for p in players)):
                raise ValueError("Cold cohort did not start with eight empty previous warbands")

    def __getattr__(self, name):
        return getattr(self.native, name)

    def observe(self):
        for game in np.flatnonzero(self.active):
            if self.native.episode_index(int(game)) != 0:
                raise RuntimeError("A restarted game reached the learner")
        o = self.native.observe()
        o["ready"] &= np.repeat(self.active, self.width)
        learner = o["features"][::self.width]
        turns = np.rint(learner[:, 0] * 20)
        shopping = o["ready"][::self.width] & (learner[:, self.timewarp_bit] > 0)
        for turn, games in self.timewarp_games.items():
            games.update(np.flatnonzero(shopping & (turns == turn)))
        return o

    def step(self, actions):
        # Native inactive lanes can autorestart internally. Their observations are
        # masked above; their rewards, terminals and penalties never reach the collector.
        inactive = np.repeat(~self.active, self.width)
        rewards, dones, info = self.native.step(actions)
        rewards[inactive] = 0
        dones[inactive] = False
        info["rejected"][inactive] = False
        self.active &= ~dones[::self.width]
        if not self.active.any():
            # Let the stock collector consume every last terminal reward and then
            # return all complete trajectories. It must not stop mid-cohort.
            self.cfg.decisions_per_iter = 0
        return rewards, dones, info


def collect_cold(model, cfg, device, bank, seed, quota):
    from optimize_recorded_boards import RecordedSeats
    if cfg.learner_seats != (0,):
        raise ValueError("Only learner seat zero is supported by the cold cohort")
    trajs = []
    counts = dict(observed_actions=0, rejected=0, dropped=0, injected_boards=0,
                  cold_cohorts=0, verified_empty_players=0, learner_minor_games=0, learner_major_games=0)
    decisions = 0
    while decisions < quota:
        cohort_seed = seed + counts["cold_cohorts"]
        if cohort_seed >= seed + 10_000:
            raise RuntimeError("Exceeded the reserved training seed block")
        local_cfg = replace(cfg, seed=cohort_seed, decisions_per_iter=sys.maxsize)
        c = season_collector(local_cfg, device)
        c.env = FirstEpisode(c.env, local_cfg)
        c.obs = c.env.observe()
        if tuple(c.env.controlled) != tuple(sorted({0, *cfg.snapshot_seats})):
            raise ValueError("Native script seat assignments changed")
        if cfg.snapshot_seats:
            c.library_seats = RecordedSeats(c.env, cfg.snapshot_seats, bank, cohort_seed)
        completed, _ = c.collect(model)
        if c.env.active.any() or len(completed) != cfg.n_games or c.dropped:
            raise RuntimeError("Cold rollout did not complete every initial learner seat")
        if any(c.open):
            raise RuntimeError("Masked lanes unexpectedly produced a partial trajectory")
        admitted = sum(len(traj) for traj, _ in completed)
        if admitted != c.n_actions:
            raise RuntimeError("Cold rollout admitted unexpected actions")
        trajs.extend(completed)
        decisions += admitted
        counts["cold_cohorts"] += 1
        counts["verified_empty_players"] += 8 * len(completed)
        counts["observed_actions"] += c.n_actions
        counts["rejected"] += c.rejected
        counts["dropped"] += c.dropped
        counts["learner_minor_games"] += len(c.env.timewarp_games[6])
        counts["learner_major_games"] += len(c.env.timewarp_games[9])
        if c.library_seats:
            counts["injected_boards"] += sum(len(rows) for rows in c.library_seats.given.values())
    return trajs, counts
