"""Read actual training encounters from the first eight lanes of a fresh rollout cohort."""
from collections import defaultdict

import numpy as np
import orjson


TURNS = range(6, 13)


def strength(board):
    return sum(m["atk"] + m["hp"] for m in board)


class EncounterAudit:
    """Transparent FirstEpisode wrapper. Assign the live RecordedSeats instance to seats."""

    def __init__(self, env, cohort_seed, source_rows):
        self.env = env
        self.seed = int(cohort_seed)
        self.seats = None
        self.control = tuple(env.controlled)
        self.count = min(8, len(env.active))
        self.sources = defaultdict(list)
        for row in source_rows or ():
            self.sources[row["turn"]].append(row["source_game"])
        if self.control != (tuple(range(8)) if self.sources else (0,)):
            raise ValueError("Audit received a different seat assignment")
        self.obs = None
        self.last_turn = [0] * self.count
        self.draws = {}
        self.reached = set()
        self.fights = {}
        self.terminals = {}
        self.hazards = {}
        self._last_draw = {}

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _inspect(self, game, lane, label):
        self.hazards[lane] = dict(truncated_combats=game["truncated_combats"],
                                  turn_cap=game["turn_limit_end"], stopped=game.get("stopped_reason"))
        for pair in game["last_combats"]:
            turn = pair["turn"]
            if turn not in TURNS or 0 not in (pair["a"], pair["b"]):
                continue
            key = (lane, turn)
            if key in self.fights:
                continue
            scouts = [(i, s["board"]) for i, s in enumerate(game["players"][0]["scouted"])
                      if s["turn"] == turn]
            ghost = pair["b"] is None
            if not scouts and ghost:
                self.fights[key] = dict(turn=turn, opponent=None, ghost=True, attack_health=None,
                                        source=None, sample_turn=None, attribution="unresolved_ghost",
                                        evidence=label)
                continue
            if len(scouts) != 1:
                raise ValueError("Ambiguous actual opponent in battle's native scout record")
            opponent, board = scouts[0]
            if opponent == 0 or (not ghost and opponent not in (pair["a"], pair["b"])):
                raise ValueError("Combat and scout seat disagree")
            draw = self.draws.get((lane, turn, opponent))
            self.fights[key] = dict(turn=turn, opponent=opponent, ghost=ghost, attack_health=strength(board),
                                    source=None if ghost or draw is None else draw["source"],
                                    sample_turn=None if ghost or draw is None else draw["sample_turn"],
                                    attribution="ghost" if ghost else ("script" if not self.sources else
                                                ("injection" if draw else "unresolved_seat")),
                                    evidence=label)

    def observe(self):
        self.obs = obs = self.env.observe()
        width = len(self.control)
        for lane in range(self.count):
            slot = width * lane
            if not obs["ready"][slot] or obs["features"][slot, 1] != 0:
                continue
            turn = int(round(20 * obs["features"][slot, 0]))
            if turn > self.last_turn[lane]:
                self.last_turn[lane] = turn
                if turn in TURNS:
                    self.reached.add((lane, turn))
                if 7 <= turn <= 13:
                    self._inspect(orjson.loads(self.env.save(lane))["game"], lane, "native")
        return obs

    def _injections(self, lane):
        if self.seats is None:
            return
        for seat in range(1, 8):
            slot = lane * 8 + seat
            tag = self.seats.done.get(slot)
            if tag is None or tag == self._last_draw.get(slot):
                continue
            self._last_draw[slot] = tag
            episode, turn = tag
            if episode != 0 or turn not in TURNS:
                continue
            available = min(self.seats.turns, key=lambda t: (abs(t-turn), -t))
            entries = self.seats.bank[available]
            if len(entries) != len(self.sources[available]) or self.seed != self.seats.seed:
                raise ValueError("Training source order or cohort seed differs from injection")
            index = self.seats.draw(lane, episode, seat, turn, "board", len(entries))
            self.draws[lane, turn, seat] = dict(seat=seat, sample_turn=available,
                                               source=self.sources[available][index], entry=index)

    def _replay_terminal(self, clone, ready, actions, place):
        # BatchEnv resets before returning the last controlled seat's terminal. Replay its
        # last atomic step on an isolated native Game clone, including the original bot pass.
        for j, seat in enumerate(self.control):
            if ready[j] and not clone.is_over() and clone.needs_action(seat):
                clone.step(seat, int(actions[j]))
        for _ in range(10_000):
            if clone.is_over():
                break
            progressed = False
            for seat in range(8):
                if seat not in self.control and clone.needs_action(seat):
                    clone.bot_play(seat)
                    progressed = True
            if any(clone.needs_action(s) for s in self.control) or not progressed:
                break
        if clone.placements()[0] != place:
            raise ValueError("Terminal reconstruction disagrees with native learner placement")
        return orjson.loads(clone.state_json())

    def step(self, actions):
        width = len(self.control)
        clones = {}
        live = np.flatnonzero(self.env.active[:self.count])
        if self.sources and self.seats is None:
            raise ValueError("Live injected seats were not attached")
        for raw in live:
            lane = int(raw)
            self._injections(lane)
            start = width * lane
            ready = self.obs["ready"][start:start + width]
            active_actions = actions[start:start + width][ready]
            # An end action can synchronously resolve combat. Other reset causes are
            # recorded as unretained when the native state is already on its next episode.
            if np.any(active_actions == 0):
                clones[lane] = self.env.game(lane)
        rewards, done, info = self.env.step(actions)
        for raw in live:
            lane = int(raw)
            start = width * lane
            if np.any(info["rejected"][start:start + width]):
                raise ValueError("Rejected training action in audited lane")
            if not done[start]:
                continue
            place = int(info["placement"][start])
            if not 1 <= place <= 8:
                raise ValueError("Unexpected terminal placement in a training trajectory")
            if self.env.episode_index(lane) == 0:
                self._inspect(orjson.loads(self.env.save(lane))["game"], lane, "native")
                evidence = "native"
            elif lane in clones:
                sl = slice(start, start + width)
                game = self._replay_terminal(clones[lane], self.obs["ready"][sl], actions[sl], place)
                self._inspect(game, lane, "terminal_replay")
                evidence = "terminal_replay"
            else:
                evidence = "unretained_reset"
            self.terminals[lane] = dict(lane=lane, placement=place, last_recruit=self.last_turn[lane],
                                        terminal_evidence=evidence, last_observed_guards=self.hazards.get(lane))
        return rewards, done, info

    def finish(self):
        if len(self.terminals) != self.count:
            raise ValueError("Incomplete sampled training cohort")
        rows = []
        for lane, turn in sorted(self.reached | self.fights.keys()):
            selections = [self.draws[lane, turn, s] for s in range(1, 8) if (lane, turn, s) in self.draws]
            rows.append(dict(lane=lane, turn=turn, reached=(lane, turn) in self.reached,
                             injections=selections, fight=self.fights.get((lane, turn))))
        return dict(cohort_seed=self.seed, sampled_lanes=self.count,
                    terminals=[self.terminals[i] for i in range(self.count)], lane_turns=rows)
