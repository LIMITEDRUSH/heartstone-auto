"""Greedy normal-start terminal games with an optional deployable public-state scorer."""
import evaluate_operating_policy37 as dev

np, c, L = dev.np, dev.c, dev.exam.L


class SourceSeats(c.MappedSeats):
    def __init__(self, env, bank, start, source_order):
        count = env.n_slots // 8
        super().__init__(env, bank, list(range(count)), [start] * count)
        self.sources = source_order
        self.exposures = [[] for _ in range(count)]

    def draw(self, game, episode, seat, turn, label, count):
        index = super().draw(game, episode, seat, turn, label, count)
        if self.sources is not None and label == "board":
            band = turn if turn in self.bank else min(self.turns, key=lambda x: (abs(x-turn), -x))
            self.exposures[game].append([turn, seat, self.sources[band][index]])
        return index


def rollout(engine, bank, model, start, count, score=None, *, trace=False, source_order=None):
    env = dev.exam.fnd.env_at(engine, count, start)
    seats = SourceSeats(env, bank, start, source_order)
    filt = c.action_filter(model, env.n_slots)
    live = np.ones(count, bool)
    ranks = np.zeros(count, np.int64)
    paid = np.zeros(count, np.int64)
    rows = []
    if trace:
        for lane in range(count):
            native = c.orjson.loads(env.save(lane))["game"]["seed"]
            rows.append(dict(native_seed=native, actions=[], upgrades=[], end_turn=[], paid_legal=0, paid_declined=0))
    for _ in range(4000):
        obs, own, acts = c.observation(env, seats, live)
        if len(own):
            lanes = own // 8
            feats, cards = obs["features"][own], obs["cards"][own]
            masks, logits = c.policy_scores(model, obs, own, filt)
            if score is not None:
                logits = score(feats, cards, logits, lanes)
            if not np.array_equal(np.isfinite(logits), masks):
                raise ValueError("Model changed the effective action support")
            actions = logits.argmax(1)
            acts[own] = actions
            filt.record(own, actions)
            paid[lanes] += (actions == L.A_UPGRADE) & (feats[:, 11] > 0)
            if trace:
                for j, (lane, action) in enumerate(zip(lanes, actions, strict=True)):
                    row = rows[lane]
                    turn, tier, cost = [int(round(float(feats[j,i])*s)) for i,s in ((0,20),(10,6),(11,10))]
                    if cost > 0 and masks[j, L.A_UPGRADE]:
                        row["paid_legal"] += 1
                        row["paid_declined"] += int(action != L.A_UPGRADE)
                    if action == L.A_UPGRADE:
                        row["upgrades"].append(dict(turn=turn, from_tier=tier, price=cost, decision=len(row["actions"])))
                    if action == L.A_END:
                        board = feats[j, slice(*L.F["board"])].reshape(L.N_BOARD, L.MINION_F)
                        row["end_turn"].append(dict(turn=turn, tier=tier, size=int(board[:,0].sum()),
                                                    total_atk_hp=int(round(10*float(board[:,1:3].sum())))))
                    row["actions"].append(int(action))
        done, info = c.step(env, live, acts, obs)
        ranks[done] = info["placement"][done*8]
        if not live.any():
            if not ((1 <= ranks) & (ranks <= 8)).all():
                raise ValueError("Missing terminal ranks")
            if trace:
                for i, row in enumerate(rows):
                    row.update(placement=int(ranks[i]), sources=seats.exposures[i])
            return ranks, paid, rows
    raise RuntimeError("Roster still active at terminal guard")
