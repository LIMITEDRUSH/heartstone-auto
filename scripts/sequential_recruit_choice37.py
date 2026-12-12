"""Supported, entity-specific recruit alternatives and a sequential return estimator."""
import numpy as np


# Placement and magnet target odds within a selected hand instance stay with the
# original conditional policy. Auxiliary and move actions keep their original mass.
GROUP = np.full(245, -1, int)
GROUP[[0, 1, 3, 4, 5, 6]] = np.arange(6)
GROUP[8:30] = np.arange(6, 28)
GROUP[46:126] = 28 + np.arange(80) // 8
GROUP[126:196] = 38 + np.arange(70) // 7
FAMILY = np.r_[np.arange(6), np.repeat([6, 7, 8, 9, 10], [8, 7, 7, 10, 10])]
GROUP_COUNT = len(FAMILY)


def probabilities(reference):
    prob = np.exp(reference.astype(np.float64) - reference.max(axis=1, keepdims=True))
    return prob / prob.sum(axis=1, keepdims=True)


def menus(prob):
    mass = np.column_stack((prob[:, [0, 1, 3, 4, 5, 6]], prob[:, 8:30],
                            prob[:, 46:126].reshape(-1, 10, 8).sum(2),
                            prob[:, 126:196].reshape(-1, 10, 7).sum(2)))
    first = mass.argmax(1)
    rows = np.arange(len(mass))
    p0 = mass[rows, first].copy()
    mass[rows, first] = -1
    second = mass.argmax(1)
    return first, second, p0, mass[rows, second]


class PublicFeatures:
    def __init__(self, layout):
        pending = layout["GLOBAL_F"] + layout["N_QUESTS"] * layout["QUEST_F"]
        board = pending + layout["PENDING_KINDS"]
        hand = board + 7 * 34
        shop = hand + 10 * 43
        self.pending = pending
        self.zones = (slice(board, hand), slice(hand, shop), slice(shop, shop + 8 * 43))
        if (layout["ITEM_F"], layout["MINION_F"], layout["A_MOVE"]) != (43, 34, 196):
            raise ValueError("Unrecognized owner observation")

    def describe(self, f, ids, pair, masses, paid, visit):
        board, hand, shop = (f[zone].reshape(count, -1) for zone, count in zip(self.zones, (7, 10, 8), strict=True))
        n = int(np.count_nonzero(board[:, 0]))
        total = board[:, 1:3].sum(0)
        largest = board[:, 1:3].max(0)
        # All entries use the observation immediately preceding the choice.
        context = np.asarray([1., f[0], f[5], f[6], f[7], f[10], f[11], f[12],
                              n/7, hand[:, 0].sum()/10, shop[:, 0].sum()/8,
                              *np.arcsinh(total)/3, *np.arcsinh(largest)/3,
                              bool(paid), visit == 3, *masses], dtype=float)
        def entity(group):
            family = FAMILY[group]
            if family == 6:
                i = group-6
                item, cid, offset = shop[i], ids[17+i], 10
            elif family in (7, 8):
                i = group-(14 if family == 7 else 21)
                item, cid, offset = board[i], ids[i], 1
            elif family in (9, 10):
                i = group-(28 if family == 9 else 38)
                item, cid, offset = hand[i], ids[7+i], 10
            else:
                return np.zeros(7)
            if not item[0] or not cid:
                raise ValueError("Positive-mass entity has no visible item")
            return np.array([1., *np.arcsinh(item[offset:offset+2]), np.count_nonzero(ids[:7] == cid)/3,
                             np.count_nonzero(ids[7:17] == cid)/3,
                             1. if offset == 1 else item[1], 0. if offset == 1 else item[2]])
        left, right = pair
        x0, x1 = entity(left), entity(right)
        kind = np.eye(11)
        kinds = kind[FAMILY[right]]-kind[FAMILY[left]]
        delta = x1-x0
        conditioning = context[[1, 2, 4, 5, 6, 8, 9, 15]]
        contrast = np.r_[context, kinds, np.outer(kinds, conditioning).ravel(),
                         delta, np.outer(delta, conditioning).ravel()]
        baseline = np.r_[context, kind[FAMILY[left]], kind[FAMILY[right]], x0, x1]
        return baseline, contrast


def ridge(x, y, penalty):
    regularizer = np.eye(x.shape[1])*penalty
    regularizer[0, 0] = .025
    return np.linalg.solve(x.T @ x + regularizer, x.T @ y)


def learn(data, y, keep):
    take = keep & (data["picked"] >= 0)
    x, h, p = (data[k][take] for k in ("x", "h", "p"))
    chosen = data["picked"][take]
    center = p[:, 1] / p.sum(1)
    residual = (chosen-center)[:, None]*h
    design = np.column_stack((x, residual))
    coef = ridge(design, y[take], 40.)
    return dict(base=coef[:x.shape[1]].tolist(), effect=coef[x.shape[1]:].tolist(),
                actions=int(len(chosen)), observations=int(keep.sum()))


def shift(effect, p):
    return .45 * p.min(axis=-1) * np.tanh(effect/.65)


def backward(data, model, keep, reward=None, nuisance=None):
    """Return pre-update suffix labels and complete episode estimates; no weight clipping."""
    policy_effect = data["h"] @ model["effect"]
    nuisance = model if nuisance is None else nuisance
    effect = data["h"] @ nuisance["effect"]
    baseline = data["x"] @ nuisance["base"]
    p, picked = data["p"], data["picked"]
    change = shift(policy_effect, p)
    frac = p[:, 1] / p.sum(1)
    prob_ratio = np.where(picked == 1, 1 + change / p[:, 1],
                          np.where(picked == 0, 1 - change / p[:, 0], 1.))
    q = baseline + (picked-frac)*effect
    future = (data["utility"] if reward is None else reward).copy()
    ratios = np.ones(len(future))
    targets = np.zeros(len(picked))
    # At most one visit per trajectory in each stage. All forced decisions
    # and intervening economic-policy actions have importance ratio one.
    for stage in range(21, -1, -1):
        i = np.flatnonzero(keep & (data["stage"] == stage))
        lanes = data["episode"][i]
        if len(np.unique(lanes)) != len(lanes):
            raise ValueError("Repeated stage in one rollout")
        y = future[lanes]
        targets[i] = y
        future[lanes] = y + (prob_ratio[i]-1)*(y-q[i]) + change[i]*effect[i]
        ratios[lanes] *= prob_ratio[i]
    return targets, future, ratios
