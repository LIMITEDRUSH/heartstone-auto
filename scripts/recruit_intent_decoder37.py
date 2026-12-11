"""Aggregate a flat native action distribution by engine action type and source."""
import numpy as np

import curriculum37_model as model


GROUPS = model.TYPE_GROUPS
WIDTH = 10
FAMILY = np.repeat(np.arange(len(GROUPS)), [b-a for a, b in GROUPS])
SOURCE = []
for k, (a, b) in enumerate(GROUPS):
    for action in range(a, b):
        if a == 46:
            slot = (action-46)//8
        elif a == 126:
            slot = (action-126)//7
        elif a == 197:
            slot = (action-196)//7
        else:
            slot = action
        SOURCE.append((k, slot))
ENT_START = np.asarray([i for i, v in enumerate(SOURCE) if i == 0 or v != SOURCE[i-1]])
ENTITY = np.repeat(np.arange(len(ENT_START)), np.diff(np.r_[ENT_START, len(FAMILY)]))
FAM_START = np.asarray([a for a, _ in GROUPS])
ENTITY_GROUP_START = ENTITY[FAM_START]
FAMILY_CHANNEL = np.asarray([0 if a == 8 else 1 if a == 16 else 2 if a in (46, 126) else 3 for a, _ in GROUPS])


def aggregate(z, start, index, kind):
    peak = np.maximum.reduceat(z, start, axis=1)
    safe = np.where(np.isfinite(peak), peak, 0)
    if kind == "mass":
        values = np.exp(z-safe[:, index])
    elif kind == "count":
        values = np.isfinite(z).astype(z.dtype)
    else:
        raise ValueError(kind)
    total = np.add.reduceat(values, start, axis=1)
    return peak, np.log(np.maximum(1., total))


def decode(z, params, late, kind):
    """Within each level interpolate between best concrete code and total mass."""
    p = np.asarray(params, dtype=z.dtype).reshape(-1, 2, 5)
    w = p[np.arange(len(z)) if len(p) != 1 else np.zeros(len(z), int), late.astype(int)]
    ep, gap = aggregate(z, ENT_START, ENTITY, kind)
    offset = w[:, 4, None]*gap
    fp, total = aggregate(z, FAM_START, FAMILY, kind)
    new_peak = np.maximum.reduceat(ep+offset, ENTITY_GROUP_START, axis=1)
    live = np.isfinite(fp)
    family_delta = np.zeros_like(fp)
    family_delta[live] = fp[live]-new_peak[live]+total[live]
    shift = w[:, FAMILY_CHANNEL]*family_delta
    return z+offset[:, ENTITY]+shift[:, FAMILY]


class Policy:
    def __init__(self, expert, params, kind, n):
        self.expert, self.params, self.kind = expert, np.atleast_2d(params), kind
        self.changed = np.zeros(n, int)
        self.family_changed = np.zeros(n, int)
        self.paid_add = np.zeros(n, int)
        self.paid_drop = np.zeros(n, int)

    def __call__(self, f, ids, raw, lanes):
        score = self.expert(f, ids, raw, lanes)
        # Limit the intervention to ordinary recruitment. All native prompts and
        # combat decisions keep their original score, including the hero choice.
        use = np.flatnonzero((f[:, model.layout.F["pending"][0]] > 0) & (np.isfinite(score).sum(1) > 1))
        if not len(use) or not self.params.any():
            return score
        lane = lanes[use]
        original = score[use]
        new = decode(original, self.params if len(self.params) == 1 else self.params[lane], f[use, 0] >= .275, self.kind)
        old, act = original.argmax(1), new.argmax(1)
        self.changed[lane] += act != old
        self.family_changed[lane] += FAMILY[act] != FAMILY[old]
        price = f[use, 11] > 0
        self.paid_add[lane] += (act == 3) & (old != 3) & price
        self.paid_drop[lane] += (act != 3) & (old == 3) & price
        score[use] = new
        return score
