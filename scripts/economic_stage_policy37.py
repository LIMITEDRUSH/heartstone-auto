"""A visible-state policy for jointly choosing investment timing and recruit operations."""
import numpy as np

import opening_economy37 as economy
import train_investment_gate37 as investment

L = economy.L
STARTS = (2, 5, 8, 11)
MODES = ("donor", "investment", "operations", "both")


def features(f, cards):
    return investment.features(f, cards)


def predict(params, x):
    if params is None:
        return np.zeros(len(x), dtype=int)
    z = np.column_stack((np.ones(len(x)), np.clip((x - params["mean"]) / params["scale"], -4, 4)))
    gains = z @ np.asarray(params["weights"])
    uncertainty = np.sqrt(np.maximum(0, np.einsum("ni,kij,nj->nk", z, params["covariance"], z)))
    adjusted = gains - 0.5 * uncertainty - 0.10
    return np.column_stack((np.zeros(len(x)), adjusted)).argmax(1)


def fit_stage(rows):
    x = np.asarray([r["x"] for r in rows])
    ranks = np.asarray([r["ranks"] for r in rows])
    y = ranks[:, :1] - ranks[:, 1:]
    mean, scale = x.mean(0), np.maximum(0.1, x.std(0))
    z = np.column_stack((np.ones(len(x)), np.clip((x - mean) / scale, -4, 4)))
    ridge = np.eye(z.shape[1]) * 0.15 * len(z)
    ridge[0, 0] = 1
    inv = np.linalg.inv(z.T @ z + ridge)
    w = inv @ z.T @ y
    err = y - z @ w
    cov = [inv @ ((z.T * v**2) @ z) @ inv for v in err.T]
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=w.tolist(),
                covariance=np.asarray(cov).tolist(), fit_roots=len(rows),
                constant_option=int(ranks.mean(0).argmin()))


class Policy:
    """One stage assignment from its first visible decision, fixed until the next boundary."""
    def __init__(self, expert, stages, count, *, probe=None, arm=0, prefix=None):
        self.expert = expert
        self.stages = stages
        self.stage = np.full(count, -2, int)
        self.mode = np.zeros(count, int)
        self.probe, self.arm, self.prefix = probe, arm, prefix
        self.roots = {}
        self.history = [[] for _ in range(count)]

    def __call__(self, f, cards, logits, lanes):
        turns = np.rint(f[:, 0] * 20).astype(int)
        active = np.searchsorted(STARTS, turns, side="right") - 1
        for stage in np.unique(active[self.stage[lanes] != active]):
            ix = np.flatnonzero((self.stage[lanes] != active) & (active == stage))
            idx = lanes[ix]
            self.stage[idx] = stage
            if stage < 0:
                continue
            x = features(f[ix], cards[ix])
            mode = predict(self.stages.get(str(stage)), x)
            if stage == self.probe:
                mode[:] = self.arm
                for j, lane in enumerate(idx):
                    obs = (f[ix[j]], cards[ix[j]], np.isfinite(logits[ix[j]]))
                    self.roots[int(lane)] = (x[j].tolist(), [investment.c.array_sha(v) for v in obs])
            elif self.probe is not None and stage < self.probe:
                preset = self.prefix[idx, stage]
                mode = np.where(preset < 0, mode, preset)
            self.mode[idx] = mode
            for lane, chosen, turn in zip(idx, mode, turns[ix], strict=True):
                self.history[int(lane)].append([int(turn), int(chosen)])
        modes = self.mode[lanes]
        anchor = np.broadcast_to(self.expert.anchor, (len(f), len(self.expert.anchor)))
        base = self.expert.prior.project(f, cards, logits, anchor)
        ix = np.flatnonzero(modes != 0)
        if not len(ix):
            return base
        alt = self.expert(f[ix], cards[ix], logits[ix], lanes[ix])
        out = base.copy()
        use_operations = modes[ix] >= 2
        out[ix[use_operations]] = alt[use_operations]
        u = L.A_UPGRADE
        hybrid = np.flatnonzero((modes[ix] != 3) & np.isfinite(base[ix, u]) & (f[ix, 11] > 0))
        if len(hybrid):
            dest = ix[hybrid]
            reference = np.where((modes[dest] == 1)[:, None], alt[hybrid], base[dest])
            # Transfer only the paid action's margin over the strongest legal other action.
            target = out[dest].copy()
            ref_u = reference[:, u].copy()
            target[:, u] = -np.inf
            reference[:, u] = -np.inf
            ref_best, dest_best = reference.max(1), target.max(1)
            has_other = np.isfinite(ref_best) & np.isfinite(dest_best)
            out[dest[has_other], u] = dest_best[has_other] + (ref_u[has_other] - ref_best[has_other])
        return out
