"""Estimate the effect of preassigned early payment exploration shifts within each training update."""
import argparse
from pathlib import Path

import train_sequential_payment37 as fit

OUT = fit.OUT / "exploration"
np, c, mix, r, store = fit.np, fit.c, fit.mix, fit.r, fit.store
STOPS = (16, 64, 192)


def metrics(rows):
    x = fit.coverage(rows)
    ranks = np.array([g["placement"] for g in rows])
    return np.array([x["early_actual_payments"]/len(rows), x["tier4_by8"]/len(rows), x["tier5_by10"]/len(rows),
                     -ranks.mean(), (ranks == 1).mean(), (ranks <= 4).mean(), (ranks == 8).mean()])


def run(stop):
    store.freeze(OUT / "protocol.json", dict(driver=r.train.sha(Path(__file__)), stops=STOPS,
        training=r.train.sha(fit.OUT / "protocol.json"),
        estimand="Within each preassigned update of independent ordinary openings per seed, eight/+1.6 shift "
        "versus eight/-1.6, with sixteen neutral halls also reported. Assignment randomized before the opening. "
        "Non-overlapping update windows 1..16,17..64,65..192 since whole64. Fixed policy within each update, "
        "different policies between updates. Equal update means, paired bootstrap of update-level contrasts "
        "within training seed. Describes the effect of changing sampling through T2..9 for the mixture of "
        "sampled evolving policies. Never a test of the greedy model or value of an individual upgrade."))
    if not stop:
        return
    start = 1 if stop == 16 else 17 if stop == 64 else 65
    rng = np.random.default_rng(7126371)
    result, points, boot = {}, [], []
    for s in fit.train.KEYS:
        windows = []
        for j in range(start, stop+1):
            rec = mix.read(fit.receipt(s, fit.START + j))
            tape = rec["tape"]
            p = Path(tape["path"])
            r.train.old.expect_sha(p, tape["sha256"])
            rows = c.read_gz(p)
            groups = [[g for g in rows if np.sign(g["training_shift"]) == x] for x in (-1, 0, 1)]
            if list(map(len, groups)) != [8, 16, 8] or len({g["native_seed"] for g in rows}) != 32:
                raise ValueError("Wrong origin assignment or denominator")
            windows.append(np.stack([metrics(x) for x in groups]))
        values = np.stack(windows)
        delta = values[:, 2] - values[:, 0]
        resamples = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(1)
        result[s] = dict(updates=len(delta), total_openings=len(delta)*32, group_means=values.mean(0).tolist(),
            high_minus_low=delta.mean(0).tolist(), interval=np.quantile(resamples, [.025,.975], axis=0).T.tolist())
        points.append(delta.mean(0))
        boot.append(resamples)
    store.freeze(OUT / f"updates-{start:03}-{stop:03}.json", dict(columns=["mean_paid_menu_actions", "tier4_by8",
        "tier5_by10", "negative_placement", "first", "top4", "eighth"], group_order=["low","neutral","high"],
        seeds=result, equal=dict(estimate=np.mean(points, axis=0).tolist(),
            interval=np.quantile(np.mean(boot, axis=0), [.025,.975], axis=0).T.tolist())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("relative_update", type=int, choices=(0, *STOPS))
    run(cli.parse_args().relative_update)
