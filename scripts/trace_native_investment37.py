"""Link actual cash upgrades to the exact higher-tier purchases and deployments in recorded normal games."""
import argparse
from pathlib import Path
from unittest.mock import patch

import train_early_investment_suffix37 as course
import trace_compact_deployments37 as follow

train, base, study, mix, r, store, c = course.train, course.base, course.study, course.mix, course.r, course.store, course.c
OUT = train.OUT / "investment-entities"


def score_as_collected(actor, f, ids, masks):
    active = masks.sum(1) > 1
    z = train.np.full(masks.shape, -1e9, train.np.float32)
    if active.any():
        ff, ii = base.d.public(f[active], ids[active])
        hero = ids[active, train.L.C["hero"][0]:train.L.C["powers"][1]].astype(train.np.int32)
        with train.torch.inference_mode():
            z[active] = actor(*(train.torch.from_numpy(x) for x in (ff, ii, masks[active], hero))).log_softmax(1).numpy()
    return z


def run(role):
    target = OUT / role
    target.mkdir(parents=True, exist_ok=True)
    if (target / "results.json").exists():
        return
    source = course.OUT / "evaluation/normal" if role == "course" else train.OUT / "evaluation/development-tapes"
    tapes = {(s, k): source / (str(s) if role == "course" else f"{s}-" + ("initial" if role == "initial" else "whole-064"))
             / f"{k}.json.gz" for s in train.KEYS for k in mix.DEV_BLOCKS}
    parent = (course.OUT / "evaluation/results.json" if role == "course" else train.OUT / "evaluation"
              / ("initial" if role == "initial" else "mid") / "results.json")
    store.freeze(target / "protocol.json", dict(driver=r.train.sha(Path(__file__)), native=study.repair.NEW,
        measured=r.train.sha(parent), contracts=[r.train.sha(Path(m.__file__)) for m in (follow.prior, follow)],
        trajectories={f"{s}/{k}": r.train.sha(p) for (s, k), p in tapes.items()},
        design="No new openings. Full native action support, same accepted actions, field exposures, "
        "terminal ranks. Recover owner-side exact minion card and entity, track purchase, accepted hand play "
        "and observed board deployment. Examine bought units of higher printed tier than before the most "
        "recent positive-price upgrade, deployed by its next turn. Track at deployment-turn end and two "
        "later ends, reporting absence separately from missing end, and actual sale separately from absence. "
        "No counterfactual benefit or exclusive access claimed; Timewarp and other sources can allow early access."))
    field, cat, _, _ = study.inputs()
    result = {}
    for s in train.KEYS:
        actor = (course.restore(cat, s, course.END)[0] if role == "course" else
                 train.restore(cat, s, "whole", 0 if role == "initial" else course.END)[0])
        paid, deployed = [], []
        for key in mix.DEV_BLOCKS:
            if base.paused():
                return
            rows = c.read_gz(tapes[s, key])
            acq = target / str(s) / "purchases" / f"{key}.json.gz"
            dep = target / str(s) / "deployment" / f"{key}.json.gz"
            if not acq.exists():
                c.gzip_write(acq, follow.prior.replay(study.engine, field, cat, actor, key, rows))
            trace = c.read_gz(acq)["rows"]
            if not dep.exists():
                c.gzip_write(dep, follow.replay(study.engine, field, key, rows, trace))
            paid.extend(trace)
            deployed.extend(c.read_gz(dep)["rows"])
        if len(paid) != 192 or len({g["native_seed"] for g in paid}) != 192:
            raise ValueError("Missing original normal opening")
        result[s] = dict(payments=follow.prior.describe(paid), deployments=follow.describe(deployed))
    store.freeze(target / "results.json", dict(seeds=result, new_independent_games=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("initial", "ordinary", "course"))
    role = cli.parse_args().role
    (OUT / role).mkdir(parents=True, exist_ok=True)
    train.torch.set_num_threads(1)
    with (mix.research.run_lock(OUT / role), base.p.replay.recover.deferred_opponent_discover(),
          train.native_support(), patch.object(follow.prior.probe, "scores", score_as_collected)):
        run(role)
