"""Evaluate learned target completion against its initialized policy and both fixed response rules."""
import argparse
from pathlib import Path

import train_prompt_completion37 as fit

base, study, mix, r, c, store, np = fit.base, fit.study, fit.mix, fit.r, fit.c, fit.store, fit.np
OUT = fit.OUT / "normal"
ROLES = ("initial", "always", "repeat", "learned")


def register():
    store.freeze(OUT / "protocol.json", dict(driver=r.train.sha(Path(__file__)),
        training=r.train.sha(fit.OUT / "protocol.json"), roles=ROLES,
        estimand="paired ordinary start. Positive means earlier rank for the learned policy. Resample the "
                "same native opening indices jointly in both training seeds. All start denominators retained. "
                "Declared pre-training prompt development gates apply. No evaluation on new human sources."))


def assess(runs):
    base.source_parity(runs)
    absolute, paired, equal, gates = {}, {}, {}, {}
    deltas = {role: [] for role in ROLES[:-1]}
    root_ids = None
    for seed in fit.KEYS:
        for role in ROLES:
            blocks = runs[seed, role]
            rows = sum(blocks, [])
            ids = [g["native_seed"] for g in rows]
            if len(set(ids)) != 256 or (root_ids is not None and ids != root_ids):
                raise ValueError("Different opening roster")
            root_ids = ids
            changed = sum(a["actions"] != b["actions"] for a, b in
                          zip(sum(runs[seed, "initial"], []), rows, strict=True))
            metrics = mix.dev.score(rows)
            if role == "repeat":
                metrics["repeated_overrides"] = sum(len(g["prompt_recurrence"]["overrides"]) for g in rows)
            else:
                events = [e for g in rows for e in g["completion"]]
                metrics.update(prompt_menus=len(events), actual_answers=sum(e["actual"] != fit.L.A_CANCEL for e in events),
                    answers_on_first_encounter=sum(not e["repeat"] and e["actual"] != fit.L.A_CANCEL for e in events),
                    answers_on_recurrence=sum(e["repeat"] and e["actual"] != fit.L.A_CANCEL for e in events))
            absolute[f"{seed}-{role}"] = dict(**metrics, changed_games=changed)
        for role in deltas:
            d = r.compare.compare(runs[seed, "learned"], runs[seed, role], False)
            deltas[role].append(d)
            summary = paired[f"{seed}-vs-{role}"] = r.compare.interval(d)
            if role == "initial":
                gain, _, top4, eighth = summary["estimate"]
                gates[str(seed)] = (gain > 0 and absolute[f"{seed}-learned"]["changed_games"] >= 16
                                    and top4 >= -.02 and eighth <= .02)
    for role, matrices in deltas.items():
        equal[role] = r.compare.interval(np.mean(matrices, axis=0))
    gates["equal_practical_and_interval"] = equal["initial"]["estimate"][0] >= .10 and equal["initial"]["interval"][0][0] > 0
    beyond_script = all(equal[k]["interval"][0][0] > 0 and all(
        paired[f"{s}-vs-{k}"]["estimate"][0] > 0 for s in fit.KEYS) for k in ("always", "repeat"))
    return dict(absolute=absolute, paired=paired, equal=equal, gates=gates, qualifies=all(gates.values()),
                contextual_gain_over_both_scripts=bool(beyond_script))


def run():
    field, cat, _, _ = study.inputs()
    checkpoints = mix.read(fit.OUT / "locked.json")
    keys = mix.read(fit.OUT / "protocol.json")["normal_keys"]
    if checkpoints != {str(s): mix.read(fit.receipt(s, fit.END))["checkpoint"] for s in fit.KEYS}:
        raise ValueError("Model pair differs from locked endpoints")
    store.freeze(OUT / "lock.json", dict(weights=checkpoints, keys=keys, evaluation=r.train.sha(OUT / "protocol.json")))
    if (OUT / "results.json").exists():
        return
    runs = {}
    for seed in fit.KEYS:
        actor, trained, _ = fit.restore(cat, seed, fit.END)
        _, initial, _ = fit.restore(cat, seed, 0)
        for role in ROLES:
            blocks = runs[seed, role] = []
            for key in keys:
                if base.paused():
                    return
                path = OUT / str(seed) / role / f"{key}.json.gz"
                if not path.exists():
                    if role == "repeat":
                        result = fit.repeat.play(field, actor, key, seed, "answer")
                    else:
                        rows, cost, _ = fit.play(field, actor, trained if role == "learned" else initial, seed, key, 0, role)
                        result = dict(rows=rows, cost=cost)
                    c.gzip_write(path, result)
                blocks.append(c.read_gz(path)["rows"])
    store.freeze(OUT / "results.json", assess(runs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "run"))
    mode = cli.parse_args().mode
    register()
    if mode == "run":
        fit.torch.set_num_threads(1)
        with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), fit.train.native_support():
            run()
