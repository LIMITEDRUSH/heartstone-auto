"""Compare locked full-action return policies against both original parents on fresh ordinary starts."""
import argparse
from pathlib import Path

import train_native_action_returns37 as fit

r, d, c, np, mix, store = fit.r, fit.d, fit.c, fit.np, fit.mix, fit.store
OUT = fit.OUT/"normal"
KEYS = tuple(591_739_000+64*i for i in range(8))


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, bank, cat, parents, ref = r.train.field.inputs()
        head = mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), train=r.train.sha(fit.OUT/"training-protocol.json"),
            keys=KEYS, normal_lobbies=256, native=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"],
            parents={s:receipt[1] for s, receipt in parents.items()}, head=head,
            decision="Always test the fixed four endpoints after training, both untouched 6M parents and each economic Gen24 start on the same new ordinary starts. Preserve actual source draws, original rank, top placement rates, paid/free upgrades, post-payment operations and actual changed action families. A role requires own-6M gain positive in each seed, own-6M seed mean >=.10, gain over own Gen24 positive both, >=16 changed lobbies/seed and actual paid-followed-by-operation. BOUNDARY also requires gain over the equal-data TERMINAL arms in each seed. Root intervals conditional on the fixed bank. If both pass, carry BOUNDARY as primary and TERMINAL as matched control to 40-source development; if only TERMINAL passes, carry it alone with BOUNDARY as comparison. Frozen final standards and sealed gate separate."))
        if register:
            return
        models = mix.read(fit.OUT/"trained.json")
        store.freeze(OUT/"locked.json", dict(weights=models, protocol=r.train.sha(OUT/"protocol.json")))
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        field = mix.fields(bank, raw)[0][0]
        experts = d.controls.experts(cat, raw)
        r.torch.set_num_threads(1)
        r.torch.cuda.set_per_process_memory_fraction(.30)
        r.train.old.expect_sha(Path(head["path"]), head["sha256"])
        fixed = c.load_policy(head["path"], "cuda")
        runs = {}
        for s, (p, sha) in parents.items():
            r.train.old.expect_sha(p, sha)
            parent = c.load_policy(p, "cuda")
            for role in ("parent", "economic", *fit.ROLES):
                label = f"{s}-{role}"
                runs[label] = []
                if role in fit.ROLES:
                    file = Path(models[label]["path"])
                    r.train.old.expect_sha(file, models[label]["sha256"])
                    ck = r.torch.load(file, weights_only=True, map_location="cuda")
                    if (ck["epoch"], ck["seed"], ck["role"]) != (fit.EPOCHS, s, role):
                        raise ValueError("Unexpected return-learning checkpoint")
                    model = fit.architecture.GoalActor(cat).cuda().eval()
                    model.load_state_dict(ck["model"])
                for key in KEYS:
                    if (mix.research.RUN/"pause.requested").exists():
                        return
                    dest = OUT/label/f"{key}.json.gz"
                    if not dest.exists():
                        actor = None if role == "parent" else experts[s] if role == "economic" else fit.Policy(experts[s], model, 32)
                        *_, rows = mix.games.rollout(engine, field[0], parent if role == "parent" else fixed,
                            key, 32, actor, trace=True, source_order=field[1])
                        if role in fit.ROLES:
                            for j, v in enumerate(rows):
                                v.update(rewrites=int(actor.changed[j]), families=actor.families[j].tolist(),
                                    changed_to_paid=int(actor.paid_changed[j]), changed_from_paid=int(actor.declined_original_paid[j]))
                        c.gzip_write(dest, rows)
                    runs[label].append(c.read_gz(dest))
                print(label, "256 normal endgames", flush=True)
        absolute = {k:mix.dev.score(sum(v, [])) for k, v in runs.items()}
        paired, coverage, passed = {}, {}, {}
        for role in fit.ROLES:
            entry, gains = [], []
            for s in parents:
                name = f"{s}-{role}"
                rows = sum(runs[name], [])
                refs = [f"{p}-parent" for p in parents]+[f"{s}-economic", f"{s}-{next(k for k in fit.ROLES if k != role)}"]
                tests = {k:r.compare.interval(r.compare.compare(runs[name], runs[k], False)) for k in refs}
                paired[name] = tests
                cov = dict(changed_halls=sum(q["rewrites"] > 0 for q in rows), changes=sum(q["rewrites"] for q in rows),
                    families=np.sum([q["families"] for q in rows], axis=0).tolist(),
                    added_paid=sum(q["changed_to_paid"] for q in rows), declined_paid=sum(q["changed_from_paid"] for q in rows))
                coverage[name] = cov
                gain = tests[f"{s}-parent"]["estimate"][0]
                gains.append(gain)
                entry.append(gain > 0 and tests[f"{s}-economic"]["estimate"][0] > 0 and cov["changed_halls"] >= 16
                    and absolute[name]["paid_then_buy_and_play_or_magnetize"] > 0 and
                    (role == "terminal" or tests[f"{s}-terminal"]["estimate"][0] > 0))
            passed[role] = bool(all(entry) and np.mean(gains) >= .10)
        store.freeze(OUT/"results.json", dict(absolute=absolute, paired=paired, operating=coverage, eligible_for_40=passed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    main(p.parse_args().register)
