"""Learn multi-turn investment and shopping decisions from matched native full-game returns."""
from pathlib import Path
import time

import economic_stage_policy37 as stage
import train_opening_economy37 as opening

mix, donor, c, np = opening.mix, opening.donor, opening.c, opening.np
store, train = opening.store, opening.train
OUT = mix.research.OUT / "economic-stages-v1"
KEYS = {19001: 742_000_000, 29003: 752_000_000}
CHECK = (20, 60, 160)
HALLS = 32


def expert(catalog, seed):
    source = opening.OUT / str(seed) / "gen-008.json"
    timing = opening.OUT / "training-source-timing.json"
    raw = mix.read(c.direct.pilot.DATA / "banks/train.json")
    prior = donor.war.Composition(catalog, raw)
    return stage.economy.Economy(prior, mix.read(donor.ANCHOR)["weights"],
        mix.read(timing)["median_first_observed_turn"], mix.read(source)["params"])


def block(engine, field, net, scorer, params, key, probe, count):
    # Every arm shares the same full normal start and all assignments before the intervention.
    rng = np.random.default_rng(key)
    prefix = rng.integers(4, size=(count, 4))
    prefix[rng.random(prefix.shape) < 0.5] = -1
    arms = []
    for arm in range(4):
        rule = stage.Policy(scorer, params, count, probe=probe, arm=arm, prefix=prefix)
        _, _, games = mix.games.rollout(engine, field[0], net, key, count, rule,
                                      trace=True, source_order=field[1])
        arms.append((rule, games))
    eligible = set(arms[0][0].roots)
    if not all(set(rule.roots) == eligible for rule, _ in arms):
        raise ValueError("Different eligibility under identical roll-in")
    cases = []
    for lane in range(count):
        games = [r[lane] for _, r in arms]
        ranks = [r["placement"] for r in games]
        if len({r["native_seed"] for r in games}) != 1 or not all(r["sources"] for r in games):
            raise ValueError("Mismatched native opening or absent train-source links")
        row = dict(lane=lane, native=games[0]["native_seed"], ranks=ranks,
                   assigned_prefix=prefix[lane].tolist(), reached=lane in eligible)
        if lane in eligible:
            x, hashes = arms[0][0].roots[lane]
            if not all(rule.roots[lane] == (x, hashes) for rule, _ in arms):
                raise ValueError("Pre-action feature, card, legality or context mismatch")
            row.update(x=x, visible_hashes=hashes)
        elif len(set(ranks)) != 1 or any(r["actions"] != games[0]["actions"] for r in games):
            raise ValueError("Intervention changed an ineligible game")
        row["games"] = [dict(**r, stages=rule.history[lane]) for (rule, _), r in zip(arms, games, strict=True)]
        cases.append(row)
    return dict(key=key, stage=probe, cases=cases, reached=len(eligible),
                scheduled=count, terminals=4*count)


def fit(seed, level, folder):
    params, diagnostics = {}, {}
    pools = {k: {"fit": [], "held": []} for k in range(4)}
    for i in range(1, level+1):
        b = c.read_gz(folder / f"block-{i:03d}.json.gz")
        pools[b["stage"]][b["partition"]].extend(r for r in b["cases"] if r["reached"])
    for k, data in pools.items():
        params[str(k)] = theta = stage.fit_stage(data["fit"])
        held = data["held"]
        x = np.array([r["x"] for r in held])
        ranks = np.array([r["ranks"] for r in held])
        modes = stage.predict(theta, x)
        chosen = ranks[np.arange(len(ranks)), modes]
        diagnostics[str(k)] = dict(held_roots=len(x), mean_ranks=ranks.mean(0).tolist(),
            mode_counts=np.bincount(modes, minlength=4).tolist(),
            vs_donor=float((ranks[:, 0] - chosen).mean()),
            vs_fit_constant=float((ranks[:, theta["constant_option"]] - chosen).mean()))
    return dict(seed=seed, level=level, stages=params, held=diagnostics)


def evaluate(engine, field, net, scorer, params, seed, level):
    folder = OUT / "dev" / f"{level}-{seed}"
    if (folder / "metrics.json").exists():
        return
    games = []
    for key in mix.DEV_BLOCKS:
        if (mix.research.RUN / "pause.requested").exists():
            return
        dest = folder / f"{key}.json.gz"
        if not dest.exists():
            rule = stage.Policy(scorer, params, HALLS)
            _, _, rows = mix.games.rollout(engine, field[0], net, key, HALLS, rule,
                                          trace=True, source_order=field[1])
            for lane, r in enumerate(rows):
                r["stages"] = rule.history[lane]
            c.gzip_write(dest, rows)
        games.extend(c.read_gz(dest))
    stats = donor.dev.score(games)
    refs = {f"parent-{s}": mix.OUT / "dev" / f"parent-{s}" for s in KEYS}
    refs.update(donor=donor.INITIAL, specialist=opening.OUT / "dev" / f"8-{seed}")
    stats["vs_parent"] = {}
    for role, path in refs.items():
        other = sum((c.read_gz(path / f"{key}.json.gz") for key in mix.DEV_BLOCKS), [])
        if [r["native_seed"] for r in other] != [r["native_seed"] for r in games]:
            raise ValueError("Different development roots")
        diff = np.array([o["placement"] - r["placement"] for o,r in zip(other,games,strict=True)])
        draws = np.random.default_rng(740011).choice(diff, (10000, len(diff))).mean(1)
        stats["vs_parent"][role] = dict(gain=float(diff.mean()), fixed_bank_95=np.quantile(draws,[.025,.975]).tolist())
    stats["stage_modes"] = {str(t):np.bincount([m for r in games for j,m in r["stages"] if j==t],minlength=4).tolist()
                            for t in stage.STARTS}
    store.freeze(folder / "metrics.json", stats)
    print(seed, level, "normal rank", stats["rank"], "vs donor", stats["vs_parent"]["donor"], flush=True)


def main(smoke):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        donor.torch.set_num_threads(1)
        donor.torch.cuda.set_per_process_memory_fraction(.22)
        engine, bank, catalog, parents, ref = train.field.inputs()
        fields, groups = mix.fields(bank, mix.read(c.direct.pilot.DATA/"banks/train.json"))
        head = mix.read(donor.HEAD)
        train.old.expect_sha(Path(head["path"]), head["sha256"])
        scorers = {s:expert(catalog,s) for s in KEYS}
        net = c.load_policy(head["path"], "cuda")
        protocol = dict(keys=KEYS, checks=CHECK, halls=HALLS, starts=stage.STARTS, options=stage.MODES,
            native=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"], groups=groups,
            head=head, anchor=train.sha(donor.ANCHOR), timing=train.sha(opening.OUT/"training-source-timing.json"),
            expert_hashes={s:train.sha(opening.OUT/str(s)/"gen-008.json") for s in KEYS},
            code={p.name:train.sha(p) for p in (Path(__file__),Path(stage.__file__),Path(stage.investment.__file__),
                                                 Path(stage.economy.__file__),Path(mix.games.__file__),Path(donor.war.__file__))},
            parents={s:h for s,(_,h) in parents.items()},
            intervention="First learner observation of turns 2,5,8,11. Select an investment margin and noninvestment policy independently for the entire next stage. Last stage runs to terminal. Both is exactly the trained economic specialist, neither exactly the common donor. No forced upgrades, no deployment search.",
            training="4 matched normal native lobbies per root, changing only the scheduled stage. Mixed prior-stage roll-ins are identical before intervention. Later stages use the previous frozen fitted policy. Cycle backwards through four stages. Retain deaths before cutoff. One independent future per root, train targets are original terminal rank differences. Alternating mixed and source-group fields independent of stage. Each fifth block held out from regression. No forced or historical action imitation.",
            fit="Root-equal ridge with 0.15*n penalty on standardized public features, zero-centered relative gains; predictions penalized by 0.5 robust standard errors and 0.10 rank. Log best-fit constant option on held roots alongside donor and learned router. At each milestone freeze a fit before deployment and leave it fixed for the next tranche.",
            screen="First 192 normal start development halls compare both parents, donor and own specialist with visible modes and full action tapes. 40-source dev only if both paid, both beat own parent, seed-equal gain at least .10 and both choose at least one non-donor operating mode. Sealed remains unavailable to this runner.")
        store.freeze(OUT/"protocol.json", protocol)
        if smoke:
            path = OUT/"native-smoke.json"
            if not path.exists():
                b = block(engine, fields[0], net, scorers[19001], {}, 739_001_000, 1, 8)
                changed = sum(len({tuple(r["actions"]) for r in item["games"]})>1 for item in b["cases"])
                if b["reached"] != 8 or not changed:
                    raise ValueError("No supported native intervention")
                store.freeze(path, dict(role="engineering only", reached=b["reached"], terminals=b["terminals"],
                    altered_games=changed, paired=b["cases"], protocol=train.sha(OUT/"protocol.json")))
            return
        for i in range(1,CHECK[-1]+1):
            probe = 3-(i-1)%4
            field = 0 if ((i-1)//4)%2==0 else 1+((i-1)//8)%6
            for seed, base in KEYS.items():
                if (mix.research.RUN/"pause.requested").exists() or (OUT/"retired.json").exists():
                    return
                folder = OUT/str(seed)
                dest = folder/f"block-{i:03d}.json.gz"
                if not dest.exists():
                    previous = max([0]+[x for x in CHECK if x<i])
                    params = mix.read(folder/f"fit-{previous:03d}.json")["stages"] if previous else {}
                    started = time.monotonic()
                    b = block(engine, fields[field], net, scorers[seed], params, base+1000*i, probe, HALLS)
                    c.gzip_write(dest, dict(**b, field=field, previous=previous, partition="held" if not i%5 else "fit",
                                            seconds=time.monotonic()-started))
                    print(seed, i, "matched terminals", b["terminals"], "eligible", b["reached"], flush=True)
                if i in CHECK:
                    fitfile = folder/f"fit-{i:03d}.json"
                    if not fitfile.exists():
                        store.freeze(fitfile, fit(seed,i,folder))
                    evaluate(engine,fields[0],net,scorers[seed],mix.read(fitfile)["stages"],seed,i)
        if not (mix.research.RUN/"pause.requested").exists():
            store.freeze(OUT/"completed.json",dict(blocks_per_seed=CHECK[-1],seeds=list(KEYS)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
