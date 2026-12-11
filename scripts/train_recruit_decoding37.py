"""Train a hierarchical deployment decoder on raw placements in ordinary 37.2 lobbies."""
import argparse
from pathlib import Path

import collect_goal_recruit37 as data
import recruit_intent_decoder37 as decoder

r, c, mix, np, store = data.r, data.c, data.mix, data.np, data.store
OUT = mix.research.OUT/"recruit-intent-decoder-v1"
KEYS = {19001: 273_519_000, 29003: 276_519_000}
TEST_KEYS = tuple(279_519_000+64*i for i in range(8))
KINDS = ("count", "mass")
G, DIR, HALLS = 16, 8, 12


def stopped():
    return (mix.research.RUN/"pause.requested").exists()


def behavior_probe():
    results = {}
    for s in KEYS:
        obs = moved = changed_family = diff_count = old_paid = 0
        for i in (0, 1, 2, 4):
            rec = mix.read(data.OUT/str(s)/f"block-{i:03d}.json")
            r.train.old.expect_sha(Path(rec["arrays"]), rec["sha256"])
            with np.load(rec["arrays"]) as arr:
                f = arr["f"]
                ok = f[:, data.L.F["pending"][0]] > 0
                z = arr["reference"][ok]*.5
                late = f[ok, 0] >= .275
                if not np.array_equal(z, decoder.decode(z, np.zeros(decoder.WIDTH), late, "mass")):
                    raise ValueError("Zero-strength decoder changed original scores")
                old = z.argmax(1)
                choices = {k:decoder.decode(z, np.ones(decoder.WIDTH), late, k).argmax(1) for k in KINDS}
                selected = choices["mass"]
                # Direct check against the unfactored probability distribution,
                # independent of the optimized vectorized decoder implementation.
                for row, action in zip(z[:200], selected[:200], strict=True):
                    probs = np.exp(row-row.max())
                    family = np.bincount(decoder.FAMILY, weights=probs)
                    entity = np.bincount(decoder.ENTITY, weights=probs)
                    g = decoder.FAMILY[action]
                    if family[g]+1.e-5 < family.max() or entity[decoder.ENTITY[action]]+1.e-5 < entity[decoder.FAMILY[decoder.ENT_START] == g].max():
                        raise ValueError("Decoder did not select the highest-mass group and source")
                obs += len(z)
                moved += int((old != selected).sum())
                changed_family += int((decoder.FAMILY[old] != decoder.FAMILY[selected]).sum())
                diff_count += int((selected != choices["count"]).sum())
                old_paid += int(((old == 3) & (selected != 3) & (f[ok, 11] > 0)).sum())
        results[s] = dict(ordinary_decisions=obs, action_changes=moved, family_changes=changed_family,
                          mass_differs_from_count=diff_count, original_paid_changed_to_other=old_paid)
    return results


def draw(engine, field, net, expert, kind, params, key, n, trace=False):
    actor = decoder.Policy(expert, params, kind, n)
    out = mix.games.rollout(engine, field[0], net, key, n, actor, trace=trace, source_order=field[1])
    activity = dict(changed=actor.changed.tolist(), family=actor.family_changed.tolist(),
                    new_paid=actor.paid_add.tolist(), declined_paid=actor.paid_drop.tolist())
    if trace:
        for i, row in enumerate(out[-1]):
            row["decoder"] = {k:v[i] for k, v in activity.items()}
    return out, activity


def generation(engine, field, net, expert, kind, seed, g, old):
    key = KEYS[seed]+10000*g
    rng = np.random.default_rng(key)
    noise = rng.normal(size=(DIR, decoder.WIDTH))
    center = np.asarray(old["params"])
    ranks, activity = [], []
    for sign in (1, -1):
        params = np.repeat(np.clip(center+.6*sign*noise, -1.25, 1.25), HALLS, axis=0)
        (rank, paid, _), stat = draw(engine, field, net, expert, kind, params, key, len(params))
        ranks.append(rank)
        activity.append(dict(paid=paid.tolist(), **stat))
    diff = (r.opening.returns(ranks[0])-r.opening.returns(ranks[1])).reshape(DIR, HALLS).mean(1)
    grad = np.mean(noise*diff[:, None], axis=0)/1.2
    m = .9*np.asarray(old["m"])+.1*grad
    v = .99*np.asarray(old["v"])+.01*grad**2
    center = np.clip(center+.11*(m/(1-.9**g))/(np.sqrt(v/(1-.99**g))+1e-8), -1.25, 1.25)
    return dict(key=key, params=center.tolist(), m=m.tolist(), v=v.tolist(), ranks=[a.tolist() for a in ranks],
                activity=activity, paired_utility=diff.tolist())


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, bank, cat, parents, ref = r.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA/"banks/train.json")
        fields, groups = mix.fields(bank, raw)
        head = mix.read(r.base.donor.HEAD)
        store.freeze(OUT/"protocol.json", dict(code={p.name:r.train.sha(p) for p in (Path(__file__), Path(decoder.__file__),
            Path(decoder.model.__file__), Path(mix.games.__file__))}, native=engine.build_info()["source_hash"],
            head=head, parents={s:rec[1] for s, rec in parents.items()}, bank=ref["replay_banks"]["warmstart"],
            economic={s:r.train.sha(r.opening.OUT/str(s)/"gen-024.json") for s in KEYS},
            family_ranges=decoder.GROUPS, training_keys=KEYS, test_keys=TEST_KEYS, source_groups=groups,
            hypothesis="At deployment the original flat argmax compares a specific position or target with indivisible actions such as paying to upgrade or ending. In four fitting blocks a full marginal probability decoder changes over 18 percent of ordinary decisions to another action family. Train how to combine the total probability of a feasible operating intent with its best concrete code. This retains the native actor's preferences among actual cards and targets rather than assuming an investment should be taken. Applicable to every ordinary round, not just late rare offers.",
            actor="Use only original economic action scores and ordinary public current turn. Bucket by native action head (including page flip as its own family), then by actual source slot within play, magnetize and move; other codes are their own source. Apply legal source logmass-minus-max times an adjustable coefficient. Compute a further correction from the family total original logmass minus the corrected family maximum. Ten strengths: BUY / SELL / PLAY-or-MAGNETIZE / other non-singletons and one within-source weight, separately before and after the start of turn 6. All zero exactly recovers flat argmax; all one selects the most likely family, source conditional on it, then concrete target. COUNT ablates learned target concentration, substituting log legal-code count for logmass-minus-max at each level. No changes to legal actions, environment, reward, possible targets or filtering. No actual opponents' private state or lookahead.",
            learning="Both arms start at zero for each independent seed. Sixteen generations of eight symmetric directions, twelve paired complete ordinary starts per direction; signs and arms share the same starting hall and indexed environment streams. Normal noise SD .6, strengths clipped to +/-1.25 including exploration, Adam ascent .11, betas .9/.99. Raw terminal utility = negative placement plus 2.1 for first. Alternate full 185-source field with six training-only groups. No selection of intermediate checkpoints. Persist each entire generation and RNG key.",
            evaluation="After locking all four endpoints run each plus both own economic starts and both original parents on the same 256 new full-field eight-seat ordinary openings. Report all endpoints, both cross-parent comparisons, root-paired intervals conditional on the fixed library, paid/free activity, operating follow-up and actual changed family counts. An arm requires positive gain vs both its own parent and own economic starting point in both seeds, average gain vs own parent >=.10, actual changed family in >=16 halls/seed, and actual paid-then-operating. MASS additionally must improve on COUNT in both seeds. Only then consider 40-source development; no sealed access."))
        if mode == "register":
            if not (OUT/"behavior-support.json").exists():
                store.freeze(OUT/"behavior-support.json", behavior_probe())
            return
        r.torch.set_num_threads(1)
        r.torch.cuda.set_per_process_memory_fraction(.25)
        r.train.old.expect_sha(Path(head["path"]), head["sha256"])
        net = c.load_policy(head["path"], "cuda")
        experts = data.controls.experts(cat, raw)
        zeros = np.zeros(decoder.WIDTH)
        if not (OUT/"native-fixture.json").exists():
            fixture = {}
            for s in KEYS:
                key = mix.DEV_BLOCKS[0]
                (out, stat) = draw(engine, fields[0], net, experts[s], "mass", zeros, key, 32, True)
                orig = c.read_gz(r.opening.OUT/"dev"/f"24-{s}"/f"{key}.json.gz")
                if sum(stat["changed"]) or any((a["native_seed"], a["actions"], a["placement"]) !=
                    (b["native_seed"], b["actions"], b["placement"]) for a, b in zip(out[-1], orig, strict=True)):
                    raise ValueError("Initial deployment differed from the full economic policy")
                fixture[s] = dict(halls=len(orig), decisions=sum(len(v["actions"]) for v in orig))
            store.freeze(OUT/"native-fixture.json", fixture)
        for g in range(1, G+1):
            for s in KEYS:
                for kind in KINDS:
                    if stopped():
                        return
                    folder = OUT/str(s)/kind
                    path = folder/f"gen-{g:03d}.json"
                    if path.exists():
                        continue
                    old = mix.read(folder/f"gen-{g-1:03d}.json") if g > 1 else dict(params=zeros, m=zeros, v=zeros)
                    field = 0 if g%2 else 1+((g//2-1)%6)
                    store.freeze(path, dict(field=field, **generation(engine, fields[field], net, experts[s], kind, s, g, old)))
                    print(s, kind, g, "paired complete endgames", 2*DIR*HALLS, flush=True)
        weights = {f"{s}-{k}":r.train.sha(OUT/str(s)/k/f"gen-{G:03d}.json") for s in KEYS for k in KINDS}
        store.freeze(OUT/"locked.json", weights)
        evaluate(engine, fields[0], net, experts, parents, weights)


def evaluate(engine, field, net, experts, parents, weights):
    runs = {}
    for s, (path, sha) in parents.items():
        r.train.old.expect_sha(path, sha)
        parent = c.load_policy(path, "cuda")
        for role in ("parent", "economic", *KINDS):
            label = f"{s}-{role}"
            runs[label] = []
            if role in KINDS:
                file = OUT/str(s)/role/f"gen-{G:03d}.json"
                r.train.old.expect_sha(file, weights[label])
                w = mix.read(file)["params"]
            for key in TEST_KEYS:
                if stopped():
                    return
                dest = OUT/"normal"/label/f"{key}.json.gz"
                if not dest.exists():
                    if role in KINDS:
                        out, _ = draw(engine, field, net, experts[s], role, w, key, 32, True)
                    else:
                        out = mix.games.rollout(engine, field[0], parent if role == "parent" else net, key, 32,
                            None if role == "parent" else experts[s], trace=True, source_order=field[1])
                    c.gzip_write(dest, out[-1])
                runs[label].append(c.read_gz(dest))
    absolute = {label:mix.dev.score(sum(parts, [])) for label, parts in runs.items()}
    paired, activity, allowed = {}, {}, {}
    for role in KINDS:
        ok, gains = [], []
        for s in KEYS:
            label = f"{s}-{role}"
            refs = [f"{k}-parent" for k in KEYS]+[f"{s}-economic", f"{s}-{next(k for k in KINDS if k != role)}"]
            tests = {k:r.compare.interval(r.compare.compare(runs[label], runs[k], False)) for k in refs}
            paired[label] = tests
            changes = [v["decoder"] for block in runs[label] for v in block]
            activity[label] = {k:dict(steps=sum(v[k] for v in changes), halls=sum(v[k] > 0 for v in changes)) for k in changes[0]}
            gain = tests[f"{s}-parent"]["estimate"][0]
            gains.append(gain)
            ok.append(gain > 0 and tests[f"{s}-economic"]["estimate"][0] > 0 and activity[label]["family"]["halls"] >= 16
                and absolute[label]["paid_then_buy_and_play_or_magnetize"] > 0
                and (role != "mass" or tests[f"{s}-count"]["estimate"][0] > 0))
        allowed[role] = bool(all(ok) and np.mean(gains) >= .10)
    store.freeze(OUT/"normal"/"results.json", dict(absolute=absolute, activity=activity, paired=paired, eligible_for_40=allowed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "train"))
    main(parser.parse_args().mode)
