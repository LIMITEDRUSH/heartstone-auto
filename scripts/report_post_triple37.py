"""Verify paired receipts and report locked post-triple placement contrasts."""
from collections import Counter
from itertools import product
from math import comb

import evaluate_post_triple37 as trial


c, np, routes = trial.c, trial.np, trial.routes
OUT = trial.OUT
PROFILES = ("model", "growth")
CELLS = tuple(product(routes.MODELS, ("paid", "free")))
REWARD_PER_PLACE = 2 / 7


def phase_table(digest, phase, seed, roots, futures, arms):
    result = {}
    for offset in range(0, len(roots), 2):
        shard = OUT / phase / "raw" / f"{seed}-{offset:02d}.json.gz"
        receipt = routes.read(shard.with_suffix(".receipt.json"))
        subset = roots[offset:offset+2]
        ids = [m["id"] for m in subset]
        expected = set(product(ids, futures, arms))
        if receipt != dict(protocol_sha256=digest, seed=seed, phase=phase, rows=len(expected), roots=ids,
                           sha256=routes.store.FINGERPRINT(shard)):
            raise ValueError(f"Raw receipt differs from the locked shard at {shard}")
        rows = c.read_gz(shard)
        table = routes.index_pairs(rows)
        if set(table) != expected or set(result) & expected:
            raise ValueError(f"Raw shard has mismatched coordinates at {shard}")
        by_id = {m["id"]: m for m in subset}
        for row in rows:
            m = by_id[row["id"]]
            arm, placement = row["arm"], row["placement"]
            first = trial.L.A_UPGRADE if trial.ARM_MAP[arm][0] else m["alternative"]["index"]
            if (row["illegal"] or row["rejected"] or not 1 <= placement <= 8 or row["actions"][0] != first
                    or row["seed"] != seed or row["group"] != m["group"]
                    or row["opponent_draw_seed"] != trial.key("seats", m["id"], row["future"])
                    or row["reward"] != 1-2*(placement-1)/7
                    or row["action_trace_sha256"] != c.sha(c.canonical(row["actions"]))):
                raise ValueError(f"Raw action or terminal evidence failed at {row['id']}/{row['future']}/{arm}")
        result.update(table)
    return result


def table_for(digest, phase, roots):
    result = {}
    for seed in routes.MODELS:
        selected = roots[phase, seed]
        result.update(phase_table(digest, phase, seed, selected, trial.PHASES[phase]["futures"], trial.ARMS))
    return result


def ranked_margins(table, m, futures, direction, profile):
    arms = ("up", "defer") if direction == "up" else ("defer", "up")
    return routes.pair_delta(table, m["id"], *(f"{a}-{profile}" for a in arms), futures)


def shortlist(digest, roots):
    table = table_for(digest, "confirm", roots)
    futures = trial.PHASES["confirm"]["futures"]
    screen, confirm = futures[:4], futures[4:]
    picks, screened = [], []
    for seed, group in CELLS:
        candidates = []
        for root in roots["confirm", seed]:
            if root["group"] != group:
                continue
            for direction in ("up", "defer"):
                scores = {profile: ranked_margins(table, root, screen, direction, profile) for profile in PROFILES}
                if not all(x.mean() >= .25 and (x > 0).sum() >= 2 for x in scores.values()):
                    continue
                checks = {profile: ranked_margins(table, root, confirm, direction, profile) for profile in PROFILES}
                passed = all(x.mean() >= .5 and min(half.mean() for half in np.split(x, 2)) > 0 for x in checks.values())
                item = dict(id=root["id"], seed=seed, group=group, direction=direction,
                            screen_means={k: float(v.mean()) for k, v in scores.items()},
                            plan_confirm_means={k: float(v.mean()) for k, v in checks.items()},
                            plan_confirm_halves={k: [float(h.mean()) for h in np.split(v, 2)] for k, v in checks.items()},
                            plan_gate_passed=bool(passed))
                screened.append(item)
                if passed:
                    candidates.append(item)
        picks.extend(sorted(candidates, key=lambda x: (-min(x["plan_confirm_means"].values()), x["id"]))[:2])
    routes.store.freeze(OUT / "atomic-plan.json", dict(protocol_sha256=digest, screened=screened, selected=picks))
    print(f"Atomic shortlist: {len(picks)} roots from {len(screened)} screened directions", flush=True)
    return picks


def stratified(samples, name):
    rng = np.random.default_rng(trial.key("ci", name))
    draws = [np.array(xs)[rng.integers(len(xs), size=(10_000, len(xs)))].mean(1) for xs in samples]
    return dict(mean=float(np.mean([np.mean(xs) for xs in samples])),
                ci95=np.quantile(np.mean(draws, axis=0), (.025, .975)).tolist(),
                independent_roots=sum(map(len, samples)))


def paired_effects(table, roots, futures):
    cells = [[m for m in roots if m["seed"] == seed and m["group"] == group] for seed, group in CELLS]
    outcomes = {"placement": lambda place: -place, "top4_rate": lambda place: place <= 4,
                "first_rate": lambda place: place == 1, "avoid_eighth_rate": lambda place: place != 8}
    results = {}
    for name, outcome in outcomes.items():
        values = {arm: [[np.mean([outcome(table[m["id"], f, arm]["placement"]) for f in futures]) for m in cell]
                        for cell in cells] for arm in trial.ARMS}
        diffs = {profile: np.asarray(values[f"up-{profile}"]) - np.asarray(values[f"defer-{profile}"])
                 for profile in PROFILES}
        diffs["growth_minus_model_interaction"] = diffs["growth"] - diffs["model"]
        results[name] = dict(
            means={arm: float(np.mean(per_cell)) * (-1 if name == "placement" else 1) for arm, per_cell in values.items()},
            effects={name_: stratified(xs, f"{name}.{name_}") for name_, xs in diffs.items()},
            by_seed_price={f"{seed}.{group}": {k: float(v[i].mean()) for k, v in diffs.items()}
                           for i, (seed, group) in enumerate(CELLS)},
        )
    return results


def sign_test(x):
    wins, losses = int((x > 0).sum()), int((x < 0).sum())
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n+1)) / 2**n


def atomic_results(digest, all_roots, picks):
    result, table = [], {}
    lookup = {m["id"]: m for m in all_roots}
    futures = trial.ATOMIC_FUTURES
    for seed in routes.MODELS:
        selected = {p["id"] for p in picks if p["seed"] == seed}
        ordered = [m for m in all_roots if m["id"] in selected]
        table.update(phase_table(digest, "atomic", seed, ordered, futures, trial.ATOMIC_ARMS))
    for pick in picks:
        root = lookup[pick["id"]]
        x = ranked_margins(table, root, futures, pick["direction"], "atomic")
        ci = stratified([x], f"shortlisted.{root['id']}")["ci95"]
        halves = [float(a.mean()) for a in np.split(x, 2)]
        is_up = pick["direction"] == "up"
        a, b = trial.L.A_UPGRADE, root["alternative"]["index"]
        preferred, rejected = (a, b) if is_up else (b, a)
        later = [table[root["id"], f, "defer-atomic"]["first_later_upgrade"] for f in futures]
        deferred_root_turn = sum(v is not None and v["turn"] == root["root"]["turn"] for v in later)
        result.append(dict(
            root_id=root["id"], native_seed=root["native_seed"], seed=root["seed"], group=root["group"],
            direction=pick["direction"], preferred_action=preferred, rejected_action=rejected,
            paired_n=len(x), mean_placement_advantage=float(x.mean()), placement_ci95=ci, half_means=halves,
            mean_reward_difference=float(x.mean()) * REWARD_PER_PLACE,
            lower_reward_difference=ci[0] * REWARD_PER_PLACE, upper_reward_difference=ci[1] * REWARD_PER_PLACE,
            screen=pick, wins=int((x > 0).sum()), ties=int((x == 0).sum()), sign_p=sign_test(x),
            strength_passed=bool(x.mean() >= .5 and ci[0] > 0 and min(halves) > 0),
            defer_upgraded_same_round=int(deferred_root_turn),
            arm_placements={a: [table[root["id"], f, a]["placement"] for f in futures] for a in trial.ATOMIC_ARMS},
            feature_sha256=root["feature_sha256"], cards_sha256=root["cards_sha256"],
            effective_mask_sha256=root["effective_mask_sha256"],
        ))
    # Holm adjustment assigns each direction only the hypothesis fixed by the untouched screen.
    adjusted = 0.0
    for number, item in enumerate(sorted(result, key=lambda x: x["sign_p"])):
        adjusted = max(adjusted, min(1.0, item["sign_p"] * (len(result)-number)))
        item.update(holm_sign_p=adjusted, accepted=bool(adjusted <= .05 and item["strength_passed"]))
    return result


def growth_overrides(table, roots, futures):
    collected = {}
    for arm in ("up-growth", "defer-growth"):
        reasons, first, examples = Counter(), Counter(), {}
        for m in roots:
            for future in futures:
                row = table[m["id"], future, arm]
                distinct = [e for e in row["events"] if "model_alternative" in e]
                if len(distinct) != row["assistant_overrides"]:
                    raise ValueError("Assistant ledger is incomplete")
                reasons.update(e["reason"] for e in distinct)
                if distinct:
                    event = distinct[0]
                    reason = event["reason"]
                    first[reason] += 1
                    examples.setdefault(reason, dict(id=m["id"], future=future, event=event))
        collected[arm] = dict(overrides_by_reason=dict(reasons), first_by_reason=dict(first), examples=examples)
    return collected


def finish(digest, roots, picks):
    effects = {}
    manifests = {}
    for phase in ("pilot", "confirm"):
        table = table_for(digest, phase, roots)
        members = [m for seed in routes.MODELS for m in roots[phase, seed]]
        scanned_futures = trial.PHASES[phase]["futures"]
        futures = scanned_futures if phase == "pilot" else scanned_futures[4:]
        effects[phase] = dict(roots=len(members), scored_futures=len(futures), terminal_rows=len(table),
                              outcomes=paired_effects(table, members, futures))
        if phase == "confirm":
            effects[phase]["growth_overrides"] = growth_overrides(table, members, futures)
        manifests[phase] = {str(seed): routes.store.FINGERPRINT(OUT / phase / f"roots-{seed}.json")
                            for seed in routes.MODELS}
    confirm_roots = [m for seed in routes.MODELS for m in roots["confirm", seed]]
    atomic = atomic_results(digest, confirm_roots, picks)
    accepted = [item for item in atomic if item["accepted"]]
    root_lookup = {m["id"]: m for m in confirm_roots}
    report = OUT / "evidence.json"
    receipt_paths = sorted(p for phase in ("pilot", "confirm", "atomic") for p in (OUT / phase / "raw").glob("*.receipt.json"))
    protocol = routes.read(OUT / "protocol.json")
    routes.store.freeze(report, dict(
        schema_version=1, split="train", protocol_sha256=digest, native=protocol["native"],
        weights=protocol["weights"], train_bank=protocol["train_bank"],
        source_scope="Exact SHA-256 of the historical train-only bank. No holdout or validation files read.",
        source_manifests=manifests, raw_receipts={p.relative_to(OUT).as_posix(): routes.store.FINGERPRINT(p) for p in receipt_paths},
        atomic_plan_sha256=routes.store.FINGERPRINT(OUT / "atomic-plan.json"),
        contrasts=effects, atomic_terminal_rows=len(atomic) * 2 * len(trial.ATOMIC_FUTURES),
        atomic=atomic, accepted_direction_counts=dict(Counter(x["direction"] for x in accepted)),
    ))
    fields = ("root_id", "native_seed", "preferred_action", "rejected_action", "paired_n",
              "mean_reward_difference", "lower_reward_difference", "upper_reward_difference")
    rows = [dict({k: item[k] for k in fields}, **root_lookup[item["root_id"]]["observation"]) for item in accepted]
    routes.store.freeze(OUT / "labels.json", dict(schema_version=1, split="train",
                        evidence_sha256=routes.store.FINGERPRINT(report), evidence_path=report.name, rows=rows))
    print(f"Atomic preferences: accepted {len(rows)}/{len(atomic)} independent roots", flush=True)
