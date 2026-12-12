"""Compare locked continuations after an identical early upgrade or alternative purchase."""
import argparse
from pathlib import Path

import evaluate_native_order37 as benchmark
import train_early_investment_suffix37 as course

train, base, c, mix, r, store, np, torch = (
    course.train, course.base, course.c, course.mix, course.r, course.store, course.np, course.torch)
OUT = course.OUT / "evaluation"
POLICIES = ("initial", "ordinary", "course")
ARMS = ("pay", "buy")


def register():
    store.freeze(OUT / "protocol.json", dict(
        driver=r.train.sha(Path(__file__)), course=r.train.sha(course.OUT / "protocol.json"),
        policies=POLICIES, arms=ARMS, steps=course.END, root_generator="fixed separate B0 prefix object",
        deployment="native greedy, same 32-wide inference per arm at conditional roots; normal openings "
                   "reuse ordinary benchmark inference and source configuration",
        resampling="10,000 draws of paired native opening indices shared across policies, arms and "
                   "training seeds. Conditional estimates give each eligible root equal weight within seed, "
                   "then give the two seeds equal weight. 95% descriptive development intervals.",
        gates="use all locked early-investment-suffix-v1 protocol criteria; no further model selection"))


def get_model(cat, seed, label):
    if label == "course":
        return course.restore(cat, seed, course.END)[0]
    return train.restore(cat, seed, "whole", course.END if label == "ordinary" else 0)[0]


def compare_prefix(reference, row):
    if reference["native_seed"] != row["native_seed"] or reference["course_assignment"][1] != row["course_assignment"][1]:
        raise ValueError("Unpaired native opening or assigned turn")
    a, b = reference["pivot"], row["pivot"]
    if (a is None) != (b is None):
        raise ValueError("Exposure changed across continuations")
    if a is None:
        if reference["actions"] != row["actions"] or reference["placement"] != row["placement"]:
            raise ValueError("Untouched prefix policy changed in an ineligible game")
        return
    fields = ("index", "nontrivial", "turn", "tier", "gold", "fee", "buy", "buy_price", "options", "relevant_shop_id")
    j = a["index"]
    if (any(a[k] != b[k] for k in fields) or reference["actions"][:j] != row["actions"][:j] or
            b["arm"] != row["course_assignment"][0] or row["actions"][j] != b["executed"] or
            b["executed"] != (3 if b["arm"] == "pay" else b["buy"])):
        raise ValueError("Root, posted price, candidate set, prefix or scripted action changed")
    if a["arm"] == b["arm"] and a["post"] != b["post"]:
        raise ValueError("Scripted pivot outcome changed")


def estimate(samples):
    """Mask using the common pre-decision eligibility of each seed, before inspecting final rank."""
    n = len(samples[0][0])
    ix = np.random.default_rng(631735041).integers(0, n, (10000, n))
    points, boot = [], []
    for delta, valid in samples:
        if not valid.any():
            return dict(n=[int(v.sum()) for _, v in samples], estimate=None, interval=None)
        points.append(delta[valid].mean())
        counts = valid[ix].sum(1)
        boot.append(np.divide((delta * valid)[ix].sum(1), counts, out=np.full(len(ix), np.nan), where=counts > 0))
    means = np.mean(boot, axis=0)
    return dict(n=[int(v.sum()) for _, v in samples], estimate=float(np.mean(points)),
                interval=np.nanquantile(means, [.025, .975]).tolist(), valid_resamples=int(np.isfinite(means).sum()))


def conditional_report(runs):
    base.source_parity(runs)
    absolute, paired, pooled, roots = {}, {}, {}, None
    aggregate = {}
    for seed in train.KEYS:
        rows = {(p, a): sum(runs[seed, p, a], []) for p in POLICIES for a in ARMS}
        ref = rows["initial", "pay"]
        ids = [g["native_seed"] for g in ref]
        if len(set(ids)) != 128 or (roots is not None and ids != roots):
            raise ValueError("Expected identical 128 independent openings per seed")
        roots = ids
        turns = np.array([g["pivot"]["turn"] if g["pivot"] else 0 for g in ref])
        valid = turns > 0
        masks = {"eligible": valid, "all": np.ones(len(ref), bool),
                 "turns_2_3": (turns >= 2) & (turns <= 3), "turns_4_5": turns >= 4}
        ranks = {}
        for (p, a), group in rows.items():
            for original, g in zip(rows["initial", a], group, strict=True):
                compare_prefix(original, g)
            for original, g in zip(ref, group, strict=True):
                compare_prefix(original, g)
            ranks[p, a] = np.array([g["placement"] for g in group])
            absolute[f"{seed}-{p}-{a}"] = dict(total=128, eligible=int(valid.sum()),
                eligible_by_assigned_turn={str(t): int((turns == t).sum()) for t in range(2, 6)},
                # Includes an imposed action. Keep all paid counts separate from autonomous evaluation.
                rank_counts=np.bincount(ranks[p, a][valid], minlength=9)[1:].tolist(),
                rank_counts_all=np.bincount(ranks[p, a], minlength=9)[1:].tolist())
        effects = {f"{arm}-vs-{ref_label}": ranks[ref_label, arm] - ranks["course", arm]
                   for ref_label in ("initial", "ordinary") for arm in ARMS}
        effects["course-pay-over-buy"] = ranks["course", "buy"] - ranks["course", "pay"]
        for name, delta in effects.items():
            slices = masks if name == "course-pay-over-buy" else {k: masks[k] for k in ("eligible", "all")}
            for key, mask in slices.items():
                label = f"{name}/{key}"
                paired[f"{seed}/{label}"] = estimate([(delta, mask)])
                aggregate.setdefault(label, []).append((delta, mask))
    for label, values in aggregate.items():
        pooled[label] = estimate(values)
    conditions = {}
    for s in train.KEYS:
        conditions[f"{s}-eligible"] = absolute[f"{s}-initial-pay"]["eligible"] >= 48
        for ref_label in ("ordinary", "initial"):
            e = paired[f"{s}/pay-vs-{ref_label}/eligible"]["estimate"]
            conditions[f"{s}-paid-vs-{ref_label}"] = e is not None and e > 0
        buy = paired[f"{s}/buy-vs-ordinary/eligible"]["estimate"]
        conditions[f"{s}-purchase-protected"] = buy is not None and buy >= -.20
    equal = pooled["pay-vs-ordinary/eligible"]
    conditions["paid-practical-and-interval"] = (equal["estimate"] is not None and
        equal["estimate"] >= .10 and equal["interval"][0] > 0)
    return dict(absolute=absolute, paired=paired, pooled=pooled, gates=conditions,
                continuation_qualifies=all(conditions.values()))


def run():
    destination = OUT / "results.json"
    if destination.exists():
        return
    field, cat, parents, _ = train.study.inputs()
    protocol = mix.read(course.OUT / "protocol.json")
    checkpoints = mix.read(course.OUT / "locked.json")
    for s in train.KEYS:
        if checkpoints[str(s)] != mix.read(course.receipt(s, course.END))["checkpoint"]:
            raise ValueError("Selected course endpoint changed")
    ordinary = {s: mix.read(train.receipt(s, "whole", course.END))["checkpoint"] for s in train.KEYS}
    dev = train.OUT / "evaluation"
    store.freeze(OUT / "lock.json", dict(course=checkpoints, ordinary=ordinary, parents={s: h for s, (_, h) in parents.items()},
        evaluation=r.train.sha(OUT / "protocol.json"), mid=r.train.sha(dev / "mid/results.json"),
        conditional=protocol["fixed_course_evaluation"], normal=mix.DEV_BLOCKS))
    conditional, normal = {}, {}
    for s in train.KEYS:
        prefix = get_model(cat, s, "initial")
        course_model = get_model(cat, s, "course")
        for label in POLICIES:
            model = course_model if label == "course" else get_model(cat, s, label)
            for arm in ARMS:
                blocks = conditional[s, label, arm] = []
                for key in protocol["fixed_course_evaluation"]:
                    if base.paused():
                        return
                    path = OUT / "conditional" / str(s) / label / arm / f"{key}.json.gz"
                    if not path.exists():
                        rows, cost, _ = course.collect(field, model, prefix, s, key, False, arm)
                        c.gzip_write(path, dict(rows=rows, cost=cost))
                    blocks.append(c.read_gz(path)["rows"])
        for label, folder in (("course", OUT / "normal" / str(s)),
                              ("ordinary", dev / "development-tapes" / f"{s}-whole-064"),
                              ("initial", dev / "development-tapes" / f"{s}-initial"),
                              ("parent", dev / "development-tapes" / f"{s}-parent"),
                              ("canonical_parent", train.study.OUT / "benchmarks/development" / f"{s}-parent")):
            blocks = normal[f"{s}-{label}"] = []
            for key in mix.DEV_BLOCKS:
                if base.paused():
                    return
                path = folder / f"{key}.json.gz"
                if label == "course" and not path.exists():
                    with benchmark.count_native_caps() as caps:
                        rows = base.play(train.study.engine, field, course_model, key, 32, False, s)[0]
                    for g, events in zip(rows, caps, strict=True):
                        g["cap_closes"] = events
                    c.gzip_write(path, rows)
                blocks.append(c.read_gz(path))
    base.source_parity(normal)
    scores = {name: benchmark.summarize(blocks) for name, blocks in normal.items()}
    pairs = {f"{s}-course/{label}": r.compare.interval(r.compare.compare(normal[f"{s}-course"], ref, False))
             for s in train.KEYS for label, ref in normal.items()
             if label.endswith("parent") or label in (f"{s}-ordinary", f"{s}-initial")}
    store.freeze(destination, dict(conditional=conditional_report(conditional),
                                   autonomous_normal=dict(absolute=scores, paired=pairs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    mode = parser.parse_args().mode
    register()
    if mode == "run":
        torch.set_num_threads(1)
        with mix.research.run_lock(OUT), base.p.replay.recover.deferred_opponent_discover(), train.native_support():
            run()
