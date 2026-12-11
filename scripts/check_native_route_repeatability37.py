"""Measure whether native decisions picked on other futures still improve true rank on the remaining future."""
import argparse
from pathlib import Path

import collect_goal_recruit37 as d

r, mix, np, c, store = d.r, d.mix, d.np, d.c, d.store
OUT = mix.research.OUT/"route-repeatability-v1"
ARCHIVES = ("investment-gate-v1", "turn-options-v1", "shop-target-v1", "timewarp-choice-v1")


def menus(task, row):
    if task == "investment-gate-v1":
        if not row["paid"] or row["fee"] <= 0:
            return []
        return [("paid_gate", np.array([row["hold_rank"], row["up_rank"]]), 0)]
    if task == "turn-options-v1":
        hold = np.array(row["rank"][:2])
        parts = [("operations_while_holding", hold, 0)]
        if row["can_upgrade"] and row["fee"] > 0:
            upgrade = np.array(row["rank"][2:])
            parts += [("operations_after_paying", upgrade, 0),
                      ("paid_timing_either_operator", np.stack((hold.mean(0), upgrade.mean(0))), 0),
                      ("full_paid_menu", np.concatenate((hold, upgrade)), 0)]
        return parts
    if task == "shop-target-v1":
        return [("purchase_target", np.array([row["chosen_ranks"], row["other_ranks"]]), 0)]
    return [("timewarp_purchase", np.array(row["ranks"]), row["donor"])]


def case(values, default):
    a, n = values.shape
    if a < 2 or n < 2 or not np.logical_and(values >= 1, values <= 8).all():
        raise ValueError("Incomplete paired terminal ranks")
    selected = np.zeros(n)
    changed = 0.
    for k in range(n):
        fit = (values.sum(1)-values[:, k])/(n-1)
        winners = np.flatnonzero(fit == fit.min())
        if default in winners:
            winners = [default]
        selected[k] = values[winners, k].mean()
        changed += default not in winners
    rel = values-values.mean(0, keepdims=True)
    second = ((rel.sum(1)**2)-(rel*rel).sum(1))/(n*(n-1))
    return dict(selected=float(selected.mean()), default=float(values[default].mean()),
                uniform=float(values.mean()), fixed=values.mean(1).tolist(), changed=changed/n,
                cross_product=float(second.mean()), total_second=float((rel*rel).mean()))


def summarize(rows, use_fixed):
    columns = ["gain_vs_default", "gain_vs_uniform", "switch_fraction", "cross_future_second", "single_future_second"]
    if use_fixed:
        columns += [f"gain_vs_fixed_{i}" for i in range(len(rows[0]["fixed"]))]
    by = {}
    for row in rows:
        vals = [row["default"]-row["selected"], row["uniform"]-row["selected"], row["changed"],
                row["cross_product"], row["total_second"]]
        if use_fixed:
            vals += [v-row["selected"] for v in row["fixed"]]
        by.setdefault(row["block"], []).append(vals)
    sums = np.stack([np.sum(v, axis=0) for v in by.values()])
    sizes = np.array(list(map(len, by.values())))
    rng = np.random.default_rng(605041)
    pick = rng.integers(len(sizes), size=(6000, len(sizes)))
    sample = sums[pick].sum(1)/sizes[pick].sum(1)[:, None]
    mean = sums.sum(0)/sizes.sum()
    lo, hi = np.quantile(sample, [.025, .975], axis=0)
    return dict(roots=len(rows), blocks=len(by), estimates={k:dict(point=v, ci95=[l, h])
        for k, v, l, h in zip(columns, mean, lo, hi, strict=True)})


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        files = {(s, name):sorted((mix.research.OUT/name/str(s)).glob("block-*.json.gz")) for s in d.SEEDS for name in ARCHIVES}
        digest = {str(s):{name:{p.name:r.train.sha(p) for p in files[s, name]} for name in ARCHIVES} for s in d.SEEDS}
        store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), input_files=digest,
            task="Before collecting more investment labels, distinguish whether noisy native counterfactual menus contain reproducible choice information at all. Use all previously committed training-source paired-future blocks for investment timing, full-turn operating choices, purchase target and Timewarp acquisition. These are exposed research archives using their own historical continuations, not independent final validation.",
            estimator="Choose a lowest average native rank action on all OTHER futures at the same root, score it only on the omitted independent native future. Rotate holdout over all 2 or 3 futures. Prefer each original baseline in ties; otherwise equally average tied alternatives without consulting the held outcome. Root-equal estimands. Compare with default and uniform, plus every always-same route for fixed menus. Independently estimate mean squared within-root option effects using distinct-future cross-products of menu-centered ranks; sampling noise may give a negative estimate. Report same-future second moment as contrast. Bootstrap entire acquisition blocks, unchanged arm pairing. No search or hidden information in a deployed actor; this is a nondeployable privileged diagnostic, neither a bound nor proof such effects can be learned from public information.",
            separation="Paid gate requires verified positive cost. In 4-way full-turn menus, compare upgrade/hold at equal 50:50 mixture of the two operating controllers using the same three futures. Also compare the whole-turn operating controllers within hold and within pay independently. Omit illegal/free upgrade alternatives from paid questions and retain them in the full acquisition denominator. Selection probabilities, price, acquired and scheduled counts stored. Shop choices are the old preselected alternative and originally chosen buy. Timewarp varies in menu size; only original donor and uniform have common meanings across roots.",
            decision="Only a paid-timing archive where BOTH seeds' independent-future selector beats each constant pay and hold policy, mean gain over the better constant within seed >=.10, and both seeds have a positive block-bootstrap lower bound vs each constant qualifies a future new-root value-of-information study. Choosing pay on some roots and hold on others is necessary; require switch fraction between 5% and 95%. This does not promote an old original-gate model; any new procedure must use new Gen24 roots, public policy and its own frozen normal comparison. Other menus exploratory, publish all, and do not switch primary hypothesis to a positive secondary arm."))
        if register:
            return
        output = {}
        for s in d.SEEDS:
            results, denominator = {}, {}
            for task in ARCHIVES:
                keys, records = set(), {}
                total = missed = captured = 0
                for i, path in enumerate(files[s, task]):
                    data = c.read_gz(path)
                    n = data.get("candidates", 16)
                    loss = data.get("unfilled", data.get("missed", 0))
                    if n != loss+len(data["rows"]):
                        raise ValueError("Scheduled acquisition denominator does not close")
                    total += n
                    captured += len(data["rows"])
                    missed += loss
                    for row in data["rows"]:
                        native = row.get("native_seed", row.get("seed", row.get("native")))
                        future = row.get("futures", row.get("future_hashes"))
                        if native is None or native in keys or not future or len(set(future)) != len(future):
                            raise ValueError("Original independent root/future grouping not verified")
                        keys.add(native)
                        for label, ranks, baseline in menus(task, row):
                            if ranks.shape[1] != len(future):
                                raise ValueError("Unpaired action alternatives")
                            records.setdefault(label, []).append(dict(**case(ranks, baseline), block=i,
                                native=native, turn=row["turn"], future=future))
                denominator[task] = dict(blocks=len(files[s, task]), scheduled=total, missed=missed, captured=captured)
                for name, rows in records.items():
                    results[name] = summarize(rows, name != "timewarp_purchase")
                    c.gzip_write(OUT/str(s)/f"{name}.json.gz", rows)
            output[s] = dict(denominator=denominator, menus=results)
        eligible = {}
        for name in ("paid_gate", "paid_timing_either_operator"):
            metrics = [v["menus"][name]["estimates"] for v in output.values()]
            gains = [[m[f"gain_vs_fixed_{arm}"] for arm in (0, 1)] for m in metrics]
            eligible[name] = bool(all(.05 <= m["switch_fraction"]["point"] <= .95 for m in metrics)
                and all(min(x["ci95"][0] for x in pair) > 0 for pair in gains)
                and np.mean([min(x["point"] for x in pair) for pair in gains]) >= .10)
        store.freeze(OUT/"results.json", dict(by_seed=output, paid_eligibility=eligible))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    main(p.parse_args().register)
