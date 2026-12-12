"""Fit decisions about two sequential payment opportunities from matched terminal trajectories."""
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/policy-research"
DATA = ROOT / "native-menu-exits-v1/investment"
OUT = ROOT / "native-menu-timing-v1"
SEEDS = (19001, 29003)
CONSTANTS = ((False, False), (False, True), (True, False), (True, True))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Existing lock differs: {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def features(pivot, ends):
    if pivot is None:
        return None
    previous = next((e for e in reversed(ends) if e["turn"] < pivot["turn"]), None)
    return [1., pivot["turn"] / 10, pivot["tier"] / 6, pivot["fee"] / 10,
            (pivot["gold"] - pivot["fee"]) / 10, pivot.get("price", 0) / 5,
            math.log1p(previous["total_atk_hp"]) / 6 if previous else 0.,
            previous["size"] / 7 if previous else 0., float(previous is not None)]


def load_blocks(seed, keys):
    rows = []
    for key in keys:
        arms = {}
        for name in ("natural", "advance", "delay"):
            index = DATA / "exact-inference" / str(seed) / name / f"{key}.json"
            ref = read(index)
            blob = Path(ref["path"]).read_bytes()
            if hashlib.sha256(blob).hexdigest() != ref["sha256"]:
                raise ValueError(f"Changed attribution tape {index}")
            arms[name] = json.loads(gzip.decompress(blob))["rows"]
        for natural, advance, delay in zip(*arms.values(), strict=True):
            native = natural["native_seed"]
            buy, fee = natural["alternative_buy"], natural["natural_paid"]
            if buy and fee and buy["at"] >= fee["at"]:
                raise ValueError("Competing purchase must precede the first natural payment")
            ranks = {"natural": natural["placement"]}
            for name, game, event in (("advance", advance, buy), ("delay", delay, fee)):
                if native != game["native_seed"] or bool(game["edits"]) != bool(event):
                    raise ValueError("Unmatched pivot or unrealized treatment")
                if event and game["edits"][0]["at"] != event["at"]:
                    raise ValueError("First experimental action did not occur at the specified pivot")
                if not event and game["actions"] != natural["actions"]:
                    raise ValueError("An absent opportunity changed the trajectory")
                ranks[name] = game["placement"]
            rows.append(dict(block=key, native=native, rank=ranks, buy=features(buy, natural["end_turn"]),
                             fee=features(fee, natural["end_turn"])))
    if len(rows) != 32 * len(keys) or len({r["native"] for r in rows}) != len(rows):
        raise ValueError("Missing independent openings")
    return rows


def regression(examples):
    if not examples:
        return [0.] * 9
    x, y = map(np.asarray, zip(*examples, strict=True))
    return np.linalg.solve(x.T @ x + 16 * np.eye(x.shape[1]), x.T @ y).tolist()


def defer_fit(rows):
    return regression([(r["fee"], r["rank"]["natural"] - r["rank"]["delay"]) for r in rows if r["fee"]])


def decisions(row, advance, delay):
    for event, name, param in (("buy", "advance", advance), ("fee", "delay", delay)):
        features_ = row[event]
        if features_ is not None:
            use = param if isinstance(param, bool) else np.dot(features_, param) > .10
            if use:
                return name
    return "natural"


def fit(rows, keys):
    rest = {k: defer_fit([r for r in rows if r["block"] != k]) for k in keys}
    earlier = []
    for r in rows:
        if r["buy"]:
            following = decisions(r, False, rest[r["block"]])
            earlier.append((r["buy"], r["rank"][following] - r["rank"]["advance"]))
    constants = [sum(r["rank"][decisions(r, a, b)] for r in rows) for a, b in CONSTANTS]
    return dict(advance=regression(earlier), delay=defer_fit(rows),
                best_constant=int(np.argmin(constants)), fitting_constant_rank_sums=constants,
                buy_count=len(earlier), fee_count=sum(r["fee"] is not None for r in rows))


def interval(values):
    arr = np.asarray(values)
    ix = np.random.default_rng(967301).integers(len(arr), size=(20000, len(arr)))
    return dict(mean=float(arr.mean()), ci=np.quantile(arr[ix].mean(1), [.025, .975]).tolist())


def evaluate(rows, model):
    new = [decisions(r, model["advance"], model["delay"]) for r in rows]
    selected = {f"constant_{i}": [decisions(r, *p) for r in rows] for i, p in enumerate(CONSTANTS)}
    selected["learned"] = new
    ranks = {k: np.asarray([r["rank"][arm] for r, arm in zip(rows, arms, strict=True)]) for k, arms in selected.items()}
    x = ranks["learned"]
    diffs = {"natural": ranks["constant_0"] - x, "best_constant": ranks[f"constant_{model['best_constant']}"] - x}
    abscores = {k: dict(mean_rank=float(v.mean()), first=int((v == 1).sum()), top4=int((v <= 4).sum()),
                        eighth=int((v == 8).sum())) for k, v in ranks.items()}
    actions = {name: new.count(name) for name in ("natural", "advance", "delay")}
    base = ranks["constant_0"]
    ok = (sum(n for k, n in actions.items() if k != "natural") >= 16 and
          (x <= 4).mean() >= (base <= 4).mean() - .02 and (x == 8).mean() <= (base == 8).mean() + .02 and
          all(d.mean() > 0 for d in diffs.values()))
    record = dict(absolute=abscores, comparisons={k: interval(v) for k, v in diffs.items()},
                  decisions=actions, fee_opportunities=sum(r["fee"] is not None for r in rows),
                  buy_opportunities=sum(r["buy"] is not None for r in rows), passes=bool(ok),
                  roots=[dict(native=r["native"], block=r["block"], chosen=arm, ranks=r["rank"])
                         for r, arm in zip(rows, new, strict=True)])
    return record, diffs


def main():
    attribution = read(DATA / "protocol.json")
    if digest(DATA / "protocol.json") != read(OUT / "protocol.json")["raw_protocol_sha256"]:
        raise ValueError("Unrecognized native timing contract")
    if not (DATA / "results.json").exists():
        raise ValueError("The complete attribution and pairing checks must finish first")
    keys = sorted(attribution["keys"], key=lambda k: hashlib.sha256(f"menu-timing-37-v1/{k}".encode()).digest())
    freeze(OUT / "split.json", dict(fit=keys[:8], held=keys[8:]))
    models = {str(s): fit(load_blocks(s, keys[:8]), keys[:8]) for s in SEEDS}
    freeze(OUT / "models.json", dict(code=digest(Path(__file__)), protocol=digest(OUT / "protocol.json"),
                                      data=digest(DATA / "results.json"), split=digest(OUT / "split.json"), seeds=models))
    results = {}
    by_seed = []
    for s in SEEDS:
        result, diffs = evaluate(load_blocks(s, keys[8:]), models[str(s)])
        results[str(s)] = result
        by_seed.append(diffs)
    if [r["native"] for r in results["19001"]["roots"]] != [r["native"] for r in results["29003"]["roots"]]:
        raise ValueError("Seed-equal interval requires shared evaluation openings")
    equal = {k: interval(np.mean([d[k] for d in by_seed], axis=0)) for k in by_seed[0]}
    passes = all(v["passes"] for v in results.values()) and all(v["mean"] >= .05 and v["ci"][0] > 0 for v in equal.values())
    freeze(OUT / "results.json", dict(seeds=results, equal=equal, qualifies=passes, weights=digest(OUT / "models.json"),
                                       new_simulations=0, sealed_sources=0))


if __name__ == "__main__":
    main()
