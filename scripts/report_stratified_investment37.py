"""Compare pre-update upgrade/redraw scores to the already recorded paired continuations."""
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/policy-research/stratified-recruit-ppo-v1"
OUT = ROOT / "investment-readout"
WINDOWS = ((1, 32), (97, 128))


def digest(content):
    return hashlib.sha256(content).hexdigest()


def freeze(path, value):
    raw = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if raw != path.read_bytes():
            raise ValueError(f"Different frozen result: {path}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)


def block(s, i):
    rec_path = ROOT / str(s) / "stratified" / f"update-{i:03}.json"
    rec = json.loads(rec_path.read_bytes())
    data = rec_path.with_suffix(".json.gz").read_bytes()
    if digest(data) != rec["tape"]:
        raise ValueError("Changed recorded trajectories")
    panel = json.loads(gzip.decompress(data))
    cases = defaultdict(dict)
    for row in panel["rows"]:
        slot = cases[row["lane"]]
        if row["group"] in slot:
            raise ValueError("Repeated origin/group")
        slot[row["group"]] = row
    rows = []
    for groups in cases.values():
        root = groups[-1]
        if not root.get("split"):
            if set(groups) != {-1} or "rank" not in root:
                raise ValueError("Incomplete unsplit origin")
            continue
        up, redraw = groups[0], groups[1]
        pu, pr = root["probs"]
        if (set(groups) != {-1, 0, 1, 2} or root["fee"] <= 0
                or (up["pivot_action"], redraw["pivot_action"]) != (3, 1)
                or not math.isclose(pu, up["mass"], abs_tol=2e-6)
                or not math.isclose(pr, redraw["mass"], abs_tol=2e-6)
                or any(x["rank"] not in range(1, 9) for x in (up, redraw, groups[2]))):
            raise ValueError("Original contrast changed")
        rows.append(dict(i=i, lane=root["lane"], native=root["native"], turn=root["turn"], price=root["fee"],
                         pay_probability=pu, redraw_probability=pr, pay_rank=up["rank"], redraw_rank=redraw["rank"]))
    if len(cases) != panel["origins"] or len(rows) != panel["forks"]:
        raise ValueError("Incorrect assigned or eligible denominator")
    return rows, [x[-1]["native"] for x in cases.values()], digest(rec_path.read_bytes())


def analyze(rows):
    choose = np.asarray([x["pay_probability"] > x["redraw_probability"] for x in rows])
    u = np.asarray([x["pay_rank"] for x in rows])
    r = np.asarray([x["redraw_rank"] for x in rows])
    update = np.asarray([x["i"] for x in rows])
    gain = r-u
    preferred = np.where(choose, u, r)
    by_group = {}
    for label, take in (("pay", choose), ("redraw", ~choose)):
        values = gain[take]
        by_group[label] = dict(n=len(values), pay_better=int(sum(values > 0)), equal=int(sum(values == 0)),
                               pay_worse=int(sum(values < 0)), redraw_rank_minus_pay=float(values.mean()) if len(values) else None)
    # Expected gain from a random reassignment preserving each update's payment frequency.
    independent = np.empty(len(rows))
    for i in np.unique(update):
        take = update == i
        q = choose[take].mean()
        independent[take] = q * u[take] + (1-q) * r[take]
    return dict(eligible=len(rows), by_pairwise_preference=by_group,
                mean_rank=dict(always_pay=float(u.mean()), always_redraw=float(r.mean()), higher_scored=float(preferred.mean())),
                gain_vs_always_pay=float((u-preferred).mean()), gain_vs_always_redraw=float((r-preferred).mean()),
                gain_vs_within_update_frequency=float((independent-preferred).mean()))


def main():
    OUT.mkdir(exist_ok=True)
    freeze(OUT / "protocol.json", dict(driver=digest(Path(__file__).read_bytes()),
        study=digest((ROOT / "protocol.json").read_bytes()), windows=WINDOWS,
        question="On eligible normal training roots, did the higher pre-update probability of paying or refreshing "
                 "distinguish which of these two first actions produced a better paired terminal rank? Assess early "
                 "and endpoint windows of 32 updates separately; one root contributes once. Ties select redraw. "
                 "Compare to always paying, always refreshing and randomizing the same payment fraction within "
                 "each update. Use original common-future stochastic continuations. One imposed first action per "
                 "continuation; future payments remain possible in either arm. This is a prospective training "
                 "readout of evolving policies restricted to two legal alternatives, not autonomous action "
                 "frequency, independent deployment evidence or a test of delaying investment until next turn. "
                 "No change to training, endpoint selection, sampling or promotion."))
    for start, stop in WINDOWS:
        dest = OUT / f"updates-{start:03}-{stop:03}.json"
        if dest.exists() or not all((ROOT / str(s) / "stratified" / f"update-{stop:03}.json").exists()
                                    for s in (19001, 29003)):
            continue
        seeds = {}
        for s in (19001, 29003):
            roots, observations, receipts = [], [], {}
            for i in range(start, stop+1):
                rows, assigned, h = block(s, i)
                observations.extend(rows)
                roots.extend(assigned)
                receipts[i] = h
            if len(roots) != 32*(stop-start+1) or len(set(roots)) != len(roots):
                raise ValueError("Missing or repeated assigned opening")
            seeds[s] = dict(assigned=len(roots), unbranched=len(roots)-len(observations), **analyze(observations),
                            update_receipts=receipts)
        freeze(dest, dict(seeds=seeds))


if __name__ == "__main__":
    main()
