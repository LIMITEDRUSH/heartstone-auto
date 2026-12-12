"""Describe the pre-fee purchase opportunity at the first natural payment, using existing paired ranks."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from train_public_warband_strength37 import BASE, digest, freeze


ROOT = BASE / "endpoint-payment-value-v1"
OUT = ROOT / "first-shop"
GROUPS = ("priced_minion_lost", "priced_minion_still_affordable", "no_affordable_priced_minion")


def classify(root):
    if root["cash_affordable_after_fee"]:
        return GROUPS[1]
    if root["cash_affordable_minions"]:
        return GROUPS[0]
    return GROUPS[2]


def main(register):
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"protocol.json",dict(driver=digest(Path(__file__)),comparison=digest(ROOT/"protocol.json"), groups=GROUPS,
          purpose="Before inspecting aggregate intervention outcomes, define one descriptive split among naturally "
          "paying roots using only original posted gold availability in the already visible shop. Does paying remove "
          "the ability to purchase every currently affordable ordinary gold-priced minion, retain the ability to buy "
          "at least one, or was none affordable beforehand? The alternative actually chosen may be a refresh, a spell "
          "or another action. Small samples and multiple descriptive cells preclude a timing rule. Keep original "
          "primary tests and all denominators. No further native simulations or use of nonpaying roots as routed controls."))
    if register:
        return
    outcome = json.loads((ROOT/"results.json").read_bytes())
    seeds = {}
    for seed in (19001,29003):
        groups = {k:[] for k in GROUPS}
        for file in sorted((ROOT/str(seed)/"natural").glob("*.json.gz")):
            arms = [json.loads(gzip.decompress((ROOT/str(seed)/role/file.name).read_bytes()))["rows"]
                    for role in ("natural","defer_one_turn","no_cash")]
            for natural, delayed, suppressed in zip(*arms,strict=True):
                if not (natural["native_seed"]==delayed["native_seed"]==suppressed["native_seed"]):
                    raise ValueError("Mismatched payment openings")
                root=natural["root"]
                if root is not None:
                    groups[classify(root)].append([a["placement"] for a in (natural,delayed,suppressed)])
        if sum(map(len,groups.values()))!=outcome["absolute"][f"{seed}-natural"]["paying_cohort"]["games"]:
            raise ValueError("Missing naturally paying root")
        rng=np.random.default_rng([seed,3821])
        seeds[seed]={}
        for label,rows in groups.items():
            if not rows:
                seeds[seed][label]=dict(n=0)
                continue
            ranks=np.array(rows)
            d=ranks[:,1:]-ranks[:,:1]
            boot=d[rng.integers(0,len(d),(6000,len(d)))].mean(1)
            seeds[seed][label]=dict(n=len(rows),mean_ranks=ranks.mean(0).tolist(),
                gain_vs_delay_and_vs_no_cash=d.mean(0).tolist(),intervals=np.quantile(boot,[.025,.975],axis=0).T.tolist())
    freeze(OUT/"results.json",dict(primary_result=digest(ROOT/"results.json"), seeds=seeds))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--register",action="store_true")
    main(cli.parse_args().register)
