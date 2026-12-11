"""Check a learned scaling-unit preference on an existing all-legal paired purchase panel."""
import argparse
from pathlib import Path

import learn_recruit_round_growth37 as growth
import train_timewarp_choices37 as purchases

np, mix, c, r, store = growth.np, growth.mix, growth.c, growth.r, growth.store
OUT = growth.OUT/"paired-purchases"


def summarize(rows, denominator):
    if not rows:
        return dict(roots=0)
    measures = np.asarray([[v["rank_gain"], v["first_gain"], v["top_four_gain"], v["eighth_change"]] for v in rows])
    rng = np.random.default_rng(570181)
    draws = measures[rng.integers(len(rows), size=(6000, len(rows)))].mean(1)
    return dict(roots=len(rows), fraction_of_eligible=len(rows)/denominator, gain=measures.mean(0).tolist(),
                ci95=np.quantile(draws, [.025, .975], axis=0).T.tolist())


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        files = {s:sorted((purchases.OUT/str(s)).glob("block-*.json.gz")) for s in growth.d.SEEDS}
        if any([f.name for f in group] != [f"block-{i:03d}.json.gz" for i in range(1, 40)] for group in files.values()):
            raise ValueError("Earlier purchase experiment coverage changed")
        locked = mix.read(growth.OUT/"locked.json")
        store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), coefficient_files=locked,
            data={s:{p.name:r.train.sha(p) for p in f} for s,f in files.items()},
            condition="The two strongest per-card round-growth coefficients in both seed-local fits belong to Timewarped units. Test acquisition with ordinary follow-up separately from the new sale-and-deployment policy using the archived all-legal first-purchase panel. Baseline is each menu's original donor choice; remaining decisions follow that block's original frozen continuation. These are old development roots with known aggregate experiments and never final confirmation.",
            intervention="Keep the original donor choice unless it is a supported minion and another supported simultaneously legal minion at exactly the same visible temporal price has a fitted card coefficient at least .15 higher. Choose the largest coefficient among these options, deterministic original slot order. Keep all other purchases, spells and leave decisions. The unit coefficient is an association estimated on different native games; it supplies no prior proof of a useful transaction. No policy modification on any unoffered menu.",
            comparison="Each old root has two paired independent random futures for every legal first choice. Average alternative-vs-original actual native rank gain and first/top4/eighth differences over the two before the root bootstrap. Report all reached menus, changed menus, originally scheduled openings not reaching the requested visit, T6/T9 and ongoing continuation versions. No new engine or action and no positive credit for acquiring a unit. No new live evaluation authorized by this result alone."))
        if register:
            return
        result = {}
        for s, paths in files.items():
            p = growth.OUT/str(s)/"weights.json"
            r.train.old.expect_sha(p, locked[str(s)])
            model = mix.read(p)
            co = model["models"]["with_card_ids"][len(model["models"]["public_summary"]):]
            coefficients = dict(zip(model["supported"], co, strict=True))
            cases, missed, versions, observed = [], 0, {}, set()
            for path in paths:
                b = c.read_gz(path)
                missed += int(b["missed"])
                versions[str(b["previous"])] = versions.get(str(b["previous"]), 0)+len(b["rows"])
                if len(b["rows"])+b["missed"] != purchases.GAMES:
                    raise ValueError("Incomplete earlier purchase capture denominator")
                for v in b["rows"]:
                    if v["native"] in observed:
                        raise ValueError("Repeated native purchase root")
                    observed.add(v["native"])
                    ids = v["cards"]
                    x = np.asarray(v["x"])
                    donor = int(v["donor"])
                    new = donor
                    if ids[donor] in coefficients and x[donor, 0] == 1:
                        others = [j for j, card in enumerate(ids) if card in coefficients and x[j, 0] == 1
                                  and x[j, 2] == x[donor, 2] and coefficients[card]-coefficients[ids[donor]] >= .15]
                        if others:
                            new = max(others, key=lambda j:coefficients[ids[j]])
                    ranks = np.asarray(v["ranks"])
                    if ranks.shape != (len(ids), purchases.FUTURES) or len(set(v["futures"])) != purchases.FUTURES:
                        raise ValueError("Incomplete old counterfactual panel")
                    base, chosen = ranks[donor], ranks[new]
                    cases.append(dict(root=v["root"], native=v["native"], turn=v["turn"], block=b["block"],
                        changed=new != donor, old=ids[donor], new=ids[new], futures=v["futures"],
                        donor_ranks=base.tolist(), new_ranks=chosen.tolist(), rank_gain=float((base-chosen).mean()),
                        first_gain=float((chosen == 1).mean()-(base == 1).mean()),
                        top_four_gain=float((chosen <= 4).mean()-(base <= 4).mean()),
                        eighth_change=float((chosen == 8).mean()-(base == 8).mean())))
            c.gzip_write(OUT/f"{s}-roots.json.gz", cases)
            n = len(cases)
            result[s] = dict(scheduled=len(paths)*purchases.GAMES, missed=missed, versions=versions,
                reached=summarize(cases, n), changed=summarize([v for v in cases if v["changed"]], n),
                by_turn={t:summarize([v for v in cases if v["turn"] == t], n) for t in (6, 9)})
        store.freeze(OUT/"results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    main(parser.parse_args().register)
