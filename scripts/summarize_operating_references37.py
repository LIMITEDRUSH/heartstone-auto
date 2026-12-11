"""Paired descriptive analysis of two completed, prescheduled normal-opening panels."""
from itertools import chain
from pathlib import Path

import collect_goal_recruit37 as d

mix, c, np, store = d.mix, d.c, d.np, d.store
BASE = mix.research.OUT
OUT = BASE / "economic-reference-panels-v1"
ACTORS = ("economic-19001", "economic-29003", "parent-19001", "parent-29003")
PANELS = {"goal-conditioned-recruit-v1": 333739000, "native-action-returns-v1": 591739000}


def absolute(rows):
    stats = mix.dev.score(rows)
    continued = 0
    for row in rows:
        paid = next((u for u in row["upgrades"] if u["price"] > 0), None)
        if paid and any(e["turn"] >= paid["turn"] + 2 for e in row["end_turn"]):
            continued += 1
    stats["end_recruit_at_least_two_turns_after_first_payment"] = continued
    stats["positive_price_legal_decisions"] = sum(r["paid_legal"] for r in rows)
    stats["positive_price_legal_other_action"] = sum(r["paid_declined"] for r in rows)
    return stats


def summarize(blocks):
    joined = {a: list(chain.from_iterable(b[a] for b in blocks)) for a in ACTORS}
    ranks = {a: np.array([r["placement"] for r in rows]) for a, rows in joined.items()}
    rng = np.random.default_rng(391417)
    indices = np.concatenate([32*i+rng.integers(0, 32, (10000, 32)) for i in range(len(blocks))], axis=1)
    deltas = {f"{a}_vs_{b}": d.r.compare.val.delta_metrics(ranks[a], ranks[b])
              for a in ACTORS[:2] for b in ACTORS[2:]}
    deltas["seed_equal_vs_own_parent"] = (deltas["economic-19001_vs_parent-19001"] +
                                           deltas["economic-29003_vs_parent-29003"]) / 2
    paired = {}
    for label, values in deltas.items():
        sims = np.stack([values[ix].mean(1) for ix in np.array_split(indices, 20)])
        paired[label] = dict(point=values.mean(0).tolist(),
                             interval=np.quantile(sims.reshape(-1, 4), [.025, .975], axis=0).T.tolist())
    return dict(absolute={a: absolute(rows) for a, rows in joined.items()}, paired=paired)


def main():
    manifest, panels, seen = {}, {}, set()
    for name, start in PANELS.items():
        path = BASE/name/"normal"
        manifest[name] = dict(protocol=d.r.train.sha(path/"protocol.json"), tapes={})
        panels[name] = []
        for i in range(8):
            key = start + i*64
            block = {}
            for actor in ACTORS:
                role, seed = actor.split("-")
                label = actor if name == "goal-conditioned-recruit-v1" else f"{seed}-{role}"
                tape = path/label/f"{key}.json.gz"
                manifest[name]["tapes"][tape.relative_to(path).as_posix()] = d.r.train.sha(tape)
                block[actor] = c.read_gz(tape)
            keys = [r["native_seed"] for r in block[ACTORS[0]]]
            if len(set(keys)) != 32 or seen.intersection(keys):
                raise ValueError("Incomplete or duplicated native origins")
            for rows in block.values():
                if [r["native_seed"] for r in rows] != keys or any(not 1 <= r["placement"] <= 8 for r in rows):
                    raise ValueError("Unpaired or missing terminal placement")
            for games in zip(*block.values(), strict=True):
                draws = {}
                for game in games:
                    if not game["sources"]:
                        raise ValueError("Paired panel lacks source draws")
                    for turn, seat, source in game["sources"]:
                        if draws.setdefault((turn,seat), source) != source:
                            raise ValueError("Divergent matching source draws")
            seen.update(keys)
            panels[name].append(block)
    scope = ("Descriptive reuse of two fixed 256-origin panels with both unmodified 6M parents and both Gen24 "
             "economic policies, all 185-source mixed training-bank normal native starts. The repeatedly seen "
             "192-origin selection panel and post-payment hybrid policies are excluded. All four policies paired "
             "on identical origins and source draws at shared seat-turns. Conditional fixed-bank 95% percentile "
             "intervals, 10000 joint resamples of origins within each of 16 fixed blocks; no source-generalization "
             "or independent promotion claim. A later END is an observation of survival; another legal action "
             "does not establish a profitable decision to stay.")
    OUT.mkdir(parents=True, exist_ok=True)
    store.freeze(OUT/"inputs.json", dict(scope=scope, input_panels=manifest, code=d.r.train.sha(Path(__file__))))
    result = {k: summarize(v) for k, v in panels.items()}
    result["pooled"] = summarize(list(chain.from_iterable(panels.values())))
    store.freeze(OUT/"results.json", dict(input_sha256=d.r.train.sha(OUT/"inputs.json"),
                 columns=["rank_gain", "first_fraction_change", "top4_fraction_change", "eighth_fraction_change"],
                 panels=result))
    print(result["pooled"]["paired"], flush=True)


if __name__ == "__main__":
    main()
