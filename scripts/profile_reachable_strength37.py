"""Measure where native operating trajectories reach the fixed training field's board scale."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import collect_goal_recruit37 as d

r, mix, c, np, store, L = d.r, d.mix, d.c, d.np, d.store, d.L
OUT = mix.research.OUT/"reachable-strength-v1"
TURNS = (8, 10, 12, 14)
FIT = tuple(i for i in range(d.BLOCKS) if i%4 != 3)


def reference(raw):
    out = {}
    for t in TURNS:
        values = defaultdict(list)
        for row in raw["rows"]:
            if row["turn"] == t:
                values[row["source_game"]].append(sum(x["atk"]+x["hp"] for x in row["minions"]))
        out[t] = dict(rows=sum(map(len, values.values())), sources=len(values),
            medians_of_source_board_totals=np.quantile([np.median(v) for v in values.values()], [.25, .50, .75]).tolist())
    return out


def collect(s, i, ref):
    path = d.OUT/str(s)/f"block-{i:03d}.json"
    rec = mix.read(path)
    tape = path.with_suffix(".json.gz")
    r.train.old.expect_sha(tape, rec["tapes_sha256"])
    info = c.read_gz(tape)
    games = info["games"]
    rows = []
    for lane, pair in enumerate(zip(*games, strict=True)):
        if pair[0]["native_seed"] != pair[1]["native_seed"]:
            raise ValueError("Different initial game between stochastic continuations")
        for side, game in enumerate(pair):
            by_turn = defaultdict(list)
            for end in game["end_turn"]:
                by_turn[end["turn"]].append(end)
            for t in TURNS:
                values = by_turn[t]
                # Requiring a unique actual learner END avoids confusing forced
                # expiry of the trainer's action budget with a normal decision.
                row = dict(block=i, root=game["native_seed"], lane=lane, side=side, turn=t, rank=game["placement"],
                    reached=str(t) in info["power_at_first_owned_action"][side][lane],
                    explicit_ends=len(values), paid_before=sum(v["price"] > 0 and v["turn"] <= t for v in game["upgrades"]))
                if len(values) == 1:
                    body = values[0]["total_atk_hp"]
                    row.update(body=body, tier=values[0]["tier"], meets=[body >= v for v in ref[t]["medians_of_source_board_totals"]])
                rows.append(row)
    return rows


def summarize(records):
    out = {}
    for t in TURNS:
        rows = [v for v in records if v["turn"] == t]
        indexed = {(v["root"], v["side"]):v for v in rows}
        roots = sorted({v["root"] for v in rows})
        if len(indexed) != 2*len(roots) or len(rows) != len(indexed):
            raise ValueError("Missing sibling or repeated root")
        ended = [v for v in rows if "body" in v]
        entries = []
        for j in range(3):
            high = [v for v in ended if v["meets"][j]]
            pairs = []
            for root in roots:
                a, b = [indexed[root, side] for side in (0, 1)]
                if "meets" in a and "meets" in b and a["meets"][j] != b["meets"][j]:
                    yes, no = (a, b) if a["meets"][j] else (b, a)
                    pairs.append((yes["block"], no["rank"]-yes["rank"]))
            blocks = np.array([[sum(v for k, v in pairs if k == b), sum(k == b for k, _ in pairs)] for b in FIT])
            rng = np.random.default_rng(711263+t)
            mass = blocks[rng.integers(len(FIT), size=(4000, len(FIT)))].sum(1)
            nonempty = mass[:, 1] > 0
            estimate = None if not len(pairs) else dict(mean=float(blocks[:, 0].sum()/len(pairs)),
                ci95=np.quantile(mass[nonempty, 0]/mass[nonempty, 1], [.025, .975]).tolist())
            entries.append(dict(attained=len(high), independent_roots_attained=len({v["root"] for v in high}),
                paid_attained=sum(v["paid_before"] > 0 for v in high), discordant_both_ended=len(pairs),
                paired_rank_improvement=estimate))
        out[t] = dict(all_games=len(rows), roots=len(roots), reached=sum(v["reached"] for v in rows), explicit_unique=len(ended),
            missing_end=sum(v["explicit_ends"] == 0 and v["reached"] for v in rows),
            duplicate_ends=sum(v["explicit_ends"] > 1 for v in rows),
            native_end_body_q25_q50_q75=np.quantile([v["body"] for v in ended], [.25,.50,.75]).tolist() if ended else None,
            both_ended=sum(all("body" in indexed[root, k] for k in (0,1)) for root in roots),
            tiers=dict(Counter(v["tier"] for v in ended)), thresholds=entries)
    return out


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        source = c.direct.pilot.DATA/"banks/train.json"
        raw = mix.read(source)
        if raw["role"] != "train" or len(set(raw["source_games"])) != 185:
            raise ValueError("Expected original training bank only")
        ref = reference(raw)
        store.freeze(OUT/"protocol.json", dict(code=r.train.sha(Path(__file__)), archive=r.train.sha(d.OUT/"data-protocol.json"),
            train_bank=r.train.sha(source), reference=ref, turns=TURNS, blocks=FIT,
            question="Can a policy naturally reach recorded opponents' board-size scale early enough to train from it? Current qualification belongs only to a potential training target. Use already-generated native FIT openings only, two behavior-policy draws, and 185 training sources. The two siblings can diverge in shop/combat randomness after different actions; association is not a causal effect of increasing stats.",
            definition="End-of-recruit native visible own total printed-current attack+health just before the learner submits an explicit END. The other distribution is the bank's recorded combat-setup opposing roster (it may already include combat-start effects); take each source's median body on a given turn then source quartiles. This is an attainable-scale proxy, not combat strength or an identical timing guarantee. Keep all roots, also count reached turns without a unique explicit END. Only score the primary paired association when BOTH siblings have a unique END of the same turn and exactly one exceeds or equals the prerecorded median.",
            gate="Primary T10 against the 50th percentile. For each seed at least 64 discordant independent roots, fitted mean rank difference >=+.25, positive 95% lower block-bootstrap bound. Other turns/thresholds descriptive. A pass is permission to test a learned attainable goal against raw rank, not for direct promotion, a proxy-only reward or a card preference label."))
        if register:
            return
        res, allowed = {}, []
        for s in d.SEEDS:
            rows = []
            for i in FIT:
                rows.extend(collect(s, i, ref))
            c.gzip_write(OUT/f"{s}-roots.json.gz", rows)
            table = summarize(rows)
            res[s] = table
            main = table[10]["thresholds"][1]
            v = main["paired_rank_improvement"]
            allowed.append(main["discordant_both_ended"] >= 64 and v is not None and v["mean"] >= .25 and v["ci95"][0] > 0)
        store.freeze(OUT/"results.json", dict(reference=ref, per_seed=res, target_qualification=bool(all(allowed))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    main(parser.parse_args().register)
