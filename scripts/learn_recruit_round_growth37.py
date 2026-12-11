"""Learn persistent warband growth across an actual native round boundary."""
import argparse
from collections import Counter
from pathlib import Path

import learn_native_play_effects37 as plays

d, np, r, mix, c, L, store = plays.d, plays.np, plays.r, plays.mix, plays.c, plays.L, plays.store
OUT = mix.research.OUT / "round-growth-v1"
TURNS = tuple(range(5, 13))


def design(enc, ff, ids, stats):
    present = ids > 0
    atk = np.maximum(stats[:, :, 0], 0)
    hp = np.maximum(stats[:, :, 1], 0)
    body = np.log1p(atk.sum(1) + hp.sum(1)) / 5
    size = present.sum(1) / 7
    count = enc.words[ids].sum(1) / 3
    tribes = enc.tribes[ids].sum(1) / 3
    return np.column_stack((np.ones(len(ids)), ff, body, body*body, size,
                            np.log1p(atk.max(1))/5, np.log1p(hp.max(1))/5,
                            count, tribes, count*body[:, None], tribes*size[:, None]))


def content(ids, supported):
    # One contribution per occupied slot, independent of roster order.
    lookup = np.zeros(max(int(ids.max(initial=0)), max(supported, default=0))+1, int)
    lookup[supported] = np.arange(1, len(supported)+1)
    index = lookup[ids]
    x = np.zeros((len(ids), len(supported)+1))
    np.add.at(x, (np.arange(len(ids))[:, None], index), 1.)
    return x[:, 1:]


def extract(seed, block, enc):
    record = d.OUT / str(seed) / f"block-{block:03d}.json"
    meta = mix.read(record)
    path = Path(meta["arrays"])
    tape = record.with_suffix(".json.gz")
    r.train.old.expect_sha(path, meta["sha256"])
    r.train.old.expect_sha(tape, meta["tapes_sha256"])
    games = c.read_gz(tape)["games"]
    with np.load(path, allow_pickle=False) as archive:
        f, ids, tag, act, sides = [archive[k] for k in ("f", "ids", "tag", "act", "side")]
    # The stored card vector starts at the board, the live model's vector starts at the hero.
    boards = ids[:, :L.N_BOARD]
    bodies = f[:, slice(*L.F["board"])].reshape(len(f), L.N_BOARD, L.MINION_F)
    if not np.array_equal(boards != 0, bodies[:, :, 0] > 0):
        raise ValueError("Packed card and live board feature layout disagree")
    indices = {(int(side), int(lane), int(step)): i for i, (side, (lane, _, step)) in enumerate(zip(sides, tag))}
    counts = Counter()
    pre, post = [], []
    for j in np.flatnonzero((act == L.A_END) & np.isin(tag[:, 1], TURNS) & (f[:, L.F["pending"][0]] > 0)):
        side = int(sides[j])
        lane, turn, step = map(int, tag[j])
        actions = games[side][lane]["actions"]
        if actions[step] != L.A_END:
            raise ValueError("Archived END is misaligned")
        counts["ordinary_end"] += 1
        k = indices.get((side, lane, step+1))
        if step+1 == len(actions):
            counts["game_finished_without_next_owned_action"] += 1
        elif k is None:
            counts["next_owned_action_outside_archive_support"] += 1
        elif tag[k, 1] != turn+1:
            counts["next_owned_action_not_next_round"] += 1
        elif not np.array_equal(boards[j], boards[k]):
            counts["visible_roster_changed"] += 1
        else:
            pre.append(j)
            post.append(k)
            counts["retained"] += 1
    left, right = np.asarray(pre, int), np.asarray(post, int)
    stats = np.rint(10*bodies[:, :, 1:3])
    change = stats[right].sum((1, 2)) - stats[left].sum((1, 2))
    counts["nonzero"] = int(np.count_nonzero(change))
    counts["gain_at_least_10"] = int((change >= 10).sum())
    ff = f[left][:, [0, 3, 5, 6, 7, 10]].astype(float)
    x = design(enc, ff, boards[left], stats[left])
    if not np.allclose(x, design(enc, ff, boards[left, ::-1], stats[left, ::-1])):
        raise ValueError("Prediction changes with arbitrary slot enumeration")
    return dict(x=x, ids=boards[left].copy(), y=np.arcsinh(change / 10), root=block*d.N+tag[left, 0],
                side=sides[left], turn=tag[left, 1], counts=dict(counts))


def train(parts):
    ids = np.concatenate([p["ids"] for p in parts])
    roots = np.concatenate([p["root"] for p in parts])
    x = np.concatenate([p["x"] for p in parts])
    y = np.concatenate([p["y"] for p in parts])
    memberships = {(int(i), int(root)) for row, root in zip(ids, roots) for i in set(row) if i}
    support = Counter(i for i, _ in memberships)
    supported = sorted(i for i, n in support.items() if n >= 4 and np.count_nonzero(ids == i) >= 8)
    richer = np.column_stack((x, content(ids, supported)))
    w = 1 / np.bincount(roots)[roots]
    w /= w.mean()
    models = {}
    for mode, matrix in (("public_summary", x), ("with_card_ids", richer)):
        penalty = np.full(matrix.shape[1], 16.)
        penalty[0] = .01
        normal = matrix.T * w
        coef = np.linalg.solve(normal @ matrix + np.diag(penalty), normal @ y)
        if not np.isfinite(coef).all():
            raise ValueError("Unstable round-growth fit")
        models[mode] = coef.tolist()
    return dict(rows=len(y), roots=len(set(roots.tolist())), supported=supported, models=models)


def score_part(part, model):
    x = part["x"]
    co = np.asarray(model["models"]["with_card_ids"])
    estimate = x @ co[:x.shape[1]] + content(part["ids"], model["supported"]) @ co[x.shape[1]:]
    return np.column_stack((np.zeros(len(x)), x @ model["models"]["public_summary"], estimate))


def report(parts, model):
    outcomes, pairs, counts = {}, {}, Counter()
    for b in parts:
        counts.update(b["counts"])
        pred = score_part(b, model)
        index = {}
        for j, (root, turn, side) in enumerate(zip(b["root"], b["turn"], b["side"])):
            key = int(root), int(turn), int(side)
            if key in index:
                raise ValueError("Duplicated interval on one round-end trajectory")
            index[key] = j
            outcomes.setdefault(int(root), []).append((pred[j]-b["y"][j])**2)
        for (root, turn, side), j in index.items():
            k = index.get((root, turn, 1))
            if side != 0 or k is None or np.array_equal(np.sort(b["ids"][j]), np.sort(b["ids"][k])):
                continue
            err = (pred[k]-pred[j]) - (b["y"][k]-b["y"][j])
            pairs.setdefault(root, []).append(err*err)

    def aggregate(rows):
        units = np.stack([np.mean(a, axis=0) for a in rows.values()])
        mean = units.mean(0)
        rng = np.random.default_rng(58691)
        draws = units[rng.integers(len(units), size=(8000, len(units)))].mean(1)
        def relative(x):
            return np.stack((1-x[..., 1]/x[..., 0], 1-x[..., 2]/x[..., 1]), axis=-1)
        return dict(roots=len(rows), observations=sum(map(len, rows.values())), mse=mean.tolist(),
                    improvement=relative(mean).tolist(), ci95=np.quantile(relative(draws), [.025, .975], axis=0).T.tolist())
    return dict(counts=dict(counts), factual=aggregate(outcomes), paired=aggregate(pairs))


def main(register):
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, _, catalog, _, ref = r.train.field.inputs()
        protocol = OUT / "protocol.json"
        store.freeze(protocol, dict(code=r.train.sha(Path(__file__)), public_encoder=r.train.sha(Path(plays.__file__)),
            archive=r.train.sha(d.OUT/"data-protocol.json"), bank=ref["replay_banks"]["warmstart"],
            engine=engine.build_info()["source_hash"], turns=TURNS,
            motive="In the first four fitting blocks per seed, ordinary ends with an adjacent T+1 decision and identical public board card slots showed nonzero persistent body change 1188/1595 and 1172/1569 times. A new body still entering play is not required. The prior immediate play-effect forecast does not estimate these recurring changes.",
            sample="Both native stochastic siblings. First owned action immediately following an accepted regular END, on exactly T+1, before any further learner action. Keep only unchanged ordered board card IDs; this establishes the same public roster, not entity-level provenance. Exclude and count terminal/missing/changed cases. Target asinh((next visible board attack+HP minus pre-END total)/10), including actual combat, end/start effects and negative changes. Conditional on reaching the next observed turn. This is not damage, fight odds, causal slot credit or terminal rank.",
            model="Separate fits per seed. Compare zero change, ridge regression on current turn/HP/armor/gold/tier/live seats, size and body moments, printed board keyword/tribe counts and their common body/occupancy interactions, then add regularized per-card roster counts. Eligible card coefficients require at least 8 slot appearances across 4 fitting roots. Root-equal loss, ridge 16 except intercept .01. No other seats, future, identity of source, exact end result or prior intervention label at inference.",
            design="Fit the pre-existing 36 fit blocks per seed. Lock both before assessing the 12 previously exposed offline hold blocks per seed. Report all adjacent observations and, separately, differences between the two independently played siblings ending the same round under distinct card multisets at the same original opening. Root-equal comparisons cluster both siblings and all their turns. These differences include intervening play/luck, not randomized isolated card swaps.",
            gate="At least 128 held roots with paired roster contrasts per seed. Compared to the public summary, require at least 3% reduction in both ordinary and sibling-difference transformed MSE per seed, with both root bootstrap 95% lower limits positive. Supports new native intervention qualification only. Do not reward predicted stats or assume a rare hero/combination becomes causal from this regression."))
        if register:
            return
        enc = plays.Encoder(catalog)
        def load_parts(seed, held):
            parts = []
            for i in range(d.BLOCKS):
                if (i % 4 == 3) != held:
                    continue
                if (mix.research.RUN / "pause.requested").exists():
                    return None
                parts.append(extract(seed, i, enc))
            return parts
        for s in d.SEEDS:
            p = OUT / str(s) / "weights.json"
            if not p.exists():
                parts = load_parts(s, False)
                if parts is None:
                    return
                store.freeze(p, train(parts))
                print("fit", s, sum(len(x["y"]) for x in parts), flush=True)
        store.freeze(OUT/"locked.json", {s:r.train.sha(OUT/str(s)/"weights.json") for s in d.SEEDS})
        results = {}
        for s in d.SEEDS:
            parts = load_parts(s, True)
            if parts is None:
                return
            results[s] = report(parts, mix.read(OUT/str(s)/"weights.json"))
        eligible = all(v["paired"]["roots"] >= 128 and all(v[k]["improvement"][1] >= .03
                     and v[k]["ci95"][1][0] > 0 for k in ("factual", "paired")) for v in results.values())
        store.freeze(OUT/"held.json", dict(seeds=results, eligible_for_intervention=eligible))
        print("held", eligible, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    main(parser.parse_args().register)
