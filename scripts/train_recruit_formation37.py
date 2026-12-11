"""Learn a late-recruit board ordering from matched native combat outcomes."""
from pathlib import Path

from bgagent.library import inject
import train_native_tech_trades37 as tech

study, mix, c, np = tech.study, tech.mix, tech.c, tech.np
OUT = mix.research.OUT / "recruit-formation-v1"
KEYS = {19001: 679_000_000, 29003: 685_000_000}
BLOCKS = 32
TAGS = ("deathrattle", "avenge", "start of combat", "after", "whenever", "adjacent",
        "left-most", "right-most", "summon")


class Formation:
    def __init__(self, catalog):
        self.tags = {k-1: [float(tag in card["text"].lower()) for tag in TAGS]
                     for k, card in catalog.cards.items()}

    def units(self, board):
        atk = np.log1p([max(0, m["atk"]) for m in board])
        hp = np.log1p([max(0, m["hp"]) for m in board])
        bits = np.asarray([[(m["kw"] >> i) & 1 for i in range(13)] for m in board])
        tags = np.asarray([self.tags[m["card"]] for m in board])
        return np.column_stack((atk / 5, hp / 5, atk - atk.mean(), hp - hp.mean(),
                                bits, tags, (atk / 5)[:, None] * bits, (hp / 5)[:, None] * bits))

    @staticmethod
    def features(units, orders):
        # Score position and survival-sensitive endpoints; identities only look up printed text.
        n = len(units)
        position = np.linspace(1, -1, n)
        basis = np.stack((position, (position == 1), (position == -1), position**2))
        design = np.einsum("pn,knd->kpd", basis, units[np.asarray(orders)]) / n
        return design.reshape(len(orders), -1)


def insert_order(n, action):
    src, dst = divmod(int(action) - tech.capture.L.A_MOVE, tech.capture.L.N_BOARD)
    if src == dst or not (0 <= src < n and 0 <= dst < n):
        raise ValueError("Expected a legal board move, excluding hand paging")
    order = list(range(n))
    order.insert(dst, order.pop(src))
    return order


def menus(board, legal, original):
    codes = [original] + [int(a) for a in legal if a != original]
    orders = [insert_order(len(board), a) for a in codes]
    return codes, orders


def choose(encoding, board, legal, original, model):
    codes, orders = menus(board, legal, original)
    units = encoding.units(board)
    if model is None:
        value = units[np.array(orders), 0] @ np.linspace(1., -1., len(board))
    else:
        value = encoding.features(units, orders) @ model
    # A numerical tie preserves the actual parent move, then native action order.
    return codes[int(np.flatnonzero(value >= value.max() - 1e-9)[0])]


def combats(engine, template, own, other, orders, turn, key, trials):
    game = c.orjson.loads(template)
    game.update(seed=int(key), turn=turn, phase="Recruit")
    game["rng"] = {"s": [mix.dev.exam.fnd.keyed("formation-combat", int(key), i) for i in range(4)]}
    inject(game, 0, own)
    inject(game, 1, other)
    board = game["players"][0]["board"]
    outcomes = []
    for order in orders:
        game["players"][0]["board"] = [board[j] for j in order]
        sim = engine.Game.from_json(c.orjson.dumps(game).decode())
        result = c.orjson.loads(sim.debug(c.orjson.dumps(dict(cmd="combat_preview", a=0, b=1,
                                                              n=trials, details=True)).decode()))
        r = result["trials"]
        if len(r) != trials:
            raise ValueError("Incomplete formation combats")
        outcomes.append([-1 if x["truncated"] else x["winner"] for x in r])
    result = np.asarray(outcomes)
    if not np.isin(result, [-1, 0, 1, 2]).all():
        raise ValueError("Unknown combat outcome")
    kept = result[:, (result >= 0).all(0)]
    return ((kept == 0) + .5 * (kept == 2)).sum(1), kept.shape[1]


def pools(bank, raw, split):
    order = mix.fields(bank, raw)[0][0][1]
    return {part: {t: [(s, b) for s, b in zip(order[t], rows, strict=True) if split.get(s) == part]
                   for t, rows in bank.items()} for part in ("fit", "held")}


def block(engine, template, pool, coding, key):
    rng = np.random.default_rng(key)
    rows = []
    for lane in range(32):
        t = 6 + (lane + key // 1000) % 8
        own_options = [(s, b) for s, b in pool[t] if len(b["board"]) >= 3]
        source, own = own_options[rng.integers(len(own_options))]
        others = [(s, b) for s, b in pool[t] if s != source and b["board"]]
        n = len(own["board"])
        orders = [list(range(n))]
        for _ in range(8):
            order = rng.permutation(n).tolist()
            if order not in orders:
                orders.append(order)
        x = coding.features(coding.units(own["board"]), orders)
        scores, kept, fights = np.zeros(len(orders)), 0, []
        for _ in range(3):
            origin, other = others[rng.integers(len(others))]
            future = int(rng.integers(2**62))
            values, common = combats(engine, template, own, other, orders, t, future, 6)
            scores += values
            kept += common
            fights.append([origin, future, common])
        rows.append(dict(source=source, turn=t, orders=orders, cards=[m["card"] for m in own["board"]],
                         x=x.tolist(), outcomes=scores.tolist(), kept=kept, opponents=fights))
    return rows


def fit(rows):
    from collections import Counter
    rows = [r for r in rows if r["kept"] and len(r["orders"]) > 1]
    counts = Counter(r["source"] for r in rows)
    design, targets = [], []
    for r in rows:
        x = np.asarray(r["x"])
        y = np.asarray(r["outcomes"]) / r["kept"]
        weight = 1 / np.sqrt(len(x) * counts[r["source"]])
        design.append(weight * (x - x.mean(0)))
        targets.append(weight * (y - y.mean()))
    x, y = np.concatenate(design), np.concatenate(targets)
    scale = np.maximum(.03, np.sqrt((x**2).sum(0) / len(counts)))
    z = x / scale
    w = np.linalg.solve(z.T @ z + .15 * len(counts) * np.eye(z.shape[1]), z.T @ y) / scale
    return dict(weights=w.tolist(), fit_sources=len(counts), fit_roots=len(rows),
                physical_combats=sum(len(r["orders"]) * 18 for r in rows))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with mix.research.run_lock(OUT):
        engine, bank, catalog, _, ref = study.train.field.inputs()
        raw = mix.read(c.direct.pilot.DATA / "banks/train.json")
        split = mix.read(mix.research.OUT / "sale-combat-v1/protocol.json")["original_training_only_source_split"]
        fit_pool = pools(bank, raw, split)["fit"]
        code = Formation(catalog)
        template = c.orjson.dumps(c.orjson.loads(mix.dev.exam.fnd.env_at(engine, 1, 677_001_021).save(0))["game"])
        study.store.freeze(OUT / "protocol.json", dict(code=study.train.sha(Path(__file__)),
            native=engine.build_info()["source_hash"], bank=ref["replay_banks"]["warmstart"], split=split,
            seeds=KEYS, blocks=BLOCKS, roots_per_block=32, total_training_models=2,
            fit="Round 6..13 source-projected own boards, at least three units, matched against three independently drawn same-turn other sources within the same 102 original fitting sources. Original order plus up to eight random unique orders. Six common native combat streams per opposing roster. Preserve players' source-projected public boards and counters, including the same minion identities across permutations. Fit within-board centered native win + half tie, equal weight by original own source. Frozen public attribute and printed keyword interactions with slot. No current opponent or simulator rollout at deployment.",
            transfer="One simple legal choice when the recruit policy already requested its sixth actual rearrangement on a turn after a positive-fee upgrade. Keep action family and the existing six-move filter. Compare learned insertion, highest-attack-first insertion and original move. No change on shop, investment, free upgrade or hand paging decisions.",
            development="First test local combat on one prescheduled turn (7/9/11) per lobby in 256 recovered fitting-block native action tapes, always retain the denominator. Fight separate held-27-source opponents. Require at least 48 native opportunities, both fits >0.005 combat points vs original choice, positive vs original in >0 changed opportunities and no worse than simple attack ordering by over .005. Only then collect regular normal-start rank evidence. Conditional combat gains do not establish raw rank or better investment timing."))
        for seed, key in KEYS.items():
            folder = OUT / str(seed)
            for i in range(BLOCKS):
                if (mix.research.RUN / "pause.requested").exists():
                    return
                path = folder / f"fit-{i:03d}.json.gz"
                if not path.exists():
                    rows = block(engine, template, fit_pool, code, key + 1000*i)
                    c.gzip_write(path, rows)
            if not (folder / "model.json").exists():
                rows = sum((c.read_gz(p) for p in sorted(folder.glob("fit-*.json.gz"))), [])
                model = fit(rows)
                model["attempted_combats"] = sum(len(r["orders"]) * 18 for r in rows)
                study.store.freeze(folder / "model.json", model)
                print(seed, model["fit_roots"], model["attempted_combats"], flush=True)
        study.store.freeze(OUT / "completed.json", dict(seeds=KEYS, roots_per_fit=32*BLOCKS))


if __name__ == "__main__":
    main()
