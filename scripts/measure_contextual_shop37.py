"""Measure opposing buy preferences for identical visible item pairs in different native openings."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from train_public_warband_strength37 import BASE, digest, freeze


DATA = BASE / "goal-conditioned-recruit-v1"
OUT = BASE / "contextual-shop-policy-v1"
BLOCKS = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
SEEDS = (19001, 29003)


def summarize(votes):
    repeated = [rows for rows in votes.values() if len(rows) >= 2]
    divided = [rows for rows in repeated if len(set(rows.values())) == 2]
    return dict(repeated_pairs=len(repeated), repeated_pair_origin_votes=sum(map(len, repeated)),
                reversed_pairs=len(divided), origin_count_in_reversals=len({root for rows in divided for root in rows}),
                minimum_mistakes_for_static_order=sum(min(Counter(rows.values()).values()) for rows in divided))


def measure(s, layout):
    shop_start = layout["GLOBAL_F"] + layout["N_QUESTS"] * layout["QUEST_F"] + layout["PENDING_KINDS"]
    shop_start += 7 * layout["MINION_F"] + 10 * layout["ITEM_F"]
    width = layout["ITEM_F"]
    votes = defaultdict(dict)
    slot_votes = defaultdict(dict)
    den = Counter()
    inputs = {}
    for block in BLOCKS:
        meta = json.loads((DATA / str(s) / f"block-{block:03d}.json").read_bytes())
        file = Path(meta["arrays"])
        if digest(file) != meta["sha256"]:
            raise ValueError("Changed training archive")
        inputs[block] = meta["sha256"]
        with np.load(file, allow_pickle=False) as z:
            f = z["f"][:, shop_start:shop_start + 8 * width].reshape(-1, 8, width)
            ids, scores, tags, side = z["ids"][:, 17:25], z["reference"], z["tag"], z["side"]
        roots = set()
        for j in np.flatnonzero(side == 0):
            lane, turn, step = map(int, tags[j])
            root = (block, lane)
            roots.add(root)
            den["multilegal_decisions"] += 1
            logits = scores[j].astype(np.float64)
            buy = logits[8:16]
            legal = np.flatnonzero(np.isfinite(buy))
            if len(legal) < 2:
                continue
            mass = np.exp(logits - logits.max())
            if mass[8:16].sum() < .2 * mass.sum():
                continue
            den["supported_buy_menus"] += 1
            first, second = legal[np.argsort(-buy[legal], kind="stable")[:2]]
            if buy[first] - buy[second] < np.log(1.5) or ids[j, first] == ids[j, second]:
                continue
            if min(ids[j, [first, second]]) <= 0 or min(f[j, [first, second], 0]) <= 0:
                raise ValueError("Legal buy missing visible entity")
            def signature(slot):
                return (int(ids[j, slot]), f[j, slot].tobytes())
            a, b = signature(first), signature(second)
            preference = a < b
            key = (a, b) if preference else (b, a)
            positions = (first, second) if preference else (second, first)
            votes[key].setdefault(root, preference)
            slot_votes[key + positions].setdefault(root, preference)
            den["decisive_top_two"] += 1
        if len(roots) != 32:
            raise ValueError("Missing native origins")
    return dict(origins=len(BLOCKS)*32, denominators=dict(den), blocks=inputs,
                exact_items=summarize(votes), exact_items_and_slots=summarize(slot_votes))


def main():
    import sys
    sys.path.insert(0, str(Path.home() / ".local/share/heartstone-37.2/.venv/Lib/site-packages"))
    import taverngym as engine
    if engine.build_info()["source_hash"] != "6c2afe6701810e7c":
        raise ValueError("Unexpected native build")
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"support-protocol.json", dict(driver=digest(Path(__file__)), source=digest(DATA/"data-protocol.json"),
        actor_files={f:digest(Path(__file__).with_name(f)) for f in ("train_goal_recruit37.py","distill_compact_recruit37.py")},
        seeds=SEEDS, blocks=BLOCKS, method="Existing fitting blocks only, original sibling zero. Ordinary archived T4..14 multilegal decision, at least two buys, buy family probability >=.20. Take top two legal buys with different card identity and teacher odds at least 1.5:1. Match exact full visible float item arrays and card identity, and separately both original shop slots. Keep earliest vote per pair and independent native origin. Count repeated exact pairs where both preferences occurred, distinct origins and irreducible static-order errors on the retained votes. Baseline compact buy logits are additive in item and common context, so preference for two unchanged items cannot reverse. Observed disagreement concerns the sampled economic teacher score and does not establish which choice earns more.",
        admission="Consider end-to-end terminal learning of context-dependent entity ordering if both seeds have at least 32 origins exposed to reversals including exact slots, and at least 20 contradictory pair votes even for their per-pair optimal static order with matching slots."))
    results = {s:measure(s, dict(engine.layout())) for s in SEEDS}
    eligible = all(v["exact_items_and_slots"]["origin_count_in_reversals"] >= 32 and
                   v["exact_items_and_slots"]["minimum_mistakes_for_static_order"] >= 20 for v in results.values())
    freeze(OUT/"support.json", dict(by_seed=results, eligible=eligible, new_games=0))


if __name__ == "__main__":
    main()
