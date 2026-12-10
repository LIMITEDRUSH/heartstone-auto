"""Label fresh native-game decisions by paired terminal-placement counterfactuals."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import random
import time

import numpy as np
import orjson
import taverngym


SPLITS = {"train": (81_000_000, 3072, 24), "val": (82_000_000, 320, 48),
          "test": (83_000_000, 320, 48)}
KINDS = ("early", "late", "discover")
CACHE = Path.home() / ".local/share/heartstone-stage-a/runs/long-term-r24"
BLOCK = 8


def capture(g, p, kind, actions):
    features, cards = g.observe(p)
    return (kind, p, g.turn, actions, features, cards, g.legal_mask(p), g.state_json())


def sample(seed):
    rng = random.Random(seed)
    g = taverngym.Game(seed, '{"turn_action_caps":[50]}')
    g.set_record_log(False)
    targets = [rng.randint(4, 7), rng.randint(8, 11)]
    discover_start = rng.randint(4, 10)
    scenes = {}
    while not g.is_over() and len(scenes) < 3 and g.turn <= 15:
        for p in range(8):
            if not g.needs_action(p):
                continue
            turn = g.turn
            kind = int(turn >= 8)
            eligible = turn >= targets[kind] and kind not in scenes
            inspect_choice = 2 not in scenes and turn >= discover_start and (p + seed + turn) % 3 == 0
            if eligible or inspect_choice:
                opening = True
                while g.needs_action(p):
                    legal = np.frombuffer(g.legal_mask(p), dtype=np.uint8)
                    choices = np.flatnonzero(legal[30:46]) + 30
                    if len(choices) >= 2 and inspect_choice and 2 not in scenes:
                        if orjson.loads(g.view(p))["me"]["pending"]["kind"] == "discover":
                            scenes[2] = capture(g, p, 2, choices.tolist())
                    if not len(choices):
                        if eligible and opening and legal[0] and legal[1] and legal[3]:
                            shop = orjson.loads(g.view(p))["me"]["shop"]
                            buy = [8+i for i, c in enumerate(shop) if legal[8+i] and c and c.get("atk") is not None
                                   and c.get("hp", 0) > 0]
                            if buy:
                                # Alternate random minions and the largest visible body.
                                pick = (rng.choice(buy) if rng.randrange(2) else
                                        max(buy, key=lambda a: shop[a-8]["atk"] + shop[a-8]["hp"]))
                                scenes[kind] = capture(g, p, kind, [0, 1, 3, pick])
                        opening = False
                    if (not inspect_choice or 2 in scenes) and not opening:
                        break
                    g.step(p, g.bot_action(p))
            if g.needs_action(p):
                g.bot_play(p)
    return scenes


def finish(g, seat):
    while not g.is_over():
        for p in range(8):
            if g.needs_action(p):
                g.bot_play(p)
        place = g.placements()[seat]
        if place:
            return place
    return g.placements()[seat]


def label(seed, scene, repeats):
    kind, seat, turn, actions, features, cards, mask, state = scene
    st = orjson.loads(state)
    rng = random.Random((seed << 8) + kind + 1)
    outcomes = np.zeros((16, repeats), dtype=np.uint8)
    for j in range(repeats):
        st["rng"]["s"] = [rng.getrandbits(64) for _ in range(4)]
        st["seed"] = rng.getrandbits(63)
        parent = taverngym.Game.from_json(orjson.dumps(st).decode())
        for i, a in enumerate(actions):
            branch = parent.copy()
            branch.step(seat, a)
            place = finish(branch, seat)
            if not 1 <= place <= 8:
                raise RuntimeError((seed, seat, turn, a, place))
            outcomes[i, j] = place
    return dict(seed=seed, seat=seat, turn=turn, kind=kind, mask=np.frombuffer(mask, np.uint8),
                features=np.frombuffer(features, "<f4"), cards=np.frombuffer(cards, "<i4"),
                actions=np.pad(np.array(actions, np.int16), (0, 16-len(actions)), constant_values=-1),
                outcomes=outcomes)


def block(dest, start, size, repeats):
    rows = [label(seed, scene, repeats) for seed in range(start, start + size)
            for scene in sample(seed).values()]
    if not rows:
        raise RuntimeError(f"No eligible decisions at {start}")
    with dest.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    dest.with_suffix(".tmp").replace(dest)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    tic = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = []
        for split, (start, size, repeats) in SPLITS.items():
            folder = args.cache / split
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(0, size, BLOCK):
                dest = folder / f"{start+i}.npz"
                if not dest.exists():
                    jobs.append(pool.submit(block, dest, start+i, min(BLOCK, size-i), repeats))
        for j, future in enumerate(as_completed(jobs), 1):
            future.result()
            if j == 1 or j % 10 == 0 or j == len(jobs):
                print(f"Completed {j}/{len(jobs)} shards after {time.perf_counter()-tic:.1f}s", flush=True)


if __name__ == "__main__":
    main()
