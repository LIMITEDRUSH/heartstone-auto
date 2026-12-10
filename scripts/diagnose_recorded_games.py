"""Instrument the 37.2 transfer evaluation. Run with the stage-A Python interpreter."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import orjson
import torch

import evaluate_season15_transfer as transfer
from train_stage_a import write_json


EXAM = transfer.ROOT / "results/patch-37.2/transfer/exam-boards.json"
DEFAULT_OUT = transfer.ROOT / "results/diagnosis-37.2"
FROZEN_HASH = "6c2afe6701810e7c"
# Examples with recurring printed stat growth across several tribes and both tiers.
# Fixed before the diagnostic runs. Each requires a different board or trigger.
GROWTH_IDS = ("BG25_032", "BG27_005", "BG32_235", "BG37_050",
              "BG26_810", "BG34_500", "BG37_039")
EVENTS = ("shown", "buyable", "bought", "played")


def growth_catalog(catalog, ids):
    by_id = {c["id"]: c for c in catalog}
    index, labels = {}, {}
    for card_id in ids:
        c = by_id[card_id]
        if not (c["implemented"] and c["in_pool"] and c["kind"] == "minion"):
            raise ValueError(f"Unavailable growth representative: {card_id}")
        labels[card_id] = {k: c[k] for k in ("name", "tier", "text", "races")}
        for form in (card_id, c["golden_id"]):
            if form:
                index[by_id[form]["cid"] + 1] = card_id
    return index, labels


def load_exam(path, catalog):
    bank, info = transfer.recorded_exam(path, catalog)
    raw = json.loads(path.read_bytes())
    # Keep the source hero for a read-only join by the injected entry index.
    # Never change the injection payload or the keyed draw.
    if not info["rejected"]:
        heroes = defaultdict(list)
        for row in raw["rows"]:
            heroes[row["turn"]].append(row["hero"])
        for turn, entries in bank.items():
            for entry, hero in zip(entries, heroes[turn], strict=True):
                entry["source_hero"] = hero
    return bank, info


def template():
    return {"placement": None, "last_turn": 0, "recruits_reached": [],
            "end_recruit": {}, "tier3_turn": None, "growth_events": {},
            "hero_matches": 0, "hero_comparisons": 0}


def observe_growth(record, turn, cards, mask, action, index, layout):
    # Inspect ordinary recruitment decisions at tier >= 3. Pending Discover and
    # Timewarp choices are different acquisition routes and lack Buy actions.
    shop = cards[slice(*layout.C["shop"])]
    events = record["growth_events"]
    for i, shop_id in enumerate(shop):
        name = index.get(shop_id)
        if name is None:
            continue
        tally = events.setdefault(name, {key: [] for key in EVENTS})
        for event, triggered in (("shown", True), ("buyable", mask[layout.A_BUY + i])):
            if triggered and (not tally[event] or tally[event][-1] != turn):
                tally[event].append(turn)
    name = None
    if layout.A_BUY <= action < layout.A_SELL:
        name = index.get(shop[action - layout.A_BUY])
        event = "bought"
    elif layout.A_PLAY <= action < layout.A_MAGNETIZE:
        hand = cards[slice(*layout.C["hand"])]
        name = index.get(hand[(action - layout.A_PLAY) // layout.N_POS])
        event = "played"
    if name is not None:
        events.setdefault(name, {key: [] for key in EVENTS})[event].append(turn)


def snapshot(record, state, game_id, turn, seats, hero_ids):
    player = state["players"][0]
    if turn != state["turn"] or turn in record["end_recruit"] or player["pending"]:
        raise ValueError("Unexpected timing for an end-recruitment action")
    record["end_recruit"][turn] = {
        "tier": player["tier"], "gold": player["gold"], "board_size": len(player["board"]),
        "total_atk_hp": sum(m["atk"] + m["hp"] for m in player["board"]),
    }
    if seats is None:
        return
    episode = seats.env.episode_index(game_id)
    library_turn = min(seats.turns, key=lambda n: (abs(n - turn), -n))
    entries = seats.bank[library_turn]
    controlled = seats.env.controlled
    for offset, seat in enumerate(controlled[1:], start=1):
        if seats.done.get(len(controlled) * game_id + offset) != (episode, turn):
            continue
        idx = seats.draw(game_id, episode, seat, turn, "board", len(entries))
        hero = entries[idx].get("source_hero")
        actual = hero_ids.get(state["players"][seat]["hero"])
        if hero and actual:
            record["hero_comparisons"] += 1
            record["hero_matches"] += int(actual == hero)


def effective_config(timewarp_enabled):
    from bgagent.rules import rules_config

    cfg = rules_config("full")
    if timewarp_enabled is not None:
        if not isinstance(timewarp_enabled, bool):
            raise TypeError("timewarp_enabled must be None or a boolean")
        cfg = {**cfg, "timewarp_enabled": timewarp_enabled}
    return cfg


@torch.inference_mode()
def evaluate_policy(model, bank, seed, games, *, kind="policy", growth_cards=None, timewarp_enabled=None,
                    recorded_seats=None):
    """Return one record per game. bank=None uses seven native scripted seats.

    A policy must already use the active 37.2 vocabulary, features and CUDA device.
    None reproduces the transfer evaluator's partial config (native timewarp off).
    True enables the season's scheduled visits. False passes an explicit off flag.
    """
    import taverngym
    from bgagent import layout
    from bgagent.evaluation import _choose
    from bgagent.filters import ActionFilter
    from optimize_recorded_boards import BATCH_SIZE, RecordedSeats

    if games < 1 or kind not in ("policy", "script", "random"):
        raise ValueError("Expected games >= 1 and a supported policy kind")
    catalog = json.loads(taverngym.catalog_json())
    hero_ids = {c["cid"]: c["id"] for c in catalog if c["kind"] == "hero"}
    growth, _ = growth_catalog(catalog, GROWTH_IDS if growth_cards is None else growth_cards)
    replay = tuple(range(1, 8)) if recorded_seats is None else tuple(recorded_seats)
    if bank is not None and (not replay or replay != tuple(sorted(set(replay))) or not set(replay) <= set(range(1, 8))):
        raise ValueError("Expected distinct, ascending opponent seats in 1..7")
    results = []
    for first in range(0, games, BATCH_SIZE):
        count, block_seed = min(BATCH_SIZE, games - first), seed + first
        controlled = (0, *replay) if bank is not None else (0,)
        k = len(controlled)
        env = taverngym.BatchEnv(count, seed=block_seed, controlled=controlled,
                                config=effective_config(timewarp_enabled), threads=6)
        manifest = orjson.loads(env.save(0))["game"]["cfg"]
        if manifest["timewarp_enabled"] is not bool(timewarp_enabled):
            raise ValueError("Effective native Timewarp flag differs from the requested mode")
        mine = np.arange(env.n_slots) % k == 0
        seats = RecordedSeats(env, replay, bank, block_seed) if bank is not None else None
        filt = ActionFilter.for_model(env.n_slots, model) if kind == "policy" else None
        rng = [np.random.default_rng(block_seed + i) for i in range(count)] if kind == "random" else None
        records = [template() for _ in range(count)]
        finished = np.zeros(count, dtype=bool)
        for _ in range(4000):
            active = np.repeat(~finished, k)
            obs = env.observe()
            if seats is not None and seats.prepare(obs, active):
                obs = env.observe()
            ready = obs["ready"] & active
            idx = np.flatnonzero(ready & mine)
            actions = np.zeros(env.n_slots, dtype=np.int64)
            if len(idx):
                features, cards = obs["features"][idx], obs["cards"][idx]
                legal = obs["action_mask"][idx]
                if kind == "policy":
                    mask = filt.apply(features, legal, idx)
                    actions[idx] = _choose(model, features, cards, mask, False, torch.device("cuda"), True, None)
                    filt.record(idx, actions[idx])
                elif kind == "script":
                    actions[idx] = [env.game(int(slot // k)).bot_action(0) for slot in idx]
                else:
                    actions[idx] = [rng[int(slot // k)].choice(np.flatnonzero(row))
                                    for slot, row in zip(idx, legal, strict=True)]
                for j, slot in enumerate(idx):
                    if features[j, 1] != 0:  # Hero selection
                        continue
                    game_id = int(slot // k)
                    rec = records[game_id]
                    turn = int(round(features[j, 0] * 20))
                    if turn != rec["last_turn"]:
                        rec["recruits_reached"].append(turn)
                        rec["last_turn"] = turn
                    if features[j, layout.F["pending"][0] + 8] == 1:
                        visits = rec.setdefault("timewarp_turns", [])
                        if not visits or visits[-1] != turn:
                            visits.append(turn)
                    act = actions[slot]
                    if int(round(features[j, 10] * 6)) >= 3:
                        if rec["tier3_turn"] is None:
                            rec["tier3_turn"] = turn
                        if legal[j, layout.A_END]:
                            observe_growth(rec, turn, cards[j], legal[j], act, growth, layout)
                    if act == layout.A_END:
                        state = orjson.loads(env.save(game_id))["game"]
                        snapshot(rec, state, game_id, turn, seats, hero_ids)
            if seats is not None:
                other = np.flatnonzero(ready & ~mine)
                actions[other] = seats.actions(obs, other)
            _, done, info = env.step(actions)
            for slot in np.flatnonzero(done & active & mine):
                game_id = int(slot // k)
                place = int(info["placement"][slot])
                if not 1 <= place <= 8 or records[game_id]["last_turn"] <= 0:
                    raise RuntimeError("Invalid terminal observation")
                finished[game_id] = True
                records[game_id]["placement"] = place
            if finished.all():
                break
        if not finished.all():
            raise RuntimeError("Evaluation exceeded driver limit")
        results.extend(records)
    return results


def summarize(records, growth_ids=GROWTH_IDS):
    from train_library_ppo import stats

    places = [r["placement"] for r in records]
    turns = {}
    for t in range(1, max(r["last_turn"] for r in records) + 1):
        snaps = [r["end_recruit"][t] for r in records if t in r["end_recruit"]]
        turns[t] = {
            "reached_recruit": sum(t in r["recruits_reached"] for r in records),
            "reached_next_recruit": sum(t + 1 in r["recruits_reached"] for r in records),
            "eliminated_by_end_of_turn": sum(r["placement"] != 1 and r["last_turn"] <= t for r in records),
            "end_action_n": len(snaps),
            "timewarp_observed_games": sum(t in r.get("timewarp_turns", ()) for r in records),
            "end_action_medians": {k: float(np.median([s[k] for s in snaps])) for k in snaps[0]} if snaps else {},
        }
    growth = {}
    for card_id in growth_ids:
        growth[card_id] = {event: sum(bool(r["growth_events"].get(card_id, {}).get(event)) for r in records)
                           for event in EVENTS}
    return {
        "placements": places, "placement_summary": stats(places),
        "place_counts": dict(sorted(Counter(places).items())), "turns": turns,
        "tier3_games": sum(r["tier3_turn"] is not None for r in records),
        "any_representative_games": {
            event: sum(any(v[event] for v in r["growth_events"].values()) for r in records)
            for event in EVENTS},
        "representative_games_by_card": growth,
        "hero_check": {k: sum(r[k] for r in records) for k in ("hero_matches", "hero_comparisons")},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies", nargs="+", choices=("G1", "A1", "script", "random"), default=["G1", "script", "random"])
    p.add_argument("--games", type=int, default=128)
    p.add_argument("--seed", type=int, default=99_100_000)
    p.add_argument("--enable-timewarp", action="store_true", help="Enable the 37.2 scheduled visits on turns 6 and 9")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.games < 1:
        p.error("--games must be positive")
    if args.out is None:
        args.out = DEFAULT_OUT / "cold-start/corrected-comparison" if args.enable_timewarp else DEFAULT_OUT
    if args.enable_timewarp and args.out.resolve() == DEFAULT_OUT.resolve():
        p.error("Write the seasonal comparison to a separate directory from the historical rerun")
    mode = True if args.enable_timewarp else None
    old = None
    if {"G1", "A1"}.intersection(args.policies):
        code = "import taverngym as t; assert t.game_version().startswith('36.6.3.'); print(t.catalog_json())"
        old = json.loads(subprocess.check_output([sys.executable, "-X", "utf8", "-c", code]))
    sys.path.insert(0, str(transfer.S15 / ".venv/Lib/site-packages"))
    import taverngym
    from optimize_recorded_boards import compare, sha

    build = taverngym.build_info()["source_hash"]
    if build != FROZEN_HASH or taverngym.game_version() != "37.2.0.258741":
        raise ValueError("The fixed transfer comparison requires the frozen 37.2 engine")
    catalog = json.loads(taverngym.catalog_json())
    bank, exam_info = load_exam(EXAM, catalog)
    mapping = transfer.card_mapping(old, catalog)[0] if old is not None else {}
    raw = json.loads(EXAM.read_bytes())
    raw_strength = defaultdict(list)
    for row in raw["rows"]:
        raw_strength[row["turn"]].append(sum(m["atk"] + m["hp"] for m in row["minions"]))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    requested = effective_config(mode)
    probe = taverngym.BatchEnv(1, seed=args.seed, controlled=tuple(range(8)), config=requested)
    probe.load(0, probe.save(0))
    native = orjson.loads(probe.save(0))["game"]["cfg"]
    if native["timewarp_enabled"] is not bool(mode):
        raise ValueError("Failed to round-trip the requested Timewarp rule")
    summary = {
        "native_hash": build, "build": taverngym.game_version(), "exam_sha256": sha(EXAM),
        "exam_info": exam_info, "games_per_policy": args.games, "seed_start": args.seed,
        "tested_seat": 0, "batch_size": 32, "growth_cards": growth_catalog(catalog, GROWTH_IDS)[1],
        "random_policy": "Uniform legal actions including pending choices, independent numpy default_rng(seed + game_index)",
        "model_inference": "torch.inference_mode, deterministic argmax, CUDA bfloat16 autocast, checkpoint action filter",
        "requested_rules": requested, "effective_native_rules": native,
        "bank_timing": raw["timing"], "bank_stats_by_turn": {
            t: {"n": len(v), "median_total_atk_hp": float(np.median(v))} for t, v in raw_strength.items()},
        "policies": {},
    }
    for name in args.policies:
        model, fingerprint = None, None
        if name in ("G1", "A1"):
            path = transfer.ROOT / "results" / {"G1": "stage-g", "A1": "stage-a"}[name] / "policy.pt"
            model = transfer.transfer(path, mapping).cuda()
            fingerprint = sha(path)
        records = evaluate_policy(model, bank, args.seed, args.games, kind="policy" if model is not None else name,
                                  timewarp_enabled=mode)
        report = summarize(records)
        report["source_sha256"] = fingerprint
        if model is not None and not args.enable_timewarp and (args.seed, args.games) == (99_100_000, 128):
            ref = EXAM.parent / "recorded" / f"{name}.json"
            frozen = json.loads(ref.read_bytes())
            if (fingerprint, build, summary["exam_sha256"], report["placements"]) != (
                    frozen["source_sha256"], frozen["native_hash"], frozen["exam"]["index_sha256"], frozen["placements"]):
                raise RuntimeError(f"{name} did not reproduce its frozen placement array")
            report["frozen_placements_equal"] = True
        payload = b"".join(orjson.dumps(dict(game=i, **r), option=orjson.OPT_NON_STR_KEYS) + b"\n"
                           for i, r in enumerate(records))
        (args.out / f"{name}.games.jsonl.gz").write_bytes(gzip.compress(payload, mtime=0))
        summary["policies"][name] = report
        print(name, report["placement_summary"], report["hero_check"], flush=True)
        write_json(args.out / "summary.json", summary)
    if {"G1", "script"} <= summary["policies"].keys():
        summary["G1_minus_script"] = compare(summary["policies"]["G1"]["placements"], summary["policies"]["script"]["placements"])
    if args.enable_timewarp and (args.seed, args.games) == (99_100_000, 128):
        previous = json.loads((DEFAULT_OUT / "summary.json").read_bytes())
        if (previous["native_hash"], previous["exam_sha256"], previous["seed_start"], previous["games_per_policy"]) != (
                build, summary["exam_sha256"], args.seed, args.games):
            raise ValueError("Historical comparison has incompatible provenance")
        for name, report in summary["policies"].items():
            if name in previous["policies"]:
                baseline = previous["policies"][name]["placements"]
            else:
                frozen = json.loads((EXAM.parent / "recorded" / f"{name}.json").read_bytes())
                if (frozen["native_hash"], frozen["exam"]["index_sha256"], frozen["games"], frozen["seed"],
                    frozen["source_sha256"]) != (build, summary["exam_sha256"], args.games, args.seed, report["source_sha256"]):
                    raise ValueError("Frozen comparison has incompatible provenance")
                baseline = frozen["placements"]
            report["seasonal_minus_historical"] = compare(report["placements"], baseline)
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
