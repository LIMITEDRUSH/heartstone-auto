"""Compare two release binaries differing only in Master Thief's Timewarp offer bit.

Run using the Stage A Python (Torch is imported by the replay adapter; GPU unused).
Pass the directory printed by build_cold_start_control.py.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import orjson

from build_cold_start_control import RUNTIME, STAGE, TABLE


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/diagnosis-37.2/cold-start"
BANK = ROOT / "results/diagnosis-37.2/opponents/train.json"
RULES = {"turn_action_caps": [50], "timewarp_enabled": True}
SEED = 142_870_000
N_GAMES = 32
NATIVE = "6c2afe6701810e7c"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(obj):
    return orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)


def add(h, data):
    h.update(len(data).to_bytes(8, "little"))
    h.update(data)


def positive(t, catalog):
    by_id = {c["id"]: c["cid"] for c in catalog}
    keys = {c["cid"]: c["id"] for c in catalog}
    matches = []
    menu_hash = hashlib.sha256()
    for seed in range(901080, 901112):
        env = t.BatchEnv(1, seed=seed, controlled=list(range(8)), config=RULES, threads=1)
        snap = orjson.loads(env.save(0))
        for p in snap["game"]["players"]:
            p["previous_warband"] = [[by_id["BG29_864t"], 32, 48, 0]]
            p["pending"][0]["HeroSelect"]["options"][0] = by_id["BG37_HERO_301"]
        env.load(0, canonical(snap).decode())
        mask = env.observe()["action_mask"]
        env.step([int(np.flatnonzero(row)[0]) for row in mask])
        g = orjson.loads(env.save(0))["game"]
        for p in g["players"]:
            menu = p["pending"][-1]["Timewarp"]
            assert menu["major"] and g["turn"] == 1
            ids = [keys[next(iter(item.values()))["card"]] for item, cost in menu["options"]]
            add(menu_hash, canonical(ids))
            if "BG34_Treasure_902" in ids:
                matches.append([seed, p["id"]])
    return dict(menus=32 * 8, offered_in=matches, menu_sha256=menu_hash.hexdigest())


def run_arm(t, arm, bank):
    from optimize_recorded_boards import RecordedSeats

    seats = (2, 4, 6) if arm == "mixed" else ()
    ctrl = (0,) + seats
    env = t.BatchEnv(N_GAMES, seed=SEED, controlled=ctrl, config=RULES, threads=2)
    replay = RecordedSeats(env, seats, bank, SEED) if seats else None
    placement = np.zeros(N_GAMES, dtype=int)
    trace = [hashlib.sha256() for _ in range(N_GAMES)]
    turns = np.zeros(N_GAMES, dtype=int)
    states = 0
    menus = set()
    for frame in range(4000):
        active = np.repeat(placement == 0, len(ctrl))
        games = np.flatnonzero(placement == 0).tolist()
        o = env.observe()
        changed = replay and replay.prepare(o, active)
        if changed:
            o = env.observe()
        acts = np.zeros(env.n_slots, dtype=np.int64)
        for g in games:
            h = trace[g]
            snap = orjson.loads(env.save(g))
            game = snap["game"]
            assert snap["index"] == env.episode_index(g) == 0
            assert len(game["players"]) == 8 and all(not p["previous_warband"] for p in game["players"])
            assert game["cfg"]["timewarp_enabled"]
            states += 1
            turns[g] = max(turns[g], game["turn"])
            for p in game["players"]:
                if any("Timewarp" in item for item in p["pending"]):
                    menus.add((g, p["id"], game["turn"]))
            # Covers RNG, shops, pending menus, hands, hidden counters and all eight boards.
            add(h, canonical(snap))
            slots = slice(g * len(ctrl), (g + 1) * len(ctrl))
            for key in ("features", "cards", "action_mask", "ready"):
                add(h, o[key][slots].tobytes())
            if o["ready"][slots.start]:
                acts[slots.start] = env.game(g).bot_action(0)
        if replay:
            idx = np.flatnonzero(o["ready"] & active & replay.mask)
            acts[idx] = replay.actions(o, idx)
        rewards, done, info = env.step(acts)
        assert not info["rejected"][active].any()
        for g in games:
            slots = slice(g * len(ctrl), (g + 1) * len(ctrl))
            for arr in (acts, rewards, done, info["placement"], info["rejected"]):
                add(trace[g], arr[slots].tobytes())
            if done[slots.start]:
                placement[g] = info["placement"][slots.start]
                assert 1 <= placement[g] <= 8
        if placement.all():
            break
    if not placement.all() or turns.max() < 9 or not any(t == 9 for _, _, t in menus):
        raise ValueError("Incomplete/full-rule Major coverage")
    return dict(games=N_GAMES, batch_seed=SEED, active_state_checks=states, frames=frame+1,
                placements=placement.tolist(), last_observed_turn=turns.tolist(),
                observed_timewarp_seat_turns=len(menus), replay_seats=list(seats),
                injections=sum(map(len, replay.given.values())) if replay else 0,
                per_game_trajectory_sha256=[h.hexdigest() for h in trace])


def worker(site, source, output):
    sys.path.insert(0, str(site))
    import taverngym as t
    from evaluate_season15_transfer import recorded_exam
    from train_mixed_opponents import middle_boards

    assert t.build_is_current(source) and t.game_version() == "37.2.0.258741"
    assert Path(t.build_info()["file"]).is_relative_to(site)
    cat = orjson.loads(t.catalog_json())
    bank, info = recorded_exam(BANK, cat)
    assert not info["rejected"]
    def native_config(cfg):
        env = t.BatchEnv(1, seed=SEED, controlled=[0], config=cfg, threads=1)
        return orjson.loads(env.save(0))["game"]["cfg"]
    base = native_config(None)
    historic = native_config({"turn_action_caps": [50]})
    fixed = native_config(RULES)
    assert base["timewarp_enabled"] and not historic["timewarp_enabled"]
    assert {**base, "turn_action_caps": [50]} == fixed
    assert {**historic, "timewarp_enabled": True} == fixed
    out = dict(native=t.build_info()["source_hash"], table_sha256=digest(source / TABLE),
               positive=positive(t, cat), config_sha256=hashlib.sha256(canonical(fixed)).hexdigest(),
               arms={arm: run_arm(t, arm, middle_boards(bank)) for arm in ("script", "mixed")})
    output.write_bytes(canonical(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("counterfactual_root", type=Path)
    ap.add_argument("--worker", nargs=3, type=Path, metavar=("SITE", "SOURCE", "OUTPUT"))
    args = ap.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    alt = args.counterfactual_root.resolve()
    outputs = []
    with tempfile.TemporaryDirectory() as tmp:
        for site, source in [(RUNTIME / ".venv/Lib/site-packages", RUNTIME / "alternative"),
                             (alt / "site", alt / "source")]:
            tmpout = Path(tmp) / "result.json"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), str(alt), "--worker",
                            str(site), str(source), str(tmpout)], check=True)
            outputs.append(orjson.loads(tmpout.read_bytes()))
    enabled, disabled = outputs
    assert enabled["native"] == NATIVE and disabled["native"] != NATIVE
    assert enabled["arms"] == disabled["arms"] and enabled["config_sha256"] == disabled["config_sha256"]
    assert enabled["positive"]["offered_in"] and not disabled["positive"]["offered_in"]
    assert enabled["arms"]["mixed"]["injections"] > 0
    gate = json.loads((ROOT / "results/patch-37.2/dec02-training-gate.json").read_bytes())
    assert gate["native_hash"] == NATIVE and gate["acceptance"]["training_gate"] == "HOLD"
    assert gate["acceptance"]["unresolved_offer_ids"] == ["BG34_Treasure_902"]
    report = dict(status="PASS", native_hash=NATIVE, alternative_native_hash=disabled["native"],
                  restriction="fresh_batch_episode_zero_all_eight_empty", full_training_gate="HOLD",
                  client_version="37.2.0.258741", rules=RULES,
                  realized_rules_sha256=enabled["config_sha256"],
                  table_sha256={k:v["table_sha256"] for k,v in zip(("on","off"),outputs)},
                  train_bank_sha256=digest(BANK), arms=enabled["arms"],
                  positive_control={k:v["positive"] for k,v in zip(("on","off"),outputs)},
                  comparison="Exact SHA-256 equality for each paired seat-zero trajectory through native placement. Each step includes all eight players' complete serialized states and RNG, model observations, legal actions, rewards, terminal flags, placements and rejected flags. Uses CPU scripted seat zero in both arms.",
                  structural_basis="Default previous_warband is empty. Only inherit_warbands writes it, at reset. Both conditional Timewarp cards are rejected before weighted candidate draws. The other direct Timewarp-pool consumer only accepts Minor cards. The synthetic positive control supplies a nonempty prior and checks 256 Major offers via the Eternus turn-one game entry point.",
                  legacy_assay="Passing only turn_action_caps:[50] deserializes timewarp_enabled=false. Native default is true. Explicit true restores the entire default resolved config except for the action cap.",
                  practice="Use only first episodes of newly constructed batches. Retain every lane through seat-zero terminal reward; never condition inclusion on duration, death, hero, menu or policy outcome.",
                  code_sha256={f:digest(ROOT / "scripts" / f) for f in
                               ("verify_cold_start.py", "build_cold_start_control.py", "optimize_recorded_boards.py")},
                  reproduction="Run scripts/build_cold_start_control.py and pass its printed path to scripts/verify_cold_start.py with the Stage A Python.")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "parity.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT / "parity.json")
    print(OUT / "parity.json")


if __name__ == "__main__":
    main()
