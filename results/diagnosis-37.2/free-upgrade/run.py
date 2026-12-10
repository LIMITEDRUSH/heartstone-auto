"""Evaluate a single free tier-2 intervention on frozen 37.2 mixed-1M weights."""
from collections import Counter
import gzip
from hashlib import sha256
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RUNTIME = Path.home() / ".local/share/heartstone-37.2"
RUN = RUNTIME / "runs/cold-matched-v1"
sys.path[:0] = [str(ROOT / "scripts"), str(RUNTIME / ".venv/Lib/site-packages")]

import numpy as np
import orjson
import taverngym
import torch
from bgagent import layout as L
from bgagent.evaluation import _choose
from bgagent.filters import ActionFilter
from bgagent.model import TavernNet
from bgagent.policy import model_config_from
from diagnose_recorded_games import load_exam
from evaluate_mixed_opponents import interval
from evaluate_season15_transfer import season15_rules
from optimize_recorded_boards import BATCH_SIZE, RecordedSeats, compare, sha
from train_stage_a import write_json

SEED, GAMES = 155_000_000, 128
CONTROLLED = (0, 4)
BANK = ROOT / "results/diagnosis-37.2/opponents/validation.json"
RULES = season15_rules()
CAT = {c["cid"] + 1: c for c in orjson.loads(taverngym.catalog_json())}
# Native obs.rs global slots for tavern tier / 6 and the actual upgrade price / 10.
F_TIER, F_UPGRADE_PRICE = 10, 11
TURNS = (7, 8, 9)


def audit_offer(game_snapshot, turn, original):
    state = orjson.loads(game_snapshot)["game"]
    player = state["players"][0]
    if state["phase"] != "Recruit" or state["turn"] != turn or player["pending"] or player["tier"] != 1:
        raise ValueError("Expected an ordinary tier-1 recruitment decision")
    game = taverngym.Game.from_json(orjson.dumps(state).decode())
    native_view = orjson.loads(game.view(0))["me"]
    if native_view["upgrade_price"] != 0:
        raise ValueError("The effective native upgrade price is not zero")
    game.step(0, L.A_UPGRADE)
    after = orjson.loads(game.state_json())["players"][0]
    if after["tier"] != 2:
        raise ValueError("The intervention must advance exactly one tavern tier")
    return dict(turn=turn, original_action=original, quoted_price=native_view["upgrade_price"],
                gold_before=player["gold"], gold_after=after["gold"],
                observed_net_gold_spent=player["gold"] - after["gold"],
                state_sha256=sha256(game_snapshot.encode()).hexdigest(),
                actions_used_before=player["actions_this_turn"])


def end_board(game, turn):
    # Apply seat 0's exact END to a copy before the live batch steps the other seat.
    # Native last_board captures end-of-turn effects and temporary combat stats.
    game.step(0, L.A_END)
    p = orjson.loads(game.state_json())["players"][0]
    return dict(turn=turn, tier=p["tier"], board_size=len(p["last_board"]),
                total_atk_hp=sum(m["atk"] + m["hp"] for m in p["last_board"]))


def observe_tier2_event(rec, action, cards, turn):
    if L.A_BUY <= action < L.A_SELL:
        kind, card = "buy", cards[L.C["shop"][0] + action - L.A_BUY]
    elif L.A_PLAY <= action < L.A_MAGNETIZE:
        kind, card = "play", cards[L.C["hand"][0] + (action - L.A_PLAY) // L.N_POS]
    elif L.A_MAGNETIZE <= action < L.A_MOVE:
        kind, card = "magnetize", cards[L.C["hand"][0] + (action - L.A_MAGNETIZE) // L.N_BOARD]
    else:
        return
    data = CAT.get(int(card))
    if data and data["tier"] == 2 and data["kind"] == "minion":
        rec["tier2_events"].append(dict(turn=turn, kind=kind, card=data["id"]))


@torch.inference_mode()
def evaluate(model, bank, intervene):
    rows = []
    for first in range(0, GAMES, BATCH_SIZE):
        count, seed = min(BATCH_SIZE, GAMES - first), SEED + first
        env = taverngym.BatchEnv(count, seed=seed, controlled=CONTROLLED, config=RULES, threads=1)
        seats = RecordedSeats(env, (4,), bank, seed)
        filt = ActionFilter.for_model(env.n_slots, model)
        finished = np.zeros(count, dtype=bool)
        block = []
        for game in range(count):
            state = orjson.loads(env.save(game))
            native, players = state["game"], state["game"]["players"]
            if (state["index"] != 0 or len(players) != 8 or any(p["previous_warband"] for p in players)
                    or native["cfg"]["timewarp_enabled"] is not True or native["cfg"]["turn_action_caps"] != [50]):
                raise ValueError("Lobby does not match the episode-zero 37.2 protocol")
            block.append(dict(game=first + game, batch_seed=seed, native_seed=native["seed"], last_turn=0,
                              boards={}, opportunity=None, tier2_events=[], voluntary_upgrades=[]))
        for _ in range(4000):
            if any(env.episode_index(int(i)) != 0 for i in np.flatnonzero(~finished)):
                raise ValueError("A restarted lobby entered the sample")
            active = np.repeat(~finished, len(CONTROLLED))
            obs = env.observe()
            if seats.prepare(obs, active):
                obs = env.observe()
            ready = obs["ready"] & active
            idx = np.flatnonzero(ready & ~seats.mask)
            actions = np.zeros(env.n_slots, dtype=np.int64)
            if len(idx):
                features, cards, legal = obs["features"][idx], obs["cards"][idx], obs["action_mask"][idx]
                mask = filt.apply(features, legal, idx)
                actions[idx] = _choose(model, features, cards, mask, False, torch.device("cpu"), False, None)
                for j, slot in enumerate(idx):
                    f = features[j]
                    if f[1] != 0:
                        continue
                    game = int(slot) // len(CONTROLLED)
                    turn, action = int(round(f[0] * 20)), int(actions[slot])
                    rec = block[game]
                    rec["last_turn"] = turn
                    if rec["opportunity"] is not None and "next_frozen_action" not in rec["opportunity"]:
                        rec["opportunity"]["next_frozen_action"] = dict(turn=turn, action=action)
                    if (rec["opportunity"] is None and legal[j, L.A_UPGRADE] and action != L.A_UPGRADE
                            and round(f[F_TIER] * 6) == 1 and f[F_UPGRADE_PRICE] == 0):
                        offer = audit_offer(env.save(game), turn, action)
                        rec["opportunity"] = dict(offer, applied=intervene)
                        if intervene:
                            actions[slot] = L.A_UPGRADE
                            continue
                    if action == L.A_UPGRADE:
                        rec["voluntary_upgrades"].append(dict(turn=turn, tier_before=round(f[F_TIER] * 6),
                                                              effective_price=round(f[F_UPGRADE_PRICE] * 10)))
                    if turn <= max(TURNS):
                        observe_tier2_event(rec, action, cards[j], turn)
                    if action == L.A_END and turn in TURNS:
                        if turn in rec["boards"]:
                            raise ValueError("Multiple end actions for the same learner turn")
                        rec["boards"][turn] = end_board(env.game(game), turn)
                filt.record(idx, actions[idx])
            other = np.flatnonzero(ready & seats.mask)
            actions[other] = seats.actions(obs, other)
            _, done, info = env.step(actions)
            if np.any(info["rejected"] & active & ~seats.mask):
                raise ValueError("A learner action was rejected by the native engine")
            for slot in np.flatnonzero(done & active & ~seats.mask):
                game = int(slot) // len(CONTROLLED)
                place = int(info["placement"][slot])
                if not 1 <= place <= 8 or block[game]["last_turn"] < 1:
                    raise ValueError("Invalid terminal observation")
                finished[game] = True
                block[game]["placement"] = place
            if finished.all():
                break
        if not finished.all():
            raise ValueError("Evaluation exceeded driver limit")
        rows.extend(block)
        print("intervention" if intervene else "control", len(rows), flush=True)
    return rows


def arm_summary(rows):
    places = np.asarray([r["placement"] for r in rows])
    turns = {}
    for t in TURNS:
        boards = [r["boards"][t] for r in rows if t in r["boards"]]
        turns[t] = dict(reached=sum(r["last_turn"] >= t for r in rows),
                        reached_next=sum(r["last_turn"] > t for r in rows),
                        completed_recruit=len(boards),
                        median_total_atk_hp=float(np.median([b["total_atk_hp"] for b in boards])) if boards else None,
                        tier_counts=dict(sorted(Counter(b["tier"] for b in boards).items())))
    return dict(mean=float(places.mean()), mean_ci95=interval(places), counts=dict(sorted(Counter(places.tolist()).items())),
                top4=int((places <= 4).sum()), eighth=int((places == 8).sum()), turns=turns,
                tier2_minion_by_t9={k: sum(any(e["kind"] == k for e in r["tier2_events"]) for r in rows)
                                    for k in ("buy", "play", "magnetize")},
                voluntary_upgrade_games=sum(bool(r["voluntary_upgrades"]) for r in rows),
                voluntary_tier3_by_t9=sum(any(e["tier_before"] == 2 and e["turn"] <= 9
                                              for e in r["voluntary_upgrades"]) for r in rows))


def summary(control, treatment):
    if len({r["native_seed"] for r in control}) != GAMES:
        raise ValueError("Repeated native lobby seeds")
    for old, new in zip(control, treatment, strict=True):
        if old["native_seed"] != new["native_seed"]:
            raise ValueError("The lobby pairing changed")
        a, b = old["opportunity"], new["opportunity"]
        shared = ("turn", "state_sha256", "original_action", "quoted_price", "observed_net_gold_spent")
        if bool(a) != bool(b) or (a and [a[k] for k in shared] != [b[k] for k in shared]):
            raise ValueError("The arms diverged before the intervention")
    opportunities = [r["opportunity"] for r in treatment if r["opportunity"]]
    placed = [[r["placement"] for r in arm] for arm in (control, treatment)]
    diffs = np.asarray(placed[1]) - np.asarray(placed[0])
    turns = {}
    for t in TURNS:
        differences = [b["boards"][t]["total_atk_hp"] - a["boards"][t]["total_atk_hp"]
                       for a, b in zip(control, treatment, strict=True) if t in a["boards"] and t in b["boards"]]
        survival = [int(b["last_turn"] > t) - int(a["last_turn"] > t)
                    for a, b in zip(control, treatment, strict=True)]
        turns[t] = dict(both_completed_recruit=len(differences),
                        paired_atk_hp_median_delta=float(np.median(differences)) if differences else None,
                        paired_atk_hp_mean_delta=float(np.mean(differences)) if differences else None,
                        paired_atk_hp_mean_ci95=interval(differences) if differences else None,
                        paired_reached_next_delta=float(np.mean(survival)),
                        paired_reached_next_ci95=interval(survival))
    return dict(control=arm_summary(control), free_upgrade=arm_summary(treatment),
                comparison=compare(placed[1], placed[0]),
                paired_top4_delta=float(np.mean((np.asarray(placed[1]) <= 4).astype(int) - (np.asarray(placed[0]) <= 4))),
                paired_top4_ci95=interval((np.asarray(placed[1]) <= 4).astype(int) - (np.asarray(placed[0]) <= 4)),
                paired_outcomes=dict(improved=int((diffs < 0).sum()), unchanged=int((diffs == 0).sum()),
                                     worsened=int((diffs > 0).sum())),
                trigger=dict(count=len(opportunities),
                             turns=dict(sorted(Counter(r["turn"] for r in opportunities).items())),
                             original_actions=dict(sorted(Counter(r["original_action"] for r in opportunities).items())),
                             native_price=dict(Counter(r["quoted_price"] for r in opportunities)),
                             observed_net_gold_spent=dict(Counter(r["observed_net_gold_spent"] for r in opportunities))),
                turn_comparisons=turns)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    version, build = taverngym.game_version(), taverngym.build_info()["source_hash"]
    manifest = orjson.loads((RUN / "checkpoints.json").read_bytes())
    entry = manifest["arms"]["mixed"]["1000000"]
    path = RUN / entry["path"]
    source_proof = orjson.loads(BANK.with_name("provenance.json").read_bytes())
    validation = orjson.loads(BANK.read_bytes())
    validation_sources = set(validation["source_games"])
    train_sources = set(orjson.loads(BANK.with_name("train.json").read_bytes())["source_games"])
    if (version != "37.2.0.258741" or build != "6c2afe6701810e7c" or build != manifest["native_hash"]
            or sha(path) != entry["sha256"] or sha(BANK) != source_proof["validation_sha256"]
            or not validation_sources or validation_sources & (train_sources | set(source_proof["frozen_game_ids"]))):
        raise ValueError("Unexpected engine, checkpoint or opponent bank")
    bank, bank_info = load_exam(BANK, list(CAT.values()))
    if bank_info["rejected"]:
        raise ValueError("The validation bank contains unsupported boards")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = TavernNet(model_config_from(blob))
    model.load_state_dict(blob["model"])
    model.eval()
    filter_config = vars(ActionFilter.for_model(1, model))
    protocol = dict(checkpoint=entry, native_version=version, native_hash=build, validation_sha256=sha(BANK),
                    validation_sources=len(validation_sources), validation_bank=bank_info, rules=RULES,
                    native_threads=1, torch_threads=1, precision="CPU FP32 deterministic greedy",
                    batch_size=BATCH_SIZE, first_batch_seed=SEED, games_per_arm=GAMES,
                    tested_seat=0, recorded_seats=[4], episode_index=0, initial_empty_previous_warbands=8,
                    action_filter={k: filter_config[k] for k in ("move_cap", "no_refreeze", "cancel_cap")},
                    intervention="Replace only the first legal zero-price 1-to-2 upgrade declined by the frozen greedy policy, at any turn",
                    analysis="Paired bootstrap over native lobby seeds, 10,000 resamples, RNG seed 179",
                    script_sha256=sha(Path(__file__)))
    locked = OUT / "protocol.json"
    if locked.exists() and orjson.loads(locked.read_bytes()) != orjson.loads(orjson.dumps(protocol, option=orjson.OPT_NON_STR_KEYS)):
        raise ValueError("The locked run inputs differ")
    write_json(locked, protocol)
    control = evaluate(model, bank, intervene=False)
    treatment = evaluate(model, bank, intervene=True)
    results = summary(control, treatment)
    payload = b"".join(orjson.dumps(dict(control=a, free_upgrade=b), option=orjson.OPT_NON_STR_KEYS) + b"\n"
                       for a, b in zip(control, treatment, strict=True))
    raw = OUT / "paired.jsonl.gz"
    raw.write_bytes(gzip.compress(payload, mtime=0))
    write_json(OUT / "summary.json", dict(protocol_sha256=sha(locked), raw_sha256=sha(raw), **results))


if __name__ == "__main__":
    main()
