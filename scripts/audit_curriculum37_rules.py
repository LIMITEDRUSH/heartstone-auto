"""CPU audit of the frozen 37.2 simple/full curricula on fresh native eight-seat games."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import orjson

from curriculum37_rules import STAGE1_HEROES, full_rules, simple_rules


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / ".local/share/heartstone-37.2"
OUT = ROOT / "results/curriculum-37.2/stage1/rules-audit.json"
SEED = 209_371_000


def page(t):
    env = t.BatchEnv(1, seed=1, controlled=tuple(range(8)), config=simple_rules(), threads=1)
    env.step([env.game(0).bot_action(s) for s in range(8)])
    obs = env.observe()
    assert not obs["action_mask"][0, 196]
    before = env.save(0)
    _, _, info = env.step([196] + [0]*7)
    assert info["rejected"][0]
    env.load(0, before)
    env.step([8] + [0]*7)
    snap = orjson.loads(env.save(0))
    g = snap["game"]
    p = g["players"][0]
    hand = p["hand"]
    assert len(hand) == 1 and "Minion" in hand[0]["item"]
    candidates = [x["item"]["Minion"] for player in g["players"] for x in player["shop"]
                  if "Minion" in x["item"] and x["item"]["Minion"]["card"] != hand[0]["item"]["Minion"]["card"]]
    last = candidates[0]
    for i in range(10):
        copy = orjson.loads(orjson.dumps(hand[0]))
        g["next_eid"] += 1
        m = dict(last if i == 9 else copy["item"]["Minion"])
        m.update(eid=g["next_eid"], pool_copies=0)
        copy["item"] = {"Minion": m}
        hand.append(copy)
    env.load(0, orjson.dumps(snap).decode())
    first = env.observe()
    assert first["action_mask"][0, 196]
    _, _, result = env.step([196] + [0]*7)
    second = env.observe()
    assert not result["rejected"][0] and not np.array_equal(first["cards"][0], second["cards"][0])
    assert orjson.loads(env.save(0))["game"]["players"][0]["hand_page"] == 1 and second["action_mask"][0, 46]
    _, _, result = env.step([46] + [0]*7)
    p = orjson.loads(env.save(0))["game"]["players"][0]
    assert not result["rejected"][0] and p["hand_page"] == 0 and any(m["card"] == last["card"] for m in p["board"])
    return dict(action_count=t.N_ACTIONS, action_196=t.action_name(196), rejected_with_empty_hand=True,
                accepted_with_11_hand_cards=True, observation_changed=True, played_eleventh_card=True)


def run(t, simple, n):
    config = simple_rules() if simple else full_rules()
    cards = {c["cid"]: c["id"] for c in orjson.loads(t.catalog_json())}
    env = t.BatchEnv(n, seed=SEED, controlled=tuple(range(8)), config=config, threads=2)
    logged = np.zeros(n*8, dtype=bool)
    placements, rewards_seen, counts = [], {}, Counter()
    timewarp, trinkets, gifts = set(), set(), set()
    pools, rejections = [], []
    offered = set()
    trace = hashlib.sha256()
    for i in range(n):
        g = orjson.loads(env.save(i))["game"]
        cfg = g["cfg"]
        assert env.episode_index(i) == 0 and all(not p["previous_warband"] for p in g["players"])
        assert all(cfg.get(k, False) == v for k, v in config.items())
        u = {cards[c] for c in g["universe"]}
        sp = {cards[c] for c in g["spell_universe"]}
        hero_options = {cards[h] for p in g["players"] for h in p["pending"][0]["HeroSelect"]["options"]}
        if simple:
            assert g["lobby_races"].bit_count() == 3 and g["lobby_races"] == 49
            assert "EBG_Spell_037" not in sp and hero_options <= set(STAGE1_HEROES)
        else:
            assert g["lobby_races"].bit_count() == 5 and "EBG_Spell_037" in sp
        offered.update(hero_options)
        pools.append([len(u), len(sp)])
    for _ in range(4000):
        obs = env.observe()
        assert obs["action_mask"].shape == (n*8, 245)
        acts = np.zeros(n*8, dtype=np.int64)
        ready = np.flatnonzero(obs["ready"] & ~logged)
        for slot in ready:
            i, s = divmod(int(slot), 8)
            a = env.game(i).bot_action(s)
            if not obs["action_mask"][slot, a]:
                raise ValueError("Native bot selected a masked action")
            acts[slot] = a
        counts["legal_bot_actions"] += len(ready)
        frames = {}
        for i in range(n):
            if logged[8*i:8*i+8].all():
                continue
            snap = orjson.loads(env.save(i))
            frames[i] = snap["game"]
            g = snap["game"]
            assert snap["index"] == 0 and all(not p["previous_warband"] for p in g["players"])
            trace.update(orjson.dumps(snap, option=orjson.OPT_SORT_KEYS))
            for sid, p in enumerate(g["players"]):
                ident = (i, sid, g["turn"])
                for token in p["pending"]:
                    if "Timewarp" in token:
                        timewarp.add(ident)
                    if "Trinket" in token:
                        trinkets.add(ident)
                    if "DarkGift" in token:
                        gifts.add(ident)
                if obs["action_mask"][8*i+sid, 6]:
                    gifts.add(ident)
        reward, done, info = env.step(acts)
        active = ~logged
        nonterminal = active & ~done
        assert not np.any(reward[nonterminal & ~info["rejected"]])
        for slot in np.flatnonzero(active & info["rejected"]):
            lane, seat = divmod(int(slot), 8)
            action = int(acts[slot])
            snap = orjson.dumps(frames[lane]).decode()
            probe = t.Game.from_json(snap)
            try:
                probe.step(seat, action)
                isolated = "accepted"
            except ValueError as exc:
                isolated = str(exc)
            prior = t.Game.from_json(snap)
            for peer in range(seat):
                if obs["ready"][8*lane + peer]:
                    try:
                        prior.step(peer, int(acts[8*lane + peer]))
                    except ValueError:
                        pass
            try:
                prior.step(seat, action)
                sequential = "accepted"
            except ValueError as exc:
                sequential = str(exc)
            rejections.append(dict(lane=lane, seat=seat, turn=frames[lane]["turn"], action=action,
                                   name=t.action_name(action), mask_pre_step=bool(obs["action_mask"][slot, action]),
                                   isolated=isolated, after_prior_ready_seats=sequential, reward=round(float(reward[slot]), 5)))
            assert not simple and np.isclose(reward[slot], env.illegal_penalty)
        for slot in np.flatnonzero(done & active):
            place = int(info["placement"][slot])
            assert 1 <= place <= 8 and np.isclose(reward[slot], 1 - 2*(place-1)/7)
            rewards_seen[place] = round(float(reward[slot]), 7)
            placements.append(place)
        logged |= done
        if logged.all():
            break
    assert logged.all() and len(placements) == n*8
    if simple:
        assert not any((timewarp, trinkets, gifts)) and len(offered) == len(STAGE1_HEROES)
    else:
        assert {6, 9} <= {turn for _, _, turn in timewarp}
    return dict(games=n, completed_seats=len(placements), build_invariant_state_trace=trace.hexdigest(),
                native_bot_decisions=counts["legal_bot_actions"], legal_mask_violations=0,
                engine_rejections=len(rejections), rejections=rejections,
                accepted_nonterminal_nonzero_rewards=0, observed_terminal_reward_by_place=rewards_seen,
                cold_episode_zero_previous_empty_all_snapshots=True, hero_options_distinct=len(offered),
                minion_universe_counts=[min(v[0] for v in pools), max(v[0] for v in pools)],
                spell_universe_counts=[min(v[1] for v in pools), max(v[1] for v in pools)],
                timewarp_seat_turns=dict(sorted(Counter(t for _,_,t in timewarp).items())),
                trinket_offer_seat_turns=len(trinkets), dark_gift_offer_or_button_seat_turns=len(gifts))


def single_control(t, rules):
    env = t.BatchEnv(16, seed=SEED, controlled=(0,), config=rules, threads=2)
    places = np.zeros(16, dtype=int)
    attempts = rejected = 0
    for _ in range(4000):
        active = places == 0
        obs = env.observe()
        acts = np.zeros(16, dtype=int)
        for lane in np.flatnonzero(active & obs["ready"]):
            acts[lane] = env.game(int(lane)).bot_action(0)
            assert obs["action_mask"][lane, acts[lane]]
            attempts += 1
        rewards, done, info = env.step(acts)
        rejected += int(np.count_nonzero(active & info["rejected"]))
        assert not np.any(rewards[active & ~done & ~info["rejected"]])
        ended = active & done
        places[ended] = info["placement"][ended]
        assert np.allclose(rewards[ended], 1 - 2*(places[ended]-1)/7)
        if places.all():
            break
    assert np.all((places >= 1) & (places <= 8))
    return dict(games=16, seed=SEED, controlled=[0], bot_decisions=attempts, rejected=rejected,
                placements=places.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(args.worker))
        import taverngym as t
        assert t.game_version() == "37.2.0.258741" and t.N_ACTIONS == 245
        record = dict(build=t.build_info()["source_hash"], page=page(t), simple=run(t, True, 16), full=run(t, False, 16))
        record["single_control"] = {name:single_control(t, cfg) for name,cfg in (("simple", simple_rules()), ("full", full_rules()))}
        args.output.write_bytes(orjson.dumps(record, option=orjson.OPT_NON_STR_KEYS))
        return
    primary = RUNTIME / ".venv/Lib/site-packages"
    controls = [args.control] if args.control else list(RUNTIME.glob("cold-start-902-*/site"))
    if len(controls) != 1:
        raise ValueError("Pass the installed positive-control wheel's site directory")
    with tempfile.TemporaryDirectory() as tmp:
        outputs = []
        for index, site in enumerate([primary, controls[0]]):
            path = Path(tmp) / f"{index}.json"
            subprocess.run([sys.executable, "-B", __file__, "--worker", str(site), "--output", str(path)], check=True)
            outputs.append(json.loads(path.read_bytes()))
    a, b = outputs
    assert a.pop("build") == "6c2afe6701810e7c"
    control_hash = b.pop("build")
    assert control_hash != "6c2afe6701810e7c" and a == b
    record = dict(status="PASS" if not a["simple"]["engine_rejections"] else "FAIL",
                  status_scope="stage1 simple rules", seed=SEED, native_source_hash="6c2afe6701810e7c", control_hash=control_hash,
                  control="Master Thief 902 candidate bit toggled", identical_cold_native_traces=True,
                  simple_rules=simple_rules(), full_rules=full_rules(),
                  rules_sha256=hashlib.sha256((Path(__file__).parent/"curriculum37_rules.py").read_bytes()).hexdigest(),
                  **a)
    payload = (json.dumps(record, indent=2) + "\n").encode()
    if args.output.exists() and args.output.read_bytes() != payload:
        raise ValueError("Previous recorded audit differs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists():
        args.output.write_bytes(payload)
    print(json.dumps({k: record[k] for k in ("status", "native_source_hash", "control_hash")}))


if __name__ == "__main__":
    main()
