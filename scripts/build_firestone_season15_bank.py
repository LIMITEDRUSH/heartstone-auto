"""Freeze the licensed 258741 Firestone split and verify source isolation and native injection."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from prepare_season15_curriculum import collect
from read_firestone_season15 import HOME_DATA, public_cards


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "results/diagnosis-37.2/opponents/firestone-258741"
NATIVE = REPORTS.parent / "v2"
SPLIT_SEED = "firestone-258741/20261202/v1"
SOURCE_SHA = "8271a3dc5d2759172e30a7fe7ff3d90c7cab6cb53a90e0da26021cc486773032"
HOLDOUT_GROUP_SHA = "41d9d0c23af2dc10e0cc4f47230246f10f853565d3aa752f0f49a5005bfcd933"
KEYWORDS = {"TAUNT", "DIVINE_SHIELD", "WINDFURY", "MEGA_WINDFURY", "REBORN", "STEALTH",
            "VENOMOUS", "POISONOUS", "RESILIENT"}
RULES = {"timewarp_enabled": True, "turn_action_caps": [50]}
SMOKE_SEED = 204_101_000


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pack(data):
    return (json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()


def group_hash(ids):
    return sha(("\n".join(sorted(ids)) + "\n").encode())


def save(path, data):
    raw = pack(data)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing frozen output differs: {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(raw)
        Path(stream.name).rename(path)
    return sha(raw)


def signature(r):
    fields = (r["turn"], r["hero"], r["tier"],
              [(m["position"], m["card"], m["atk"], m["hp"], m["golden"], sorted(m["keywords"]))
               for m in r["minions"]])
    return sha(json.dumps(fields, separators=(",", ":")).encode())


def isolation(games, logs):
    raw = (REPORTS / "source-overlap.json").read_bytes()
    proof = json.loads(raw)
    native_raw = (NATIVE / "provenance.json").read_bytes()
    native = json.loads(native_raw)
    if (sha(native_raw) != proof["native_manifest_sha256"] or proof["native_groups_checked"] != 16
            or sha((NATIVE / "source-identity.json").read_bytes()) != proof["native_source_identity_sha256"]
            or proof["native_overlap_groups"] or len(games) != proof["unique_xml_sha256"]):
        raise ValueError("Incomplete original source audit")
    mapped = {r["source_game"]: r for r in proof["groups"]}
    if set(mapped) != {g["source_game"] for g in games} or len(mapped) != len(games):
        raise ValueError("Firestone groups differ from the source-identity audit")
    for g in games:
        record = mapped[g["source_game"]]
        if (record["xml_sha256"] != [g["payload_sha256"]] or record["game_type"] != g["game_type"]
                or record["scenario_id"] != g["scenario"] or record["cross_source_native"]):
            raise ValueError("XML or canonical identity differs from source audit")

    original, _ = collect(logs)
    if (set(original) != set(native["sources"])
            or any(len(v) != native["sources"][k]["boards"] for k, v in original.items())):
        raise ValueError("Local source inventory changed")
    by_board = defaultdict(set)
    for key, rows in original.items():
        for row in rows.values():
            by_board[signature(row)].add(key)
    pairs, matches = defaultdict(set), Counter()
    for game in games:
        for row in game["rows"]:
            for local in by_board[signature(row)]:
                pairs[(game["source_game"], local)].add(row["turn"])
                matches[row["turn"]] += 1
    return dict(primary_key=proof["identity_fields"], registered_xml_sources=len(mapped),
                native_groups_by_role=proof["native_groups_by_role"], exact_source_matches=0,
                native_boards_examined=sum(map(len, original.values())),
                firestone_strict_boards_examined=sum(len(g["rows"]) for g in games),
                native_pairings_with_one_matching_turn=sum(len(v) == 1 for v in pairs.values()),
                native_pairings_with_multiple_matching_turns=sum(len(v) > 1 for v in pairs.values()),
                max_matching_turns_per_pair=max(map(len, pairs.values()), default=0),
                matching_full_board_pairs_by_turn=dict(sorted(matches.items())),
                secondary_hash_fields="turn, hero, tier, ordered position/card/atk/hp/golden/sorted observed keywords",
                source_overlap_sha256=sha(raw), native_provenance_sha256=sha(native_raw))


def convert(row, cards, builder):
    from bgagent.replay import Board, Minion
    expected, units = [], []
    if (not 1 <= row["tier"] <= 6 or public_cards().get(row["hero"]) != "HERO"
            or not 1 <= len(row["minions"]) <= 7):
        return None, None, "missing_or_invalid_hero_tier_or_board"
    for i, m in enumerate(row["minions"], 1):
        if (m["position"] != i or m["atk"] < 0 or m["hp"] < 1 or not isinstance(m["golden"], bool)
                or len(set(m["keywords"])) != len(m["keywords"]) or set(m["keywords"]) - KEYWORDS):
            return None, None, "invalid_position_stats_variant_or_keywords"
        c = cards.get(m["card"])
        if not c or c["kind"] != "minion" or not c["implemented"]:
            return None, None, "unimplemented_or_missing_minion"
        normal = c["normal_id"] or c["id"]
        form = cards[normal]["golden_id"] if m["golden"] else normal
        if not form or not cards.get(form, {}).get("implemented"):
            return None, None, "unavailable_variant"
        kw = sum(builder.kw_bit[k] for k in m["keywords"])
        expected.append((cards[form]["cid"], m["atk"], m["hp"], m["golden"], kw))
        units.append(Minion(normal, m["atk"], m["hp"], m["golden"], m["keywords"]))
    entry = builder.entry(Board(row["turn"], "opponent", row["hero"], row["tier"], units))
    if not entry or entry["tier"] != row["tier"] or state_signature(entry["board"], builder.tag_mask) != expected:
        return None, None, "native_builder_changed_visible_fields"
    return entry, expected, None


def state_signature(board, mask):
    return [(m["card"], m["atk"], m["hp"], m["golden"], m["kw"] & mask) for m in board]


def split_games(games, accepted):
    unavailable = [g for g in games if not accepted[g["source_game"]]]
    ordinary = sorted((g for g in games if g["mode"] == "solo" and accepted[g["source_game"]]),
                      key=lambda g: sha((SPLIT_SEED + "/" + g["source_game"]).encode()))
    side = round(0.15 * len(ordinary))
    groups = dict(train=ordinary[:-2*side], validation=ordinary[-2*side:-side], holdout=ordinary[-side:],
                  friendly=[g for g in games if g["mode"] == "friendly_solo" and accepted[g["source_game"]]])
    if group_hash(g["source_game"] for g in groups["holdout"]) != HOLDOUT_GROUP_SHA:
        raise ValueError("Frozen holdout membership changed")
    ids = [g["source_game"] for gs in groups.values() for g in gs]
    if len(set(ids)) != len(ids) or len(ids) + len(unavailable) != len(games):
        raise ValueError("Missing or duplicate assigned source")
    return groups, unavailable


def counts(games, accepted, rejected):
    by_turn = defaultdict(Counter)
    for game in games:
        gid = game["source_game"]
        observed = {r["turn"] for r in game["rows"]} | {int(t) for t in game["rejections"]}
        if not observed:
            continue
        for t in range(1, max(observed) + 1):
            by_turn[t]["source_games_observed_through_turn"] += 1
            if t in observed:
                by_turn[t]["observed_combat_rounds"] += 1
            else:
                by_turn[t]["unobserved_within_span"] += 1
        for row in accepted[gid]:
            by_turn[row["turn"]]["usable_rows"] += 1
        for t, why in game["rejections"].items():
            by_turn[int(t)]["xml_" + why] += 1
        for t, why in rejected[gid].items():
            by_turn[t]["native_" + why] += 1
        for row in game["diagnostic_rows"]:
            by_turn[row["turn"]]["paired_early_play_diagnostic_subset_of_xml_rejects"] += 1
    totals = sum(by_turn.values(), Counter())
    accounted = totals["usable_rows"] + sum(v for k, v in totals.items() if k.startswith(("xml_", "native_")))
    if accounted != totals["observed_combat_rounds"]:
        raise ValueError("Round denominator changed")
    return dict(source_games=len(games), totals=dict(totals), by_turn=dict(sorted(by_turn.items())))


def smoke_games(t, bank):
    import numpy as np
    from optimize_recorded_boards import RecordedSeats
    env = t.BatchEnv(4, seed=SMOKE_SEED, controlled=tuple(range(8)), config=RULES, threads=2)
    seats = RecordedSeats(env, tuple(range(1, 8)), bank, SMOKE_SEED)
    placements = np.zeros(4, dtype=int)
    for _ in range(4000):
        active = np.repeat(placements == 0, 8)
        obs = env.observe()
        if seats.prepare(obs, active):
            obs = env.observe()
        ready = np.flatnonzero(obs["ready"] & active)
        acts = np.zeros(env.n_slots, dtype=np.int64)
        mine = ready[ready % 8 == 0]
        for slot in mine:
            acts[slot] = env.game(int(slot // 8)).bot_action(0)
        others = ready[ready % 8 != 0]
        acts[others] = seats.actions(obs, others)
        _, done, info = env.step(acts)
        for slot in np.flatnonzero(done & active):
            if slot % 8 == 0:
                placements[slot // 8] = info["placement"][slot]
        if placements.all():
            break
    if not all(1 <= p <= 8 for p in placements):
        raise ValueError("Incomplete script exercise")
    return dict(smoke_only_train_partition=True, seed=SMOKE_SEED, games=4, placements=placements.tolist(),
                injected_seat_turns=sum(map(len, seats.given.values())), rules=RULES, threads=2)


def release(args):
    sys.path.insert(0, str(HOME_DATA / ".venv/Lib/site-packages"))
    import orjson
    import taverngym as t
    from bgagent.library import inject
    from bgagent.replay import EntryBuilder
    from evaluate_season15_transfer import recorded_exam

    raw = args.source.read_bytes()
    if sha(raw) != SOURCE_SHA or t.game_version() != "37.2.0.258741" or t.build_info()["source_hash"] != "6c2afe6701810e7c":
        raise ValueError("Wrong intake artifact or native engine")
    games = [json.loads(line) for line in raw.splitlines()]
    overlap = isolation(games, args.logs)
    catalog = json.loads(t.catalog_json())
    cards = {c["id"]: c for c in catalog}
    builder = EntryBuilder()
    builder.kw_bit["RESILIENT"] = 1 << 12
    builder.tag_mask |= builder.kw_bit["RESILIENT"]
    env = t.BatchEnv(1, seed=SMOKE_SEED, controlled=(0, 1), config=RULES, threads=1)
    base = env.save(0)
    accepted, rejected = defaultdict(list), defaultdict(dict)
    checks = Counter()
    for game in games:
        gid = game["source_game"]
        for row in game["rows"]:
            if row["source_game"] != gid:
                raise ValueError("Row source mismatch")
            entry, expected, why = convert(row, cards, builder)
            if why:
                rejected[gid][row["turn"]] = why
                continue
            state = orjson.loads(base)
            inject(state["game"], 1, entry, scale=1.0)
            env.load(0, orjson.dumps(state).decode())
            p = orjson.loads(env.save(0))["game"]["players"][1]
            if p["tier"] != row["tier"] or state_signature(p["board"], builder.tag_mask) != expected:
                raise ValueError("BatchEnv changed tier or visible fields")
            for m in p["board"]:
                if m["mission"] != 0 or m["mission_done"]:
                    raise ValueError("Unexpected non-default Mission state")
            checks["native_readback_rows"] += 1
            checks["minions_checked"] += len(expected)
            checks["golden_checked"] += sum(m["golden"] for m in row["minions"])
            checks["resilient_checked"] += sum("RESILIENT" in m["keywords"] for m in row["minions"])
            checks["source_hero_absent_from_native_catalog"] += int(row["hero"] not in cards)
            accepted[gid].append(row)
    groups, unavailable = split_games(games, accepted)
    report = dict(build=258741, native_hash=t.build_info()["source_hash"], source_sha256=SOURCE_SHA,
                  split_seed=SPLIT_SEED, split_method="sort ordinary source_game by SHA256(seed+'/'+source_game); last round(0.15*n) holdout, previous same size validation",
                  eligibility_first=True, all_sources=len(games), zero_usable_sources=len(unavailable),
                  source_overlap=overlap, roles={},
                  denominator="observed combat turns and 1..last observed combat turn per source; later missing terminal rounds are unknowable from this decoded input",
                  limitations=["Perfect Games are winner-selected perspectives; opponent MMR and population strength unknown",
                               "Exact build verified; recording date and server-side hotfix are not adjudicated for the split",
                               "Public hero ID is provenance only; injection leaves the simulator seat's hero in place",
                               "Recorded hand and hidden counters unavailable; entry injects empty hand/counters, retains native seat stats, and starts Missions at native default zero/incomplete",
                               "Only observed keyword bits overwritten; other printed native keywords remain",
                               "Independent turn samples do not reproduce a single opponent's recruitment trajectory"],
                  current_use="script-only policy training; Firestone evaluated separately",
                  diagnostic_source=dict(file="firestone-intake/games.jsonl", field="diagnostic_rows", sha256=SOURCE_SHA))
    banks = {}
    for role, group in groups.items():
        ids = [g["source_game"] for g in group]
        rows = [dict(r, game=gid, split=role) for gid in ids for r in accepted[gid]]
        payload = dict(build=258741, role=role, source_games=ids, counts_by_turn=dict(sorted(Counter(r["turn"] for r in rows).items())), rows=rows)
        path = args.out / (role + ".json")
        fingerprint = save(path, payload)
        bank, info = recorded_exam(path, catalog)
        if info["rejected"] or info["unique_boards"] != len(rows):
            raise ValueError("Normal evaluation loader disagrees with audited compatibility")
        banks[role] = bank
        report["roles"][role] = dict(sha256=fingerprint, source_set_sha256=group_hash(ids), **counts(group, accepted, rejected))
    smoke = dict(status="PASS", native_hash=report["native_hash"], source_sha256=SOURCE_SHA,
                 all_file_sha256={k:v["sha256"] for k,v in report["roles"].items()}, **checks,
                 full_games=smoke_games(t, banks["train"]))
    report["smoke_sha256"] = save(REPORTS / "smoke.json", smoke)
    save(REPORTS / "release.json", report)
    print(json.dumps({role:[v["source_games"],v["totals"]["usable_rows"],v["sha256"]] for role,v in report["roles"].items()}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=HOME_DATA / "firestone-intake/games.jsonl")
    ap.add_argument("--logs", type=Path, default=Path("E:/Battle.net/Hearthstone/Logs"))
    ap.add_argument("--out", type=Path, default=HOME_DATA / "firestone-258741")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    release(ap.parse_args())
