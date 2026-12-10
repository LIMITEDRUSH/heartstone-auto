"""Validate the compiled Season 15 simulator, release data, rotations and recorded offers."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from season15_data import BUILD, ROOT, TIMEWARP_BANS, TRINKET_BANS, release_tags


def read_csv(name):
    with (ROOT/"results/patch-37.2"/name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    import numpy as np
    import taverngym as gym

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--require-training-ready",action="store_true",
                    help="return exit code 2 if server-side offer eligibility remains unresolved")
    ap.add_argument("--output", type=Path, default=ROOT/"results/patch-37.2/verification.json")
    args = ap.parse_args()
    assert gym.game_version() == BUILD and gym.server_rules_version() == "37.2"
    assert gym.build_is_current(args.source)
    data = json.loads((args.source/"crates/taverngym/data/cards.json").read_bytes())
    table = {c["id"]: c for c in data["cards"]}
    catalog = {c["id"]: c for c in json.loads(gym.catalog_json())}
    client = {c["id"]: c for c in json.loads((args.inputs/"258741-en.json").read_bytes())}
    tags = release_tags(args.inputs/"CardDefs.Bacon.xml")
    errors, expected, counts = [], set(), Counter()
    for row in read_csv("cards.csv"):
        key, section = row["card_id"], row["section"]
        c, raw = table[key], client[key]
        if c["dbf"] != raw["dbfId"] or c["dbf"] != int(row["dbf_id"]):
            errors.append([key, "identity"])
        if section.startswith("New-"):
            counts[section] += 1
            if not (catalog[key]["hero_power_scripted"] if section=="New-Heroes" else catalog[key]["implemented"]):
                errors.append([key,"script"])
        if "Timewarp" in section and not section.startswith("Removed"):
            expected.add(key)
            tier = 3 if "Minor" in section else 5
            if (c["tier"], c["cost"]) != (tier,raw["cost"]) or not catalog[key]["implemented"]:
                errors.append([key,"timewarp definition"])
        if not section.startswith("Removed"):
            for attr, field in (("atk","attack"),("hp","health"),("tier","techLevel")):
                if field in raw and c[attr] != raw[field]:
                    errors.append([key,field])
    active = {k for k,c in table.items() if "timewarp" in c["pools"] and not c["normal"]}
    configured = (expected | {"BG34_Giant_207"}) - TIMEWARP_BANS
    if active != configured:
        errors.append(["timewarp_pool",sorted(active^configured)])
    for k in TRINKET_BANS:
        if "trinket" in table[k]["pools"]:
            errors.append([k, "server trinket ban"])
    for k, pool in (("BGS_121", "minion"), ("BG34_320", "tier7")):
        if pool not in table[k]["pools"]:
            errors.append([k, "server unban"])
    murcules = table["BG34_Giant_207"]
    if murcules["tier"]!=3 or murcules["cost"]!=client[murcules["id"]]["cost"] or not catalog[murcules["id"]]["implemented"]:
        errors.append([murcules["id"],"supplemental Minor Timewarp"])
    rotations = read_csv("normal-rotation.csv")
    for row in rotations:
        k = row["card_id"]
        if row["pool"] == "deity":
            if k not in table or not catalog[k]["implemented"]:
                errors.append([k,"deity"])
            continue
        pools = table.get(k,{}).get("pools",[])
        if (row["pool"] in pools or "tier7" in pools) != bool(int(row["in_pool"])):
            errors.append([k,"ordinary rotation"])
    marked = {k for k,t in tags.items() if t.get(4408,("",0))[1] and
              (t.get(4466,("",0))[1] or t.get(4467,("",0))[1])}
    library = json.loads((ROOT/"results/patch-37.2/official-timewarp-ids.json").read_bytes())
    dbfs = {c["dbfId"]:k for k,c in client.items()}
    listed = {dbfs[dbf] for dbf in library["dbf_ids"]}
    extras = marked - expected
    naga = {k for k in extras if ("BACON_SUBSET_NAGA",1) in tags[k].values()}
    evidence = ROOT / "results/patch-37.2"
    menu_data = json.loads((evidence / "observed-offers.json").read_bytes())
    if (menu_data["client_build"], menu_data["mode"]) != (258741, "solo"):
        raise ValueError("Recorded menus must come from this solo release")
    captured = menu_data["offers"]
    live = json.loads((evidence / "live-evidence.json").read_bytes())
    hits = live["direct_resilient_hits"]
    if not hits.get("matched") or hits.get("different") or live["differing_hit_examples"]:
        errors.append(["Resilient live damage", hits])
    for offer in captured:
        if not set(offer["cards"])<=active or offer["minions"]!=3 or offer["costs"]!=sorted(offer["costs"],reverse=True):
            errors.append(["live offer", offer])
        elif [table[k]["cost"] for k in offer["cards"]] != offer["costs"] or [table[k]["tier"] for k in offer["cards"]] != offer["tiers"]:
            errors.append(["live offer card definitions", offer])
    rng = np.random.default_rng(372)
    steps = 0
    placements = Counter()
    env = gym.BattlegroundsEnv(seed=372)
    for seed in range(372,372+args.episodes):
        obs, _ = env.reset(seed)
        for _ in range(5000):
            legal = np.flatnonzero(obs["action_mask"])
            assert legal.size and obs["features"].shape == (gym.OBS_FLOATS,) and np.isfinite(obs["features"]).all()
            action = 0 if legal[0]==0 and rng.random()<0.22 else int(rng.choice(legal))
            obs, _, done, _, info = env.step(action)
            steps += 1
            if info["illegal"] is not None:
                raise RuntimeError((seed,action,info))
            if done:
                assert 1<=info["placement"]<=8
                placements[info["placement"]] += 1
                break
        else:
            raise RuntimeError(f"unfinished game at seed {seed}")
    final_turns = list(gym.run_bot_games(args.episodes,seed=47200))
    assert len(final_turns) == args.episodes
    hero_counts = Counter()
    new_heroes = {catalog[k]["cid"]:k for k in ("BG37_HERO_300","BG37_HERO_301")}
    for seed in range(372,500):
        for player in json.loads(gym.Game(seed).state_json())["players"]:
            options = player["pending"][-1]["HeroSelect"]["options"]
            hero_counts.update(new_heroes[k] for k in options if k in new_heroes)
    assert len(hero_counts)==2
    tracker = json.loads((ROOT/"results/patch-37.2/tracker-check.json").read_bytes())
    disputed = sorted((extras-naga)|(expected-listed))
    # A positive play corroborates existence. Its offer route is only directly
    # observable in the player's choice menu. A missing aggregate row is not a ban.
    menu_ids = {k for offer in captured for k in offer["cards"]}
    unresolved = [k for k in disputed if k not in menu_ids and not tracker["recent_play_counts"].get(k)]
    # Master Thief depends on a previous warband. Seeing it played through another
    # route would not establish that the Major shop can offer it.
    master_thief = "BG34_Treasure_902"
    observed_major = {k for offer in captured if offer["tiers"] == [5] * 5 for k in offer["cards"]}
    if master_thief in expected - listed and master_thief not in observed_major:
        unresolved = sorted(set(unresolved) | {master_thief})
    report = dict(build=BUILD,native_hash=gym.build_info()["source_hash"],definitions=len(table),
                  new=dict(counts),ordinary_rotation_records=len(rotations),announced_timewarp=len(expected),timewarp=len(active),
                  minor=sum(table[k]["tier"]==3 for k in active),major=sum(table[k]["tier"]==5 for k in active),
                  client_tagged=len(marked),official_web_catalog=len(listed),naga_only_extra=sorted(naga),
                  server_banned_timewarps=sorted(TIMEWARP_BANS),server_banned_trinkets=sorted(TRINKET_BANS),
                  notes_and_client_missing_from_web=sorted(expected-listed),
                  client_and_web_extra_non_naga=sorted((extras&listed)-naga),
                  live_offers=len(captured),live_new_ids_seen=live["new_count"],direct_resilient_hits=hits,
                  episodes=args.episodes,steps=steps,placements=dict(placements),
                  full_bot_lobbies=len(final_turns),final_turns=dict(sorted(Counter(final_turns).items())),
                  new_hero_offers_in_128_lobbies=dict(hero_counts),
                  observation_floats=gym.OBS_FLOATS,actions=gym.N_ACTIONS,errors=errors,
                  unresolved_offer_ids=unresolved,source_disagreements=disputed,
                  directly_observed_disputed_offers=sorted(set(disputed)&menu_ids),
                  training_gate="HOLD" if errors or unresolved else "PASS")
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))
    if errors:
        raise SystemExit(1)
    if args.require_training_ready and unresolved:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
