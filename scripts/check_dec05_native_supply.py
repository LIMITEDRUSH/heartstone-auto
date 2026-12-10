"""Exercise scheduled round-nine native supply under controlled prior-board sizes."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

import taverngym as gym


SPELLS = ("BG34_Treasure_902", "BG34_Treasure_966")
FIXTURE_SEED = 782761
SEEDS = range(772050000, 772050128)
PRIOR = ["BG29_864t", "BG25_001", "BG28_309", "BG35_883", "BG36_640", "BG25_011", "BG21_015"]


def before_major():
    game = gym.Game(seed=FIXTURE_SEED)
    for _ in range(2000):
        seat = next(i for i in range(8) if game.needs_action(i))
        action = game.bot_action(seat)
        before = game.copy() if game.turn == 8 else None
        game.step(seat, action)
        if game.turn == 9:
            assert before is not None and all(p["alive"] for p in json.loads(before.state_json())["players"])
            return json.loads(before.state_json()), seat, action
    raise ValueError("Could not reach ordinary round-nine transition")


def discover_check(live, cids, names, candidate):
    g = gym.Game(seed=243)
    for seat in range(8):
        g.step(seat, g.bot_action(seat))
    g.step(0,8)
    base = json.loads(g.state_json())
    player = base["players"][0]
    assert len(player["hand"]) == 1 and not player["pending"]
    player["hand"][0]["item"] = {"Spell":{"card":cids[SPELLS[1]],"data":0}}
    cases = []
    for row in live["by_source"]:
        for w in row["witnesses"]:
            if "minion_to_hand_event" not in w or "spell_play_event" not in w:
                continue
            assert w["card"] == SPELLS[1] and w["stats_by_next_options"] == [20,20]
            opts = w["options"]
            # This six-slot board makes every recorded option eligible and preserves
            # duplicate physical slots. It is a controlled fixture, not a reconstructed prior.
            player["previous_warband"] = [[cids[card],8,16,0] for card in opts*2]
            found = n = duplicate_palettes = same_id_branches = 0
            example = None
            lengths = Counter()
            for seed in range(772060000,772060032):
                base["rng"] = json.loads(gym.Game(seed=seed).state_json())["rng"]
                g = gym.Game.from_json(json.dumps(base))
                assert g.legal_mask(0)[46]
                g.step(0,46)
                discovery = json.loads(g.state_json())["players"][0]["pending"][-1]["Discover"]
                dealt = [names[m["Minion"]["card"]] for m in discovery["options"]]
                assert set(dealt) <= set(opts) and not (Counter(dealt) - Counter(opts*2))
                if candidate:
                    assert len(dealt) == 3
                else:
                    assert len(dealt) == len(set(dealt)) and set(dealt) == set(opts)
                reproduces = Counter(dealt) == Counter(opts)
                found += reproduces
                duplicates = {c for c in dealt if dealt.count(c) > 1}
                duplicate_palettes += bool(duplicates)
                palette_eids = [m["Minion"]["eid"] for m in discovery["options"]]
                assert len(set(palette_eids)) == len(dealt)
                legal = [bool(g.legal_mask(0)[30+i]) for i in range(3)]
                assert legal == [i < len(dealt) for i in range(3)]
                received = []
                lengths[len(dealt)] += 1
                for i, card in enumerate(dealt):
                    b = g.copy()
                    assert b.legal_mask(0)[30+i]
                    b.step(0,30+i)
                    hand = json.loads(b.state_json())["players"][0]["hand"][-1]["item"]["Minion"]
                    assert hand["card"] == cids[card] and [hand["atk"],hand["hp"]] == [20,20]
                    assert hand["eid"] == palette_eids[i]
                    received.append(hand["eid"])
                    same_id_branches += card in duplicates
                    n += 1
                if reproduces and example is None:
                    example = dict(seed=seed, dealt=dealt, legal_mask_choose_30_to_32=legal,
                                   option_eids=palette_eids, hand_eids_after_separate_picks=received)
            if candidate:
                assert found > 0
            cases.append(dict(source=row["source"], recorded_options=opts, recorded_selection=w["selected"],
                              matches_recorded_multiset=found, native_palette_lengths=dict(lengths),
                              legal_native_branches_with_20_20=n, palettes_with_duplicate_ids=duplicate_palettes,
                              same_card_id_branches_with_exact_entity_in_hand=same_id_branches,
                              matched_example=example))
    return dict(live_sources=len(cases), cases=cases, seed_range=[772060000,772060031],
                scope="Synthetic six-slot prior warband formed by repeating each live three-option palette twice; these individual prior boards were not recorded. Inject the ordinary spell in hand and use native Play and Choose.")


def test(live, fingerprint):
    assert gym.game_version() == "37.2.0.258741" and gym.build_info()["source_hash"] == fingerprint
    catalog = json.loads(gym.catalog_json())
    names = {c["cid"]: c["id"] for c in catalog}
    cids = {v:k for k,v in names.items()}
    template, seat, action = before_major()
    rngs = [json.loads(gym.Game(seed=seed).state_json())["rng"] for seed in SEEDS]
    counts = {}
    for size in (0, 1, 5, 6, 7):
        hits = Counter()
        n = 0
        for player in template["players"]:
            player["previous_warband"] = [[cids[c], 32, 48, 0] for c in PRIOR[:size]]
        for rng in rngs:
            template["rng"] = rng
            g = gym.Game.from_json(json.dumps(template))
            assert g.legal_mask(seat)[action]
            g.step(seat, action)
            assert g.turn == 9
            for p in json.loads(g.state_json())["players"]:
                menus = [pnd["Timewarp"] for pnd in p["pending"] if "Timewarp" in pnd]
                if not p["alive"]:
                    continue
                assert len(menus) == 1 and menus[0]["major"]
                cards = [names[next(iter(item.values()))["card"]] for item, _cost in menus[0]["options"]]
                assert len(cards) == 5
                hits.update(set(cards) & set(SPELLS))
                n += 1
        counts[size] = dict(menus=n, target_offers={c:hits[c] for c in SPELLS})
        assert (hits[SPELLS[0]] > 0) == (size > 0)
        assert (hits[SPELLS[1]] > 0) == (size >= 6)
    return dict(build=gym.game_version(), native=gym.build_info()["source_hash"],
                seed_range=[SEEDS.start, SEEDS.stop - 1], natural_lobby_fixture_seed=FIXTURE_SEED,
                prior_cards=PRIOR, counts_by_previous_board_size=counts,
                postcast=discover_check(live,cids,names,fingerprint != "6c2afe6701810e7c"),
                method="Fork one scripted eight-player lobby directly before the natural round-eight ending action. Set all prior warbands to the stated prefix, vary only the RNG state and execute the legal action. Count each surviving seat's ordinary scheduled round-nine menu once per fork.",
                scope="Native behavior in this controlled lobby. Recorded players' unknown prior-board sizes and the live conditional offer probability cannot be inferred from this test.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--live", required=True, type=Path)
    parser.add_argument("--native-hash", default="6c2afe6701810e7c")
    args = parser.parse_args()
    report = test(json.loads(args.live.read_bytes()), args.native_hash)
    report["live_sha256"] = hashlib.sha256(args.live.read_bytes()).hexdigest()
    report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data = (json.dumps(report, indent=2) + "\n").encode()
    if args.out.is_file() and args.out.read_bytes() != data:
        raise ValueError("Existing native supply report differs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(report["counts_by_previous_board_size"])
