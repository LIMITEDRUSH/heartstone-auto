"""Exercise the frozen native ordinary Thief action with two client-observed predecessor boards."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import taverngym as t


def verify(receipt):
    assert t.game_version() == "37.2.0.258741" and t.build_info()["source_hash"] == "6c2afe6701810e7c"
    catalog = json.loads(t.catalog_json())
    ids = {card["id"]:card["cid"] for card in catalog}
    names = {card["cid"]:card["id"] for card in catalog}
    game = t.Game(seed=243)
    for seat in range(8):
        game.step(seat, game.bot_action(seat))
    game.step(0,8)
    template = json.loads(game.state_json())
    player = template["players"][0]
    assert len(player["hand"]) == 1 and not player["pending"]
    player["hand"][0]["item"] = {"Spell":{"card":ids["BG34_Treasure_966"],"data":0}}
    tested = []
    for event in json.loads(receipt.read_bytes())["discover_cases"]:
        assert event["card"] == "BG34_Treasure_966" and event["cast"] and event["from_complete_offer"]
        assert event["last_recruit_end"]["positions_contiguous"] and event["discover_options_on_prior_board"]
        assert (event["hand_entry"]["attack"],event["hand_entry"]["health"]) == (20,20)
        cards = event["last_recruit_end"]["cards"]
        # Ordinary Thief sets stats; a neutral baseline isolates card identity, Golden and the 20/20 rule.
        player["previous_warband"] = [[ids[card],1,1,0] for card in cards]
        choices = Counter()
        matched = 0
        for seed in range(771_000_000,771_000_256):
            template["rng"] = json.loads(t.Game(seed=seed).state_json())["rng"]
            game = t.Game.from_json(json.dumps(template))
            assert game.legal_mask(0)[46]
            game.step(0,46)
            offer = json.loads(game.state_json())["players"][0]["pending"][-1]["Discover"]
            assert offer["source"] == ids[event["card"]]
            options = [item["Minion"] for item in offer["options"]]
            offered = [names[m["card"]] for m in options]
            assert len(set(offered)) == len(options) == 3 and set(offered) <= set(cards)
            matched += sorted(offered) == sorted(event["option_ids"])
            for index, minion in enumerate(options):
                branch = game.copy()
                assert branch.legal_mask(0)[30+index]
                branch.step(0,30+index)
                new = json.loads(branch.state_json())["players"][0]["hand"][-1]["item"]["Minion"]
                assert new["card"] == minion["card"] and new["atk"] == new["hp"] == 20
                assert new["golden"] == offered[index].endswith("_G")
                choices[offered[index]] += 1
        assert matched > 0 and set(choices) == set(cards)
        tested.append(dict(successor=event["successor"],seed_count=256,legal_pick_branches=sum(choices.values()),
                           offers_with_same_unordered_three_as_client=matched,
                           all_prior_card_ids_exercised=True,all_picked_stats=[20,20]))
    assert len(tested) == 2
    return dict(status="PASS_FOR_TWO_ORDINARY_THIEF_CASES",build=t.game_version(),native=t.build_info()["source_hash"],
                native_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),seeds=[771000000,771000255],
                mechanism="Seeded recruit fixture with client-observed previous-warband IDs and an injected spell in hand. Native legal Play and Choose actions only. Initial stats and keywords set to neutral for this effect.",
                scope="Tests conditional post-cast behavior, card identity, Golden and recipient stats. Does not estimate live offer odds or test server-side cross-account storage, price, Master Thief, or ordinary Thief offer eligibility below six minions.",cases=tested)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    result=verify(args.receipt)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["status"])
