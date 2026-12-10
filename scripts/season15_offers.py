"""Extract complete Timewarp offers from the client's choice protocol, without player data."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def scan(file):
    offers = set()
    bought_investment, funded_major = set(), set()
    game = turn = 0
    selection = None
    controller = None
    build = mode = None
    buttons = 0
    for line in file.open("rb"):
        if b"GameState.DebugPrintGame() - " in line:
            key, _, value = line.rstrip().split(b" - ", 1)[1].partition(b"=")
            if key == b"BuildNumber":
                build = value
            elif key == b"GameType":
                mode = value
        elif b"GameState.DebugPrintPower()" in line:
            if b" - CREATE_GAME" in line:
                game += 1
                turn = 0
                selection = None
                build = mode = None
            if b"Entity=GameEntity tag=TURN value=" in line:
                turn = int(line.split(b"tag=TURN value=")[1].split()[0])
        elif b"GameState.DebugPrintOptions()" in line and b"cardId=BG36_Button_DarkGift " in line:
            buttons += 1
        elif b"GameState.DebugPrintEntitiesChosen()" in line and b"cardId=BG34_Treasure_300 " in line:
            buyer = re.search(rb"player=(\d+)\]", line)
            if buyer and (turn + 1) // 2 == 6:
                bought_investment.add((game, buyer[1]))
        elif (build == b"258741" and mode == b"GT_BATTLEGROUNDS"
              and b"GameState.DebugPrintEntityChoices()" in line):
            if b"ChoiceType=" in line:
                selection = None
            elif b"Source=" in line:
                selection = [] if b"cardId=BG34_BlackMarket " in line else None
                controller = re.search(rb"player=(\d+)\]", line)
            elif selection is not None and b"Entities[" in line:
                match = re.search(rb"cardId=(\w+)",line)
                if match and match[1] != b"BG34_BlackMarket_Skip":
                    selection.append(match[1].decode())
                    if len(selection) == 5:
                        visit_turn = (turn + 1) // 2
                        offers.add((game,visit_turn,tuple(selection)))
                        if visit_turn == 9 and controller and (game, controller[1]) in bought_investment:
                            funded_major.add(tuple(selection))
    return sorted(offers), buttons, funded_major


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release",type=Path)
    ap.add_argument("logs",nargs="+",type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args = ap.parse_args()
    cards = {c["id"]: c for c in json.loads(args.release.read_bytes())}
    observations, previous, current = [], 0, 0
    seen = set()
    funded = set()
    for path in args.logs:
        offers, buttons, after_investment = scan(path)
        funded.update(after_investment)
        if not offers:
            previous += buttons
            continue
        current += buttons
        # Reconnects replay earlier choices. Use the full ordered tuple as its
        # fingerprint; a previously captured turn is preferable to an unknown one.
        for _, turn, ids in sorted(offers,key=lambda x:x[1]==0):
            if ids in seen:
                continue
            seen.add(ids)
            options = [cards[i] for i in ids]
            observations.append(dict(turn=turn,cards=ids,costs=[c["cost"] for c in options],
                           tiers=[c["techLevel"] for c in options],
                           minions=sum(c["type"]=="MINION" for c in options)))
    summary = dict(client_build=258741,mode="solo",visits=len(observations),turns=dict(Counter(x["turn"] for x in observations)),
                   minion_counts=dict(Counter(x["minions"] for x in observations)),
                   cost_shapes=dict(Counter(",".join(map(str,x["costs"])) for x in observations)),
                   minor_menus_offering_investment=sum(x["turn"]==6 and "BG34_Treasure_300" in x["cards"] for x in observations),
                   major_menus_after_confirmed_investment_purchase=len(funded),
                   master_thief_in_those_major_menus=sum("BG34_Treasure_902" in ids for ids in funded),
                   gift_button_options_in_timewarp_sessions=current,
                   gift_button_options_in_other_sessions=previous,offers=observations)
    args.out.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in summary.items() if k!="offers"})


if __name__ == "__main__":
    main()
