"""Read displayed recruit command families in 258741 recorder option menus from training sources."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

from hearthstone.enums import OptionType
from lxml import etree

from check_stage3_replay_view import DATA, ROOT, sha, source_header
from read_firestone_season15 import number


BUTTONS = {"TB_BaconShop_8p_Reroll_Button":"refresh", "TB_BaconShopLockAll_Button":"freeze",
           "TB_BaconShop_DragBuy":"buy_minion", "TB_BaconShop_DragBuy_Spell":"buy_spell",
           "TB_BaconShop_DragSell":"sell", **{f"TB_BaconShopTechUp0{i}_Button":"upgrade" for i in range(2,8)}}


class Menus:
    def __init__(self):
        self.stack = []
        self.entities = {}
        self.menu = {}
        self.counts = Counter()
        self.buttons = {k:Counter() for k in ("end_turn",*sorted(set(BUTTONS.values())))}

    def doctype(self,*args):
        raise ValueError("DTD forbidden")

    def start(self,tag,attrs):
        parent = self.stack[-1] if self.stack else None
        self.stack.append(tag)
        if tag == "GameEntity":
            self.entities.clear()
        elif tag in ("FullEntity","ShowEntity","ChangeEntity") and parent in ("Block","Game"):
            eid = number(attrs.get("id") or attrs.get("entity"))
            card = attrs.get("cardID")
            if card in BUTTONS:
                self.entities[eid] = BUTTONS[card]
            elif card or tag in ("FullEntity","ChangeEntity"):
                self.entities.pop(eid,None)
        elif tag == "Options" and parent in ("Game","Block"):
            self.menu = {}
        elif tag == "Option" and parent == "Options":
            kind = number(attrs["type"])
            family = ("end_turn" if kind == OptionType.END_TURN else
                      self.entities.get(number(attrs["entity"])) if kind == OptionType.POWER else None)
            if family:
                error = attrs.get("error")
                status = "no_error" if error == "-1" else "unknown" if error is None else "error_present"
                self.menu.setdefault(family,set()).add(status)

    def end(self,tag):
        self.stack.pop()
        if tag == "Options":
            self.counts["all_menus"] += 1
            for family,statuses in self.menu.items():
                counts = self.buttons[family]
                counts["present_menus"] += 1
                for status in statuses:
                    counts[status] += 1
            if {"refresh","freeze"} <= self.menu.keys():
                self.counts["both_shop_buttons"] += 1
                self.counts["both_buttons_end_turn_no_error"] += int("no_error" in self.menu.get("end_turn",()))

    def data(self,unused):
        pass

    def close(self):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT/"results/curriculum-37.2/stage3/action-offers.json")
    args = parser.parse_args()
    train_path = DATA/"firestone-258741/train.json"
    release = json.loads((ROOT/"results/diagnosis-37.2/opponents/firestone-258741/release.json").read_bytes())
    if sha(train_path) != release["roles"]["train"]["sha256"]:
        raise ValueError("Frozen training source mismatch")
    allowed = set(json.loads(train_path.read_bytes())["source_games"])
    counts, buttons = Counter(), {}
    seen = set()
    for path in sorted(args.xml.glob("*.xml")):
        src = source_header(path)
        if src not in allowed:
            continue
        if src in seen:
            raise ValueError("Repeated training source")
        seen.add(src)
        menus = Menus()
        scan = etree.XMLParser(target=menus,no_network=True,resolve_entities=False,load_dtd=False,
                               huge_tree=False,recover=False)
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(262144),b""):
                scan.feed(chunk)
        scan.close()
        counts.update(menus.counts)
        for family,c in menus.buttons.items():
            buttons.setdefault(family,Counter()).update(c)
    if seen != allowed or counts["all_menus"] != 12160:
        raise ValueError("Client menu coverage differs from independently counted Options elements")
    result = dict(build=258741, mode="ordinary solo", training_sources=len(seen), counts=dict(counts),
                  client_root_option_families=buttons, client_button_ids=BUTTONS, train_sha256=sha(train_path),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  error_semantics="no_error counts raw error=-1. An option with targets may require a particular legal target. Several buy rows can coexist in the same menu.",
                  scope="Recorder-side client command menus. A direct player edit or replay of the same full decision state and the mapped 245-bit native vector would be needed for exact mask equality. The simulator additionally imposes a 50-action limit and a history filter.")
    if args.out.exists() and json.loads(args.out.read_bytes())!=result:
        raise ValueError("Existing report differs")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    main()
