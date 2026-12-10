"""Measure the recorder's ordinary recruitment actions in the frozen Firestone training split."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from lxml import etree

from read_firestone_season15 import HOME_DATA


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results/diagnosis-37.2/opponents/firestone-258741"
BUY = {"TB_BaconShop_DragBuy": "minion", "TB_BaconShop_DragBuy_Spell": "spell"}
CARD_TYPES = {"minion": "4", "spell": "42"}
STATE_TAGS = {"49", "50", "202", "1377"}  # zone, controller, card type, tavern tier
ENTITY_NODES = {"GameEntity", "Player", "FullEntity", "ShowEntity", "ChangeEntity"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Recruitment:
    def __init__(self, source, allowed_cards):
        self.source = source
        self.allowed_cards = allowed_cards
        self.header = False
        self.segments = 0
        self.stack = []
        self.blocks = []
        self.cards = {}
        self.state = defaultdict(dict)
        self.game = self.recorder = self.owner = self.turn = None
        self.round = None
        self.completed = {}
        self.ambiguous = set()
        self.rejected = Counter()

    def doctype(self, *args):
        raise ValueError("DTD is forbidden")

    def data(self, text):
        pass

    def close(self):
        if not self.header or not self.segments or not self.owner:
            raise ValueError("Missing recorder or game header")

    def transition(self, raw_turn):
        if raw_turn == self.turn:
            return
        if self.round is not None:
            t = self.round["turn"]
            if raw_turn == 2 * t:
                tier = self.state[self.recorder].get("1377")
                if tier in {"1", "2", "3", "4", "5", "6", "7"}:
                    self.round["end"] = int(tier)
                    if t in self.completed and self.completed[t] != self.round:
                        self.ambiguous.add(t)
                        self.completed.pop(t)
                        self.rejected["conflicting_repeated_complete_round"] += 1
                    elif t not in self.ambiguous:
                        self.completed[t] = self.round
                else:
                    self.rejected["missing_end_tier"] += 1
            else:
                self.rejected["missing_immediate_combat_transition"] += 1
        self.round = None
        self.turn = raw_turn
        if raw_turn % 2 == 1 and raw_turn > 0 and self.recorder:
            tier = self.state[self.recorder].get("1377")
            if tier in {"1", "2", "3", "4", "5", "6", "7"}:
                self.round = dict(turn=(raw_turn + 1) // 2, start=int(tier), end=None,
                                  raised=False, buttons=Counter(), receipts=Counter(), bought=set(),
                                  offered=set(), options=0, rolls=0)
            else:
                self.rejected["missing_start_tier"] += 1

    def shop_target(self, eid, kind):
        state = self.state.get(eid, {})
        return (eid is not None and self.owner is not None
                and state.get("50") == str(int(self.owner) + 8) and state.get("49") == "1"
                and state.get("202") == CARD_TYPES[kind] and self.cards.get(eid) in self.allowed_cards)

    def track(self, eid, tag, value):
        if eid is None:
            return
        if eid == self.game and tag == "20":
            self.transition(int(value))
            return
        if tag not in STATE_TAGS:
            return
        state = self.state[eid]
        old = state.get(tag)
        state[tag] = value
        if self.round is None:
            return
        if eid == self.recorder and tag == "1377" and old is not None and int(value) > int(old):
            self.round["raised"] = True
        if tag in {"49", "50"} and state.get("49") == "3" and state.get("50") == self.owner:
            for buy in reversed(self.blocks):
                if buy and buy["target"] == eid:
                    buy["received"] = True
                    break

    def start(self, name, attrs):
        parent, context = self.stack[-1] if self.stack else ("", None)
        obj = None
        if name == "Game":
            if self.header or (attrs.get("buildNumber"), attrs.get("gameType"), attrs.get("scenarioID")) != ("258741", "23", "3459"):
                raise ValueError("Unexpected build, mode, scenario or duplicate Game")
            seed = int(attrs["gameSeed"])
            source = "fs-" + hashlib.sha256(f"heartstone/firestone/258741/{seed}".encode()).hexdigest()[:24]
            if source != self.source:
                raise ValueError("XML header does not match the frozen training source")
            self.header = True
        elif name == "GameEntity" and parent == "Game":
            self.segments += 1
            if self.round is not None:
                self.rejected["reconnect_during_recruitment"] += 1
            if self.game is not None and self.game != attrs["id"]:
                raise ValueError("GameEntity identity changed on reconnect")
            self.round = None
            self.turn = None
            self.state.clear()
            self.cards.clear()
            self.game = attrs["id"]
        if self.game is not None:
            if name in ENTITY_NODES:
                obj = attrs.get("id", attrs.get("entity"))
                if name == "Player" and attrs.get("isMainPlayer") == "true":
                    if self.recorder and (obj, attrs["playerID"]) != (self.recorder, self.owner):
                        raise ValueError("Recorder identity changed within a source")
                    self.recorder, self.owner = obj, attrs["playerID"]
                if attrs.get("cardID"):
                    self.cards[obj] = attrs["cardID"]
                if name == "FullEntity":
                    self.state.pop(obj, None)
            elif name == "Tag" and parent in ENTITY_NODES:
                if parent == "GameEntity" and attrs["tag"] == "20":
                    self.turn = int(attrs["value"])  # Snapshot of an existing phase, not a recruitment start.
                elif attrs["tag"] in STATE_TAGS:
                    self.track(context, attrs["tag"], attrs["value"])
            elif name == "TagChange" and parent in {"Game", "Block"}:
                self.track(attrs.get("entity"), attrs["tag"], attrs["value"])
            elif name == "HideEntity" and parent in {"Game", "Block"} and attrs.get("zone"):
                self.track(attrs.get("entity"), "49", attrs["zone"])
            elif name == "Options" and self.round is not None:
                self.round["options"] += 1
            elif name in {"Option", "Block"} and self.round is not None:
                eid = attrs.get("entity")
                card = self.cards.get(eid)
                if self.state.get(eid, {}).get("50") == self.owner:
                    if name == "Option" and parent == "Options" and attrs.get("error") == "-1":
                        obj = BUY.get(card)
                    if name == "Block" and attrs.get("type") == "7":
                        if card in BUY:
                            kind, target = BUY[card], attrs.get("target")
                            self.round["buttons"][kind] += 1
                            if self.shop_target(target, kind):
                                obj = dict(kind=kind, target=target, card=self.cards[target], received=False)
                        elif card == "TB_BaconShop_8p_Reroll_Button":
                            self.round["rolls"] += 1
            elif (name == "Target" and parent == "Option" and context in CARD_TYPES
                  and self.round is not None and attrs.get("error", "-1") == "-1"):
                eid = attrs.get("entity")
                if self.shop_target(eid, context):
                    self.round["offered"].add((context, eid, self.cards[eid]))
        if name == "Block":
            self.blocks.append(obj)
        self.stack.append((name, obj))

    def end(self, name):
        _, obj = self.stack.pop()
        if name == "Block":
            self.blocks.pop()
            if obj and obj["received"] and self.round is not None:
                self.round["receipts"][obj["kind"]] += 1
                self.round["bought"].add((obj["kind"], obj["target"], obj["card"]))


def measure(raw_folder, bank):
    release = json.loads((RELEASE / "release.json").read_bytes())
    role = release["roles"]["train"]
    if digest(bank) != role["sha256"]:
        raise ValueError("Training bank changed")
    manifest = json.loads(bank.read_bytes())
    if manifest["role"] != "train" or manifest["build"] != 258741:
        raise ValueError("Not the 258741 training partition")
    train = set(manifest["source_games"])
    identity = json.loads((RELEASE / "source-overlap.json").read_bytes())
    expected = {g["xml_sha256"][0]: g["source_game"] for g in identity["groups"] if g["source_game"] in train}
    if set(expected.values()) != train or len(train) != role["source_games"]:
        raise ValueError("Training split identity mismatch")
    public = json.loads((HOME_DATA / "inputs/258741-en.json").read_bytes())
    allowed = {card["id"] for card in public}
    found, turn_sources, rejected = set(), defaultdict(list), Counter()
    segments = Counter()
    for path in sorted(raw_folder.glob("*.xml")):
        source = expected.get(digest(path))
        if source is None:
            continue
        if source in found:
            raise ValueError("Duplicated approved training XML")
        decoder = Recruitment(source, allowed)
        parser = etree.XMLParser(target=decoder, resolve_entities=False, load_dtd=False, no_network=True)
        etree.parse(str(path), parser)
        segments[decoder.segments] += 1
        rejected.update(decoder.rejected)
        found.add(source)
        for turn, row in decoder.completed.items():
            turn_sources[turn].append(row)
    if found != train:
        raise ValueError(f"Missing {len(train-found)} approved training sources")
    by_turn, cards = {}, defaultdict(Counter)
    for turn in range(6, 13):
        rows = turn_sources[turn]
        if not rows:
            raise ValueError(f"No complete training rounds for turn {turn}")
        observed = [r for r in rows if r["options"]]
        counts = dict(complete_recorder_rounds=len(rows),
                      start_tier_histogram=Counter(r["start"] for r in rows),
                      end_tier_histogram=Counter(r["end"] for r in rows),
                      rounds_with_tier_increase=sum(r["raised"] for r in rows),
                      rounds_with_positive_net_tier_change=sum(r["end"] > r["start"] for r in rows),
                      rounds_with_options=len(observed), ordinary_reroll_button_plays=sum(r["rolls"] for r in rows))
        for kind in CARD_TYPES:
            attempts = sum(r["buttons"][kind] for r in rows)
            purchases = sum(r["receipts"][kind] for r in rows)
            offered = matched = unlisted = 0
            for r in observed:
                choices = {key for key in r["offered"] if key[0] == kind}
                bought = {key for key in r["bought"] if key[0] == kind}
                offered += len(choices)
                matched += len(choices & bought)
                unlisted += len(bought - choices)
                for choice in choices:
                    cards[(turn, kind, choice[2])].update(offers=1, bought=int(choice in bought))
            if not (matched <= offered and matched <= purchases <= attempts):
                raise ValueError("Inconsistent action and target counts")
            counts[kind] = dict(buy_button_plays=attempts, verified_hand_receipts=purchases,
                                distinct_logged_buy_targets=offered, matched_bought_targets=matched,
                                bought_targets_missing_from_logged_options=unlisted)
        by_turn[turn] = counts
    return dict(build=258741, mode="ordinary solo",role="training-diagnostics only",
                frozen_train_sha256=role["sha256"], source_set_sha256=role["source_set_sha256"],
                unique_recorder_games=len(found), segments_per_game_histogram=segments,
                scope="Complete observed odd recruitment TURN to immediately following even combat TURN. A reconnect discards the partial recruitment and all entity state. A resumed round requires freshly observed recorder tier. Conflicting repeated complete rounds are excluded; one recorder per source round.",
                purchases="Ordinary recorder PLAY of DragBuy or DragBuy_Spell. Proof requires target moving from the tavern into the recorder's hand inside the PLAY. Skills, discovers and Timewarp purchases are separate.",
                offers="Distinct (target entity, card ID, type) per round in logged error-free recorder buy-button options while the matching type is in the tavern. Bought means an observed transfer for that target in that round. Denominator excludes unlisted options and gift actions.",
                tier="Change of recorder Player entity's PLAYER_TECH_LEVEL while recruiting, including effects. Counts rounds with an increase, not coins spent on manual upgrade.",
                population="Winner-selected Firestone recorder perspectives; registered region, rating percentile, and hotfix unverified. Not evidence of top-10% or top-1% player behavior.",
                omitted_boundaries=rejected, by_turn=by_turn,
                per_card_turns=[dict(turn=t, kind=k, card=c, **v) for (t,k,c),v in sorted(cards.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=HOME_DATA / "firestone-258741/train.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.xml, args.bank)
    raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_bytes() != raw:
        raise SystemExit("Existing report differs; select a new output")
    if not args.out.exists():
        args.out.write_bytes(raw)
    print(f"Verified {result['unique_recorder_games']} training sources; {len(result['per_card_turns'])} card/turn/type rows")
