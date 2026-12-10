"""Check live Timewarp menu and purchase witnesses using only admitted new training XMLs."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".local/share/heartstone-37.2"
MASTER, THIEF = "BG34_Treasure_902", "BG34_Treasure_966"
SPELLS = (MASTER, THIEF)
ENCHANT = MASTER + "e"
MARKET = "BG34_BlackMarket"
SKIP = MARKET + "_Skip"
ENTITIES = {"GameEntity", "Player", "FullEntity", "ShowEntity", "ChangeEntity"}
WATCH = {"45", "47", "49", "50", "44"}
BUILD = ("258741", "23", "3459")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=1)
def card_types():
    return {c["id"]: c.get("type") for c in json.loads((DATA / "inputs/258741-en.json").read_bytes())}


class Scan:
    """Event indices and public card identities suffice; names and outcomes are never collected."""

    def __init__(self):
        self.stack = []
        self.i = self.epoch = self.turn = 0
        self.snapshot_game_tags = True
        self.source = self.game = self.main_id = self.controller = None
        self.cards = {}
        self.tags = {}
        self.last_menu = {}
        self.watched = set()
        self.markets, self.discovers = [], []
        self.market_selections = []
        self.plays, self.transfers = {}, {}
        self.hand_pending = {}
        self.direct = Counter()
        self.max_turn = 0
        self.option_menus = self.general_choices = 0
        self.standard_header = False

    def doctype(self, *_):
        raise ValueError("DOCTYPE forbidden")

    def data(self, _):
        pass

    def tag(self, entity, tag, value):
        if entity == self.game and tag == "20":
            self.turn = int(value)
            self.max_turn = max(self.max_turn, self.turn)
        if tag not in WATCH:
            return
        state = self.tags.setdefault(entity, {})
        state[tag] = value
        if entity not in self.watched:
            return
        key = (self.epoch, entity)
        if state.get("49") == "3" and self.controller is not None and state.get("50") == self.controller:
            if key not in self.transfers:
                self.transfers[key] = {"entry": self.i, "raw_turn": self.turn}
                self.hand_pending[entity] = key
            if entity in self.hand_pending:
                self.set_hand_stats(entity)
        elif tag == "49" and value != "3":
            self.hand_pending.pop(entity, None)

    def set_hand_stats(self, entity):
        state = self.tags.get(entity, {})
        if "45" in state and "47" in state:
            self.transfers[self.hand_pending[entity]]["stats"] = [
                int(state["47"]), int(state["45"]) - int(state.get("44", 0))]

    def start(self, name, attrs):
        self.i += 1
        parent, context = self.stack[-1] if self.stack else (None, None)
        obj = None
        if parent is None:
            if name != "HSReplay":
                raise ValueError("Unexpected XML root")
        elif not ((parent == "HSReplay" and name == "Game")
                  or (parent in {"Game", "Block"} and name in ENTITIES | {"Block", "Options", "Choices", "ChosenEntities", "TagChange"})
                  or (parent in ENTITIES and name == "Tag")
                  or (parent in {"Choices", "ChosenEntities"} and name == "Choice")):
            self.stack.append(("", None))
            return
        if name == "Game":
            if self.source or tuple(attrs.get(k) for k in ("buildNumber", "gameType", "scenarioID")) != BUILD:
                raise ValueError("Multiple games or wrong build/mode/scenario")
            seed = int(attrs["gameSeed"])
            self.standard_header = set(attrs) == {"buildNumber","formatType","gameSeed","gameType","scenarioID","ts","type"}
            self.source = "fs-" + hashlib.sha256(f"heartstone/firestone/258741/{seed}".encode()).hexdigest()[:24]
        elif name in ENTITIES and parent in {"Game", "Block"}:
            obj = attrs.get("id") or attrs.get("entity")
            if name == "GameEntity":
                self.epoch += 1
                self.game = obj
                self.turn = 0
                self.snapshot_game_tags = True
                self.cards.clear()
                self.tags.clear()
                self.watched.clear()
                self.last_menu.clear()
                self.hand_pending.clear()
            if name == "Player" and attrs.get("isMainPlayer") == "true":
                if self.main_id and (self.main_id, self.controller) != (obj, attrs["playerID"]):
                    raise ValueError("Recorder mapping changed")
                self.main_id, self.controller = obj, attrs["playerID"]
            card = attrs.get("cardID")
            if card:
                if card in (*SPELLS, ENCHANT):
                    self.direct[card] += 1
                if card in card_types():
                    self.cards[obj] = card
                else:
                    self.cards.pop(obj, None)
        elif name == "Tag" and parent in ENTITIES and context is not None:
            # Reconnects may inline both players' serialized records as direct Tag
            # children of GameEntity. CARDTYPE starts each of these records.
            if parent == "GameEntity" and attrs["tag"] == "202":
                self.snapshot_game_tags = attrs["value"] == "1"
            if parent != "GameEntity" or self.snapshot_game_tags:
                self.tag(context, attrs["tag"], attrs["value"])
        elif name == "TagChange" and parent in {"Game", "Block"}:
            self.tag(attrs["entity"], attrs["tag"], attrs["value"])
        elif name == "Options" and parent in {"Game", "Block"}:
            self.option_menus += 1
            self.hand_pending.clear()
        elif name == "Block" and parent in {"Game", "Block"} and attrs.get("type") == "7":
            eid = attrs.get("entity")
            if self.cards.get(eid) in SPELLS:
                self.plays[self.epoch, eid] = self.i
        elif name in {"Choices", "ChosenEntities"} and parent in {"Game", "Block"}:
            obj = dict(owner=attrs.get("playerID"), start=self.i, raw=self.turn, epoch=self.epoch,
                       source=attrs.get("source"), typ=attrs.get("type"), cards=[])
            if name == "Choices":
                self.general_choices += 1
        elif name == "Choice" and parent in {"Choices", "ChosenEntities"} and context is not None:
            context["cards"].append((int(attrs.get("index", 0)), attrs.get("entity")))
        self.stack.append((name, obj))

    def end(self, name):
        accepted, obj = self.stack.pop()
        if accepted != name or name not in {"Choices", "ChosenEntities"} or obj is None or self.main_id is None:
            return
        if obj["owner"] != self.main_id:
            return
        items = [eid for _, eid in sorted(obj["cards"])]
        if name == "ChosenEntities":
            menu = self.last_menu.get(obj["owner"])
            if menu and len(items) == 1 and items[0] in menu["items"]:
                menu["pick"] = (items[0], self.i)
            return
        source = self.cards.get(obj["source"])
        self.last_menu.pop(obj["owner"], None)
        if source not in (*SPELLS, MARKET) or obj["typ"] != "2" or not items or len(set(items)) != len(items):
            return
        options = [self.cards.get(e) for e in items]
        menu = dict(epoch=self.epoch, source_card=source, actor=obj["source"], start=obj["start"],
                    raw=self.turn, items=dict(zip(items, options)), pick=None)
        self.last_menu[obj["owner"]] = menu
        if source == MARKET:
            merchandise = [c for c in options if c != SKIP]
            if self.turn in (11, 17) and len(merchandise) == 5 and options.count(SKIP) <= 1 and all(merchandise):
                self.markets.append(menu)
            if any(c in SPELLS for c in merchandise):
                self.market_selections.append(menu)
            self.watched.update(e for e, c in menu["items"].items() if c in SPELLS)
        else:
            self.discovers.append(menu)
            self.watched.update(items)

    def close(self):
        if not self.source or self.main_id is None:
            raise ValueError("Missing verified recorder")

    def result(self):
        markets = {}
        for m in self.markets:
            cards = tuple(c for c in m["items"].values() if c != SKIP)
            key = m["raw"], cards
            markets.setdefault(key, []).append(m)
        counts = Counter()
        witnesses = []
        for (raw, cards), repeats in markets.items():
            turn = (raw + 1) // 2
            counts[f"turn_{turn}_complete"] += 1
            for c in SPELLS:
                if c not in cards:
                    continue
                counts[f"turn_{turn}_offered_{c}"] += 1
                for menu in repeats:
                    # A later reduced menu may select the same entity; the initial offer alone proves supply.
                    matches = [m for m in self.market_selections if m["epoch"] == menu["epoch"]
                               and m["raw"] == raw and m["start"] >= menu["start"] and m.get("pick")
                               and menu["items"].get(m["pick"][0]) == c]
                    proof = dict(card=c, round=turn, initial_menu_event=menu["start"], ordered_menu=list(cards))
                    if matches:
                        selected = min(matches, key=lambda m: m["pick"][1])
                        eid, i = selected["pick"]
                        key = (menu["epoch"], eid)
                        proof["market_pick_event"] = i
                        if key in self.transfers and self.transfers[key]["entry"] >= i:
                            proof["spell_to_hand_event"] = self.transfers[key]["entry"]
                        if key in self.plays and self.plays[key] > i:
                            proof["spell_play_event"] = self.plays[key]
                        self.join_discover(proof, key)
                    if not any(p == proof for p in witnesses):
                        witnesses.append(proof)
        discoveries = []
        for m in self.discovers:
            row = dict(card=m["source_card"], scope="observed spell-sourced palette")
            self.join_discover(row, (m["epoch"], m["actor"]), only=m)
            discoveries.append(row)
        partial_mentions = []
        for menu in self.market_selections:
            if menu in self.markets:
                continue
            for eid, card in menu["items"].items():
                if card in SPELLS:
                    partial_mentions.append(dict(card=card, event=menu["start"], raw_turn=menu["raw"],
                                                 option_count=len(menu["items"]), selected=bool(menu["pick"] and menu["pick"][0]==eid)))
        return dict(source=self.source, counts=dict(counts), reached_major=self.max_turn >= 17,
                    standard_current_lobby_header=self.standard_header,
                    spell_or_enchantment_entities=dict(self.direct), witnesses=witnesses,
                    target_in_other_market_palettes=partial_mentions, spell_discover_events=discoveries, operation_menus=self.option_menus,
                    choices_packets=self.general_choices)

    def join_discover(self, proof, key, only=None):
        menus = [only] if only is not None else self.discovers
        for m in menus:
            if (m["epoch"], m["actor"]) != key or m["start"] <= proof.get("spell_play_event", 0):
                continue
            ordered = list(m["items"].values())
            if len(ordered) != 3 or any(card_types().get(c) != "MINION" for c in ordered):
                continue
            proof["discover_event"] = m["start"]
            proof["options"] = ordered
            if m["pick"]:
                eid, i = m["pick"]
                proof["discover_pick_event"] = i
                proof["selected"] = m["items"][eid]
                transfer = self.transfers.get((m["epoch"], eid))
                if transfer and transfer["entry"] >= i:
                    proof["minion_to_hand_event"] = transfer["entry"]
                    proof["stats_by_next_options"] = transfer.get("stats")
            return


def parse(task):
    path, digest, source = task
    scan = Scan()
    parser = etree.XMLParser(target=scan, no_network=True, resolve_entities=False, load_dtd=False,
                             huge_tree=False, recover=False)
    with Path(path).open("rb") as handle:
        actual = hashlib.sha256()
        for part in iter(lambda: handle.read(262144), b""):
            actual.update(part)
            parser.feed(part)
    parser.close()
    if actual.hexdigest() != digest or source != scan.source:
        raise ValueError("Training XML digest or source differs from assignment")
    result = scan.result()
    if result["witnesses"]:
        verify_positive_menus(path, result["witnesses"])
    return result


def verify_positive_menus(path, witnesses):
    """Read the same positive menus by independent DOM traversal and backwards entity lookup."""
    doc = etree.parse(str(path), etree.XMLParser(no_network=True, resolve_entities=False,
                                               load_dtd=False, huge_tree=False, recover=False))
    if doc.docinfo.doctype:
        raise ValueError("Unexpected DTD in previously validated input")
    positive = {w["initial_menu_event"]:w for w in witnesses}
    mapping = {}
    turn = None
    ge = owner = None
    numbered = ((n,w) for n,w in enumerate((e for e in doc.iter() if isinstance(e.tag,str)), 1))
    checked = set()
    seen = {}
    for n, el in numbered:
        if el.tag == "GameEntity":
            ge = el.get("id")
            mapping = {}
            # Only the first CARDTYPE group is the game. Some dumps concatenate players.
            own = el.xpath("Tag[@tag='20' and not(preceding-sibling::Tag[@tag='202' and @value='2'])]")
            if len(own)>1:
                raise ValueError("Ambiguous reconnect game turn")
            turn = int(own[0].get("value")) if own else None
        elif el.tag == "Player" and el.get("isMainPlayer")=="true":
            owner = el.get("id")
        elif el.tag == "TagChange" and el.get("entity") == ge and el.get("tag") == "20":
            turn = int(el.get("value"))
        elif el.tag in {"FullEntity","ChangeEntity","ShowEntity"} and el.get("cardID"):
            mapping[el.get("id") or el.get("entity")] = el.get("cardID")
        if n in positive:
            w = positive[n]
            assert el.tag == "Choices" and el.get("type") == "2" and el.get("playerID") == owner
            assert mapping.get(el.get("source")) == MARKET and turn == 2*w["round"]-1
            options = sorted(el.findall("Choice"), key=lambda e:int(e.get("index")))
            ids = [mapping[e.get("entity")] for e in options]
            assert [c for c in ids if c != SKIP] == w["ordered_menu"] and w["card"] in ids
            seen[n] = {e.get("entity") for e in options if mapping[e.get("entity")]==w["card"]}
            checked.add(n)
        for w in witnesses:
            if n == w.get("market_pick_event"):
                assert el.tag == "Choice" and el.getparent().tag == "ChosenEntities"
                assert el.get("entity") in seen[w["initial_menu_event"]]
            if n == w.get("spell_play_event"):
                assert el.tag == "Block" and el.get("type") == "7" and mapping[el.get("entity")]==w["card"]
            if n == w.get("spell_to_hand_event"):
                assert el.tag == "TagChange" and (el.get("tag"),el.get("value")) == ("49","3")
                assert el.get("entity") in seen[w["initial_menu_event"]]
            if n == w.get("discover_event"):
                assert el.tag == "Choices" and el.get("type") == "2" and mapping[el.get("source")]==w["card"]
                ordered = [k.get("entity") for k in sorted(el.findall("Choice"), key=lambda e:int(e.get("index")))]
                assert len(ordered) == len(set(ordered)) == 3 and w["options"] == [mapping[k] for k in ordered]
                w["distinct_discover_entities"] = len(set(ordered))
            if n == w.get("discover_pick_event"):
                assert el.tag == "Choice" and el.getparent().tag == "ChosenEntities"
                assert mapping[el.get("entity")] == w["selected"]
            if n == w.get("minion_to_hand_event"):
                assert el.tag == "TagChange" and (el.get("tag"),el.get("value")) == ("49","3")
                assert mapping[el.get("entity")] == w["selected"]
    if checked != set(positive):
        raise ValueError("Incomplete independent DOM verification")


def main():
    cl = ArgumentParser(description=__doc__)
    cl.add_argument("--xml", required=True, type=Path)
    cl.add_argument("--train-paths", required=True, type=Path, help="Local train-role digest-to-file mapping")
    cl.add_argument("--roles", required=True, type=Path)
    cl.add_argument("--admitted-train", required=True, type=Path, help="Content-checked release train.json")
    cl.add_argument("--release", required=True, type=Path, help="Verified bank release receipt")
    cl.add_argument("--out", type=Path, required=True)
    cl.add_argument("--workers", type=int, default=3)
    args = cl.parse_args()
    roles, bank = json.loads(args.roles.read_bytes()), json.loads(args.admitted_train.read_bytes())
    release = json.loads(args.release.read_bytes())
    if (bank["role"] != "train" or bank["build"] != 258741 or sha(args.roles) != release["roles_sha256"]
            or sha(args.admitted_train) != release["roles"]["train"]["sha256"]):
        raise ValueError("Expected only the admitted Firestone training bank")
    ids = set(bank["source_games"])
    allow = {r["sha256"]:r["source_game"] for r in roles["files"] if r["role"] == "train" and r["source_game"] in ids}
    if not ids or set(allow.values()) != ids or len(allow) != len(ids):
        raise ValueError("Ambiguous or unassigned training source")
    tasks = []
    mapping = json.loads(args.train_paths.read_bytes())
    if set(mapping) != {r["sha256"] for r in roles["files"] if r["role"] == "train"}:
        raise ValueError("Private paths do not match the frozen training role")
    for key, source in sorted(allow.items()):
        path = Path(mapping[key]).resolve(strict=True)
        if not path.is_relative_to(args.xml.resolve(strict=True)) or path.suffix.lower() != ".xml":
            raise ValueError("Training source outside frozen XML directory")
        tasks.append((str(path), key, source))
    if len({t[0] for t in tasks}) != len(allow):
        raise ValueError("Admitted training files missing or duplicated")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = sorted(pool.map(parse, tasks), key=lambda r:r["source"])
    totals, sources = Counter(), Counter()
    for r in rows:
        totals.update(r["counts"])
        sources.update(r["counts"].keys())
    report = dict(build=258741, ordinary_solo_scenario=3459, roles_sha256=sha(args.roles),
                  admitted_train_sha256=sha(args.admitted_train), scanner_sha256=sha(Path(__file__)),
                  new_training_sources=len(rows), unique_menus=dict(totals), source_games=dict(sources),
                  decision="Eligibility and previous-warband boundaries require a verified predecessor or explicit live eligibility evidence.",
                  scope="Content-approved new training XMLs only. Timewarp type-2 menus owned by the recorder, five resolved distinct merchandise entity IDs on raw TURN 11/17, recognized by the market source. Repeats with identical ordered card sequence collapse within game and turn. Earlier or later reduced palettes may confirm purchases.",
                  predecessor_evidence="A common recorder, export order and time of day alone do not establish immediate consecutive live games.",
                  sources_with_only_current_lobby_header=sum(r["standard_current_lobby_header"] for r in rows),
                  stage3=dict(xml_client_options=sum(r["operation_menus"] for r in rows),
                              xml_choices_packets=sum(r["choices_packets"] for r in rows),
                              scope="Protocol option data only. XMLs do not establish the rendering of opponent hover tooltips."),
                  by_source=rows)
    raw = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists() and args.out.read_bytes() != raw:
        raise ValueError("Existing supply audit differs")
    if not args.out.exists():
        args.out.write_bytes(raw)
    print(json.dumps(dict(games=len(rows), menus=totals, sources=sources)))


if __name__ == "__main__":
    main()
