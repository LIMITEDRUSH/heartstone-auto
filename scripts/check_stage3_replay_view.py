"""Join display templates and recorder-visible combat setup packets on the frozen Firestone training split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch
from xml.parsers import expat

from lxml import etree

import read_firestone_season15 as replay


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/curriculum-37.2/stage3/replay-fields.json"
DATA = replay.HOME_DATA
T = replay.T
EXTRA = {2, 3, 4607, 4701}
SOURCE = "https://hearthstone.blizzard.com/en-us/news/24316976/"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_header(path):
    """Identify an eligible training source before decoding any game event."""
    class Header(Exception):
        pass

    def first(kind, attrs):
        if kind == "Game":
            build, seed = attrs["buildNumber"], attrs["gameSeed"]
            group = hashlib.sha256(f"heartstone/firestone/{build}/{seed}".encode()).hexdigest()[:24]
            raise Header(f"fs-{group}")

    def reject(*args):
        raise ValueError("DTD and external entities are forbidden")

    parser = expat.ParserCreate()
    parser.StartElementHandler = first
    parser.StartDoctypeDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4096), b""):
                parser.Parse(chunk, False)
    except Header as found:
        return found.args[0]
    raise ValueError("Unrecognized replay header")


def mission_templates(carddefs):
    missions = {}
    for _, node in etree.iterparse(str(carddefs), events=("end",), tag="Entity", resolve_entities=False,
                                   load_dtd=False, no_network=True):
        if node.find("./Tag[@enumID='4607'][@value='1']") is not None:
            description = node.findtext("./Tag[@enumID='184']/enUS", default="")
            text = re.sub("<[^>]+>", "", description).replace("_", " ")
            defaults = {k:int(t.get("value")) for k in ("2", "3") if
                        (t := node.find(f"./Tag[@enumID='{k}'][@value]")) is not None}
            missions[node.get("CardID")] = dict(
                placeholder_for_remaining=bool(re.search(r"\{0\}\s+left", text, re.I)),
                completed_text="done!" in text.lower(), card_default_script_values=defaults)
        node.clear()
    return missions


class DisplayRound(replay.Round):
    def finish_block(self, index):
        super().finish_block(index)
        if self.board:
            self.display = sorted(((card, tags.copy()) for card,tags in self.play.values()),
                                  key=lambda unit:unit[1][T.ZONE_POSITION])

    def result(self):
        row, reason = super().result()
        if row:
            row["display"] = self.display
        return row, reason


class PacketDecoder(replay.Decoder):
    def __init__(self):
        super().__init__()
        self.options = Counter()

    def start(self, kind, attrs):
        if self.nodes and self.nodes[-1] in ("Game", "Block") and kind in ("Options", "SendOption", "Choices"):
            self.options[kind] += 1
        super().start(kind, attrs)


def decoder_for(path):
    decoder = PacketDecoder()
    parser = etree.XMLParser(target=decoder, resolve_entities=False, load_dtd=False, no_network=True,
                             dtd_validation=False, attribute_defaults=False, huge_tree=False, recover=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(262144), b""):
            parser.feed(chunk)
    parser.close()
    return decoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    train_file = DATA / "firestone-258741/train.json"
    released = json.loads((ROOT / "results/diagnosis-37.2/opponents/firestone-258741/release.json").read_bytes())
    train = json.loads(train_file.read_bytes())
    train_sha = sha(train_file)
    if train_sha != released["roles"]["train"]["sha256"] or train["build"] != 258741 or train["role"] != "train":
        raise ValueError("Unverified training partition")
    sources = set(train["source_games"])
    selected = {(r["source_game"],r["turn"]):r for r in train["rows"]}
    if len(selected) != len(train["rows"]):
        raise ValueError("Duplicate training source-turn")
    defs = DATA / "inputs/CardDefs.Bacon.xml"
    templates = mission_templates(defs)
    seen = set()
    checked = set()
    tally, per_card = Counter(), {}
    menu_counts = {k:dict(events=0, games=0) for k in ("Options", "SendOption", "Choices")}
    hashes = []
    with patch.object(replay, "FIELDS", replay.FIELDS | EXTRA), patch.object(replay, "Round", DisplayRound):
        for path in sorted(args.xml.glob("*.xml")):
            src = source_header(path)
            if src not in sources:
                continue
            if src in seen:
                raise ValueError("Repeated training XML")
            seen.add(src)
            hashes.append(sha(path))
            decoder = decoder_for(path)
            if decoder.game != (src, 23):
                raise ValueError("Source or mode mismatch")
            for k, info in menu_counts.items():
                info["events"] += decoder.options[k]
                info["games"] += int(decoder.options[k] > 0)
            for turn,candidates in decoder.rounds.items():
                expected = selected.get((src,turn))
                if expected is None:
                    continue
                checked.add((src,turn))
                if len(candidates) != 1:
                    tally["reconnected_rows_excluded_from_tag_counts"] += 1
                    continue
                row, _ = candidates[0]
                if row is None or any(row[k] != expected[k] for k in ("hero","tier","minions","phase_proof")):
                    raise ValueError("Decoded setup differs from frozen training row")
                if row["phase_proof"]["first_attack"] is None:
                    raise ValueError("Missing attack witness")
                tally["accepted_boards_with_first_attack_witness"] += 1
                for minion,(card,tags) in zip(row["minions"],row["display"], strict=True):
                    if card != minion["card"] or minion["hp"] != tags[T.HEALTH] - tags.get(T.DAMAGE,0):
                        raise ValueError("Opponent card or visible health mismatch")
                    tally["opposing_minions"] += 1
                    tally["nonzero_damage_tag"] += int(tags.get(T.DAMAGE,0) != 0)
                    tally["divine_shield_keyword"] += int(bool(tags.get(T.DIVINE_SHIELD)))
                    if card not in templates:
                        continue
                    count = per_card.setdefault(card,Counter())
                    count["opposing_play_instances"] += 1
                    for tag in EXTRA:
                        if tag in tags:
                            count[f"explicit_tag_{tag}"] += 1
                    defaults = templates[card]["card_default_script_values"]
                    if "2" in defaults and 2 in tags and tags[2] != defaults["2"]:
                        count["explicit_script1_differs_from_printed"] += 1
                    if templates[card]["placeholder_for_remaining"]:
                        tally["mission_with_remaining_text"] += 1
                    tally["mission_instances"] += 1
    if seen != sources or checked != set(selected):
        raise ValueError("Incomplete authorized split coverage")
    result = dict(build=258741, mode=23, training_sources=len(seen), eligible_source_turns=len(selected),
                  input_train_sha256=train_sha, sorted_input_hashes_sha256=hashlib.sha256(
                      "\n".join(sorted(hashes)).encode()).hexdigest(), carddefs_sha256=sha(defs),
                  parser_sha256=sha(Path(replay.__file__)), analysis_sha256=sha(Path(__file__)),
                  totals=dict(tally), direct_option_families=menu_counts,
                  mission_card_forms={k:dict(**templates[k],counts=dict(v))
                                                         for k,v in sorted(per_card.items())},
                  primary_rule_source=SOURCE,
                  observation="The accepted PLAY packet was captured before the first attack and matched an earlier SETASIDE setup on card, gold, attack, health and visible keywords. The earlier match does not cover script tags. Only the later PLAY packet is counted for script tags.",
                  interpretation="A release tooltip template and recorder-side number provide evidence at different layers. Rendering on an opponent hover or its exact value before start-of-combat effects was not captured. Attachments in the simulator are a program list and shield_hits is a separate count from Divine Shield. A native legal mask is still used.",
                  split="Only known train source headers entered the packet decoder. No external XML entities or network requests.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and json.loads(args.out.read_bytes()) != result:
        raise ValueError("Existing report differs")
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"sources":len(seen),"forms":len(per_card),**tally}), flush=True)


if __name__ == "__main__":
    main()
