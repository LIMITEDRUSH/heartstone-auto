"""Audit public game fields in local 258741 Firestone XML; emit only aggregate counts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from xml.parsers import expat

from season15_data import release_tags


FIELD_NAMES = {
    2: "script_num_1", 3: "script_num_2", 534: "quest_progress",
    535: "quest_progress_total", 1377: "player_tech_level", 4480: "is_shop_choice",
    4486: "is_a_shop_choice_card", 4503: "bacon_timewarped", 4607: "bacon_mission",
    4637: "total_timewarps_for_game", 4701: "4701_unmapped", 4983: "resilient",
}
ENTITIES = {"FullEntity", "ShowEntity", "ChangeEntity", "GameEntity", "Player"}


def forbid(*args):
    raise ValueError("DTD and external entities are forbidden")


class Audit:
    def __init__(self, card_tags):
        self.card_tags = card_tags
        self.nodes = []
        self.entity_cards = {}
        self.entities = Counter()
        self.fields = defaultdict(Counter)
        self.mission_cards = set()
        self.timewarp_cards = set()
        self.menu = None
        self.document_mode = None

    def start(self, kind, attrs):
        parent = self.nodes[-1] if self.nodes else None
        allowed = (
            parent is None and kind == "HSReplay"
            or parent == "HSReplay" and kind == "Game"
            or parent in {"Game", "Block"} and kind in ENTITIES | {"Block", "TagChange", "Choices"}
            or parent in ENTITIES and kind == "Tag"
            or parent == "Choices" and kind == "Choice"
        )
        self.nodes.append(kind if allowed else "")
        if not allowed:
            return
        if kind == "Game":
            mode = int(attrs["gameType"])
            if (int(attrs["buildNumber"]) != 258741 or int(attrs["scenarioID"]) != 3459
                    or mode not in {23, 24} or self.document_mode not in {None, mode}):
                raise ValueError("Unexpected client build, scenario or mode")
            self.document_mode = mode
        elif kind in ENTITIES:
            if kind == "GameEntity":
                self.entity_cards.clear()
                self.entities["game_entity_sections"] += 1
            self.entity = int(attrs.get("id") or attrs["entity"])
            card = attrs.get("cardID")
            if card in self.card_tags:
                self.entity_cards[self.entity] = card
                self.note_card(card)
            elif card:
                self.entity_cards.pop(self.entity, None)
        elif kind in {"Tag", "TagChange"}:
            field = int(attrs["tag"])
            if field in FIELD_NAMES:
                eid = self.entity if kind == "Tag" else int(attrs["entity"])
                group = self.fields[FIELD_NAMES[field]]
                value = int(attrs["value"])
                group[kind] += 1
                group["positive"] += value > 0
                card = self.entity_cards.get(eid)
                if card in self.mission_cards:
                    group[f"mission_card_{kind}"] += 1
                if field == 4983 and value > 0 and card:
                    group["positive_statically_tagged"] += 4983 in self.card_tags[card]
                    group["positive_other_known_card"] += 4983 not in self.card_tags[card]
        elif kind == "Choices":
            self.menu = []
        elif kind == "Choice":
            self.menu.append(self.entity_cards.get(int(attrs["entity"])))

    def note_card(self, card):
        tags = self.card_tags[card]
        if 4607 in tags:
            self.mission_cards.add(card)
        if 4408 in tags:
            self.timewarp_cards.add(card)

    def end(self, unused):
        if self.nodes.pop() != "Choices":
            return
        self.entities["choices_elements"] += 1
        self.entities["choice_slots"] += len(self.menu)
        self.entities["unresolved_choice_slots"] += self.menu.count(None)
        tagged = sum(card in self.timewarp_cards for card in self.menu)
        self.entities["timewarp_tagged_choice_slots"] += tagged
        self.entities["choices_all_slots_timewarp_tagged"] += bool(tagged and tagged == len(self.menu))
        self.entities["choices_any_slot_timewarp_tagged"] += bool(tagged)
        self.menu = None


def read_xml(path, card_tags):
    audit = Audit(card_tags)
    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = forbid
    parser.ExternalEntityRefHandler = forbid
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartElementHandler = audit.start
    parser.EndElementHandler = audit.end
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for payload in iter(lambda: stream.read(262144), b""):
            digest.update(payload)
            parser.Parse(payload, False)
    parser.Parse(b"", True)
    if audit.document_mode is None or not audit.entities["game_entity_sections"]:
        raise ValueError("Missing game header or game entity")
    return audit, digest.hexdigest()


def corpus_paths(folder):
    paths = sorted(folder.glob("*.xml"))
    if not paths:
        raise ValueError("Input directory has no XML files")
    return paths


def aggregate_raw(paths, card_tags):
    modes = Counter()
    fields = defaultdict(Counter)
    counts = Counter()
    mission, timewarp = set(), set()
    digests = []
    for path in paths:
        audit, digest = read_xml(path, card_tags)
        digests.append(digest)
        modes[audit.document_mode] += 1
        counts.update(audit.entities)
        mission.update(audit.mission_cards)
        timewarp.update(audit.timewarp_cards)
        for name, info in audit.fields.items():
            fields[name].update(info)
            fields[name]["xml_files"] += 1
    report = dict(modes=modes, fields={name: fields[name] for name in FIELD_NAMES.values()},
                  choice_elements=counts, distinct_public_mission_card_forms=len(mission),
                  distinct_public_timewarp_card_forms=len(timewarp))
    return report, sorted(digests)


def aggregate_snapshots(path, card_tags):
    games = [json.loads(line) for line in path.read_bytes().splitlines()]
    counts, tiers, timing, changed, modes = (Counter() for _ in range(5))
    for game in games:
        modes[game["game_type"]] += 1
        counts["observed_combat_turns"] += len(game["rows"]) + len(game["rejections"])
        for row in game["rows"]:
            phase = row["phase_proof"]
            if (row["hero"] not in card_tags or row["tier"] not in range(1, 7)
                    or not phase["main_start_triggers"] < phase["main_start"]
                    or not phase["opposing_play_block_end"] < phase["main_start"]
                    or (phase["first_attack"] is not None
                        and phase["opposing_play_block_end"] >= phase["first_attack"])):
                raise ValueError("Decoder emitted a snapshot with invalid timing or Hero/Tier")
            counts["accepted_combat_snapshots"] += 1
            counts["accepted_minions"] += len(row["minions"])
            counts["accepted_with_first_attack_witness"] += phase["first_attack"] is not None
            tiers[row["tier"]] += 1
            timing[phase["method"]] += 1
            for minion in row["minions"]:
                tags = card_tags[minion["card"]]
                counts["resilient_minion_instances"] += "RESILIENT" in minion["keywords"]
                counts["mission_card_instances"] += 4607 in tags
                counts["timewarp_card_instances"] += 4408 in tags
        for row in game["diagnostic_rows"]:
            counts["diagnostic_same_ordered_id_golden_different_visible_fields"] += 1
            differences = set()
            for early, play in zip(row["pretrigger_setaside"], row["opposing_play"], strict=True):
                for field in ("atk", "hp", "keywords"):
                    if early[field] != play[field]:
                        differences.add(field)
            changed.update(differences)
    report = dict(modes=modes, totals=counts, accepted_tier_histogram=tiers,
                  phase_proof_methods=timing, diagnostic_rows_differing_by_field=changed)
    return report, sorted(g["payload_sha256"] for g in games)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("decoder_jsonl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--card-defs", type=Path, default=Path.home() /
                        ".local/share/heartstone-37.2/inputs/CardDefs.Bacon.xml")
    args = parser.parse_args()
    card_tags = release_tags(args.card_defs)
    raw, raw_digests = aggregate_raw(corpus_paths(args.folder), card_tags)
    snapshots, decoder_digests = aggregate_snapshots(args.decoder_jsonl, card_tags)
    if raw["modes"] != snapshots["modes"] or raw_digests != decoder_digests:
        raise ValueError("The raw corpus and decoder results are not the same collection")
    corpus_key = hashlib.sha256("\n".join(raw_digests).encode("ascii")).hexdigest()
    report = dict(build=258741, scenario=3459, raw_xml=raw, decoder_snapshot_crosscheck=snapshots,
                  corpus_fingerprint_sha256=corpus_key)
    report["interpretation"] = {
        "resilient": "Raw tag 4983 is confirmed by the release card table; snapshots retain the observed keyword.",
        "mission": "Tag 4607 identifies Mission. Generic script-number fields on Mission cards are candidate state, not a universal mapping to Mission progress. Accepted boards carry no Mission progress.",
        "timewarp": "Choice classification uses public 4408 card tags and resolved entity references. Choice sets may be Discover rather than the scheduled shop. Raw counts do not prove per-player offer and purchase completeness.",
        "snapshot": "Strict decoder accepts either a closed opposing setup preceding the triggers or a unique ordered earlier match of ID, Golden, attack, health and visible keywords, with opponent tier from pre-trigger hero evidence. Identity-only early matches with changed visible fields remain diagnostic.",
        "unknown": ["opponent hands and private counters", "full Mission transition semantics across cards",
                    "complete Timewarp offering distribution", "exact server hotfix state", "population sampling weights"],
        "privacy": "Only numerical aggregate counts are exported from whitelisted events and public card metadata. DTD and external entity callbacks reject input; parser has no network resolver.",
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
