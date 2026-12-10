"""Profile recorder actions and terminal placements using only an admitted Firestone training split."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path

from lxml import etree

from build_firestone_season15_bank import save
from measure_stage4_recruitment import ENTITY_NODES, Recruitment, digest
from read_firestone_season15 import HOME_DATA
from verify_stage4_recruitment import read_rows


class Recorder(Recruitment):
    """Join terminal recorder HeroEntity to its final leaderboard position in the same segment."""

    TERMINAL_TAGS = {"17", "19", "27", "30", "50", "53", "202", "204", "1373"}

    def __init__(self, source, allowed):
        super().__init__(source, allowed)
        self.terminal = defaultdict(dict)
        self.inline = {}

    def flush_inline(self):
        if self.inline:
            # Reconnects can serialize two Player records in the same GameEntity.
            # Each record carries its own entity ID. CONTROLLER can precede CARDTYPE.
            eid = self.inline.get("53")
            if eid is None:
                raise ValueError("Reconnect snapshot missing entity ID")
            self.inline.pop("50", None)
            self.terminal[eid].update(self.inline)
            self.inline = {}

    def start(self, name, attrs):
        parent, eid = self.stack[-1] if self.stack else ("", None)
        super().start(name, attrs)
        if name == "GameEntity" and parent == "Game":
            self.terminal.clear()
            self.inline = {}
        if name == "Tag" and parent == "GameEntity":
            if attrs["tag"] == "202":
                self.flush_inline()
            if attrs["tag"] in self.TERMINAL_TAGS and (self.inline or attrs["tag"] == "202"):
                self.inline[attrs["tag"]] = attrs["value"]
            return
        if name == "TagChange" and parent in ("Game", "Block"):
            eid = attrs.get("entity")
        elif name != "Tag" or parent not in ENTITY_NODES:
            return
        tag = attrs.get("tag")
        if eid is not None and tag in self.TERMINAL_TAGS:
            self.terminal[eid][tag] = attrs["value"]

    def end(self, name):
        if name == "GameEntity":
            self.flush_inline()
        super().end(name)

    def final_place(self):
        game = self.terminal[self.game]
        player = self.terminal[self.recorder]
        hero = self.terminal[player.get("27")]
        place = int(hero.get("1373", "0"))
        if (game.get("19") == "15" and game.get("204") == "3" and
                player.get("17") in {"4", "5", "6", "8"} and hero.get("202") == "3" and
                hero.get("50") == self.owner and place in range(1, 9)):
            return place
        return "unverified"


@cache
def card_ids():
    return {c["id"] for c in json.loads((HOME_DATA / "inputs/258741-en.json").read_bytes())}


def scan(task):
    path, source, crosscheck = task
    reader = Recorder(source, card_ids())
    etree.parse(str(path), etree.XMLParser(target=reader, resolve_entities=False, load_dtd=False, no_network=True))
    kept = {t: r for t, r in reader.completed.items() if 6 <= t <= 12}
    if crosscheck:
        mirror = read_rows(path)
        if set(kept) != set(mirror):
            raise ValueError(f"Independent complete-round count differs for {source}")
        for t, row in kept.items():
            independent = mirror[t]
            for k in ("start", "end", "rolls", "buttons", "receipts", "offered", "bought"):
                if row[k] != independent[k]:
                    raise ValueError(f"Independent {k} disagrees for {source}, turn {t}")
            if (row["raised"] != bool(independent["tier_rises"]) or row["options"] != independent["menus"]):
                raise ValueError(f"Menu or tier-change count differs for {source}")
    return reader.final_place(), kept, crosscheck


def profile(folder, bank, roles, expected_sha, workers):
    if digest(bank) != expected_sha:
        raise ValueError("The training bank differs from the structural release receipt")
    admitted = json.loads(bank.read_bytes())
    if admitted["build"] != 258741 or admitted["role"] != "train":
        raise ValueError("Expected 258741 train")
    allowed = set(admitted["source_games"])
    if allowed != {row["game"] for row in admitted["rows"]}:
        raise ValueError("Bank has missing or unidentified source games")
    identity = json.loads(roles.read_bytes())
    expected = {v["sha256"]: v["source_game"] for v in identity["files"]
                if v["role"] == "train" and v["source_game"] in allowed}
    if set(expected.values()) != allowed or len(expected) != len(allowed):
        raise ValueError("Ambiguous correspondence between admitted sources and XML files")
    # Choose independent checks by source identity before reading recruitments or outcomes.
    check = set(sorted(allowed, key=lambda g: hashlib.sha256(("recruit-check-v1/" + g).encode()).digest())[:12])
    tasks = {}
    for path in sorted(folder.rglob("*.xml")):
        group = expected.get(digest(path))
        if group is not None and group not in tasks:
            tasks[group] = (path, group, group in check)
    if set(tasks) != allowed or not tasks:
        raise ValueError("Missing admitted training inputs")
    placement = Counter()
    sums, per_card, checked = defaultdict(Counter), defaultdict(Counter), 0
    tiers = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for place, rounds, audited in pool.map(scan, tasks.values()):
            placement[str(place)] += 1
            checked += audited
            for turn, row in rounds.items():
                line = sums[turn]
                line.update(rounds=1, raised=int(row["raised"]), rerolls=row["rolls"])
                tiers[turn][str(row["end"])] += 1
                for kind in ("minion", "spell"):
                    offers = {x for x in row["offered"] if x[0] == kind}
                    bought = {x for x in row["bought"] if x[0] == kind}
                    line[kind + "_buy_actions"] += row["buttons"][kind]
                    line[kind + "_hand_receipts"] += row["receipts"][kind]
                    line[kind + "_logged_offers"] += len(offers)
                    line[kind + "_receipts_with_offer"] += len(offers & bought)
                    line[kind + "_distinct_bought_without_offer"] += len(bought - offers)
                    for key in offers:
                        per_card[turn, kind, key[2]].update(offers=1, bought=int(key in bought))
    if set(sums) != set(range(6, 13)) or checked != len(check):
        raise ValueError("Incomplete round or independent audit coverage")
    return dict(build=258741, role="train", source_games=len(allowed), train_bank_sha256=expected_sha,
                allocation_sha256=digest(roles), independent_source_checks=checked,
                comparison="Independent DOM check of complete turns, tiers, buy actions, receipts, target sets and rerolls in a deterministic source-only subset.",
                terminal_recorder_places=dict(sorted(placement.items())),
                placement_definition="Last segment at FINAL_GAMEOVER and COMPLETE with terminal recorder PLAYSTATE. Resolve main player's HERO_ENTITY including packed reconnect snapshots, check HERO and its controller, then read its leaderboard place. Other labels remain unverified.",
                scope="Training recorders only. Every complete observed recruit-to-combat phase counts once per source. A buy requires a matching transfer to hand in its PLAY block; an offer is a distinct ordinary buy target within that round.",
                by_turn={str(t): dict(sums[t], end_tier_histogram=dict(sorted(tiers[t].items()))) for t in sorted(sums)},
                per_card=[dict(turn=t, kind=k, card=c, **v) for (t,k,c),v in sorted(per_card.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--roles-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if digest(args.roles) != args.roles_sha256:
        raise ValueError("Source allocation differs from the release receipt")
    report = profile(args.xml, args.bank, args.roles, args.bank_sha256, args.workers)
    save(args.out, report)
    print(json.dumps({k: report[k] for k in ("source_games", "independent_source_checks", "terminal_recorder_places")}))
