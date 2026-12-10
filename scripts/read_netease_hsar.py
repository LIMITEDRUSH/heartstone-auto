"""Read NetEase HSAng's local HSAR files and export visible solo opponent boards.

The outer framing is based on the observed 37.0.0.0 files. Inner packet fields
follow HearthSim/hsproto, pegasus/pegasusgame/pegasusgame.proto (PowerHistory).
Only board state is exported. No file names, player strings, account IDs, or
event payloads are written. Run in the project's existing Stage A Python env.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile

from hearthstone.enums import BlockType, CardType, GameTag as T, GameType, Zone


FRAME = struct.Struct("<QIII")
CARD_ID = re.compile(r"[A-Za-z0-9_]+", re.ASCII)
KEYWORDS = (T.DIVINE_SHIELD, T.TAUNT, T.REBORN, T.STEALTH, T.VENOMOUS, T.POISONOUS)


def varint(data, offset):
    result = 0
    for shift in range(0, 70, 7):
        if offset == len(data):
            raise ValueError("truncated_varint")
        byte = data[offset]
        offset += 1
        result |= (byte & 127) << shift
        if byte < 128:
            return result, offset
    raise ValueError("invalid_varint")


def fields(data):
    offset = 0
    while offset < len(data):
        key, offset = varint(data, offset)
        field, wire = key >> 3, key & 7
        if not 0 < field < (1 << 29):
            raise ValueError("invalid_field")
        if wire == 0:
            value, offset = varint(data, offset)
        else:
            if wire == 2:
                size, offset = varint(data, offset)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError("unsupported_wire_type")
            end = offset + size
            if end > len(data):
                raise ValueError("invalid_field_length")
            value = data[offset:end]
            offset = end
        yield field, value


def power_events(data):
    offset = 0
    while offset < len(data):
        if len(data) - offset < FRAME.size:
            raise ValueError("incomplete_frame")
        _, size, packet_id, payload_size = FRAME.unpack_from(data, offset)
        start = offset + FRAME.size
        offset = start + payload_size
        if size != 8 + payload_size or offset > len(data):
            raise ValueError("invalid_frame_size")
        if packet_id == 19:  # PegasusGame.PowerHistory
            for field, event in fields(data[start:offset]):
                if field == 1:
                    yield from fields(event)


def tags(rows):
    result = {}
    for row in rows:
        pair = dict(fields(row))
        if 1 in pair:
            result[pair[1]] = pair.get(2, 0)
    return result


def entity(payload):
    eid, card, tag_rows = None, "", []
    for field, value in fields(payload):
        if field == 1:
            eid = value
        elif field == 2:
            card = value.decode("ascii", errors="replace")
        elif field == 3:
            tag_rows.append(value)
    return eid, card, tags(tag_rows)


def minion(card, state):
    if not CARD_ID.fullmatch(card) or T.HEALTH not in state:
        raise ValueError("incomplete_minion")
    hp = state[T.HEALTH] - state.get(T.DAMAGE, 0)
    if hp <= 0:
        raise ValueError("nonpositive_health")
    words = [tag.name for tag in KEYWORDS if state.get(tag)]
    # KEYWORD_RESILIENT is tag 4983 in the 37.2 release XML. Text logs use its name.
    if state.get(4983) or state.get("KEYWORD_RESILIENT"):
        words.append("RESILIENT")
    windfury = state.get(T.WINDFURY, 0)
    if windfury:
        words.append("MEGA_WINDFURY" if windfury >= 3 else "WINDFURY")
    return {"position": state.get(T.ZONE_POSITION, 0), "card": card,
            "atk": state.get(T.ATK, 0), "hp": hp,
            "golden": bool(state.get(T.PREMIUM, 0)) or card.endswith("_G"),
            "keywords": words}


class OpponentBoards:
    def __init__(self):
        self.game_id = self.own = self.opp = None
        self.turn = self.depth = 0
        self.seen_attack = False
        self.turns = set()
        self.boards = {}
        self.excluded = {}
        self.tiers = {}
        self.start_block()

    def start_block(self):
        self.capture_depth = None
        self.hero = ""
        self.units = {}

    def setup(self, data):
        # Base game uses a real seat (1..8) and its temporary opposing
        # controller (that seat + 8). Verify the relationship per game.
        players = []
        for field, value in fields(data):
            if field == 1:
                self.game_id = next(v for f, v in fields(value) if f == 1)
            elif field == 2:
                players.append(next(v for f, v in fields(value) if f == 1))
        if len(players) != 2 or max(players) - min(players) != 8 or not 1 <= min(players) <= 8:
            raise ValueError("unrecognized_solo_controllers")
        self.own, self.opp = sorted(players)
        # A replay can contain a fresh game-state dump when reconnecting. Do not
        # splice unfinished blocks across that boundary. Wait for another TURN.
        self.depth = self.turn = 0
        self.start_block()
        self.seen_attack = False

    def update_tag(self, data):
        row = dict(fields(data))
        eid, tag, value = row[1], row[2], row.get(3, 0)
        if eid == self.game_id and tag == T.TURN and value != self.turn:
            self.turn = value
            self.start_block()
            self.seen_attack = False
            if value > 0 and value % 2 == 0:
                self.turns.add(value // 2)
        if eid in self.units:
            self.units[eid][1][tag] = value

    def update_entity(self, kind, data):
        if not self.turn or self.turn % 2 or not self.depth:
            return
        eid, card, state = entity(data)
        if kind in (2, 9):  # show or transform an already visible entity
            if eid in self.units:
                self.units[eid][0] = card or self.units[eid][0]
                self.units[eid][1].update(state)
            return
        kind_, zone, ctrl = state.get(T.CARDTYPE), state.get(T.ZONE), state.get(T.CONTROLLER)
        if (kind_ == CardType.HERO and CARD_ID.fullmatch(card) and ctrl == self.own
                and zone == Zone.SETASIDE and state.get(T.PLAYER_TECH_LEVEL)):
            self.tiers[self.turn // 2, card] = state[T.PLAYER_TECH_LEVEL]
        if (self.seen_attack or self.turn // 2 in self.boards or self.turn // 2 in self.excluded
                or ctrl != self.opp or zone != Zone.PLAY or kind_ not in (CardType.MINION, CardType.HERO)):
            return
        if self.capture_depth is None:
            self.capture_depth = self.depth
        if kind_ == CardType.HERO and CARD_ID.fullmatch(card) and not self.hero:
            self.hero = card
        elif kind_ == CardType.MINION:
            self.units[eid] = [card, state]

    def finish_block(self):
        # The combat setup creates the opposing HERO and warband together.
        # Later summons are in different blocks. Wait for this block's end so
        # the subsequent attack and health updates have already been applied.
        turn = self.turn // 2
        if self.hero and turn not in self.boards and turn not in self.excluded:
            try:
                units = sorted((minion(*x) for x in self.units.values()), key=lambda x: x["position"])
                if not units:
                    raise ValueError("no_visible_minions_in_setup")
                if len(units) > 7 or [m["position"] for m in units] != list(range(1, len(units) + 1)):
                    raise ValueError("unverified_positions")
                self.boards[turn] = {"turn": turn, "hero": self.hero, "minions": units}
            except ValueError as error:
                self.excluded[turn] = str(error)
        self.start_block()

    def read(self, payload):
        for kind, event in power_events(payload):
            if kind == 5:
                self.setup(event)
            elif kind == 6:
                if self.turn and self.turn % 2 == 0 and dict(fields(event)).get(1) == BlockType.ATTACK:
                    self.seen_attack = True
                    self.start_block()
                self.depth += 1
            elif kind == 7:
                if self.depth:
                    if self.depth == self.capture_depth:
                        self.finish_block()
                    self.depth -= 1
            elif kind == 4:
                self.update_tag(event)
            elif kind in (1, 2, 9):
                self.update_entity(kind, event)
        for turn in self.turns - self.boards.keys() - self.excluded.keys():
            self.excluded[turn] = "setup_not_observed"
        for turn, board in self.boards.items():
            board["tier"] = self.tiers.get((turn, board["hero"]))
        return [self.boards[turn] for turn in sorted(self.boards)]


def read_file(path):
    data = path.read_bytes()
    key = hashlib.sha256(data).hexdigest()[:16]
    record = {"game": key}
    boards = []
    try:
        if not data.startswith(b"HSAR"):
            raise ValueError("missing_hsar_header")
        # Skip account fields. An archive version string is not a client build number.
        info = {f: v for f, v in fields(data[4:]) if f in (2, 3, 23)}
        version = info[2].decode("ascii")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,4}", version):
            raise ValueError("invalid_version")
        record.update(version=version, game_type=info[3])
        if info[3] == GameType.GT_BATTLEGROUNDS:
            reader = OpponentBoards()
            boards = reader.read(info[23])
            for board in boards:
                board["game"] = key
            record.update(status="exported" if boards else "no_verified_boards",
                          observed_combat_turns=len(reader.turns), boards=len(boards),
                          excluded_turns={str(t): why for t, why in sorted(reader.excluded.items())})
        else:
            record["status"] = "out_of_scope_game_type"
    except (ValueError, KeyError, StopIteration, TypeError) as error:
        # No raw replay values, paths, or account fields appear in errors.
        record.update(status="parse_failed", error=type(error).__name__)
        boards = []
    return record, boards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="HSAng/replays directory")
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    files = sorted(path for path in args.source.rglob("*") if path.is_file())
    if not files or args.workers < 1:
        parser.error("source must contain local replays; workers must be positive")
    if args.output.exists():
        parser.error("output directory exists; choose a new path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records, seen, versions, outcomes = [], set(), Counter(), Counter()
    game_types, exclusions = Counter(), Counter()
    board_count = minion_count = unknown_tier = combat_turns = 0
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        with ProcessPoolExecutor(args.workers) as pool, (stage / "opponents.jsonl").open("w", encoding="utf-8") as out:
            for record, boards in pool.map(read_file, files):
                if record["game"] in seen:
                    record["status"] = "duplicate_file"
                    boards = []
                seen.add(record["game"])
                records.append(record)
                versions[record.get("version", "unknown")] += 1
                outcomes[record["status"]] += 1
                game_types[record.get("game_type", "unknown")] += 1
                if record["status"] != "duplicate_file":
                    combat_turns += record.get("observed_combat_turns", 0)
                    exclusions.update(record.get("excluded_turns", {}).values())
                for board in boards:
                    out.write(json.dumps(board, separators=(",", ":")) + "\n")
                    minion_count += len(board["minions"])
                    unknown_tier += board["tier"] is None
                board_count += len(boards)
        summary = {"source": "local NetEase HSAng HSAR replays", "files": len(files),
                   "versions": dict(versions), "outcomes": dict(outcomes),
                   "game_types": dict(game_types), "observed_solo_combats": combat_turns,
                   "excluded_combat_turns": dict(exclusions), "opponent_boards": board_count,
                   "minion_instances": minion_count, "unknown_tier": unknown_tier,
                   "observed_keywords": [t.name for t in KEYWORDS] + ["WINDFURY", "MEGA_WINDFURY"],
                   "games": records}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"{len(files)} files, {board_count} nonempty visible boards, {dict(outcomes)}")


if __name__ == "__main__":
    main()
