"""Archive local Battlegrounds-only inputs and export anonymized board records."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from hearthstone.enums import CardType, GameTag as T, GameType, Zone

from read_netease_hsar import CARD_ID, KEYWORDS, OpponentBoards, entity, fields, minion, power_events, tags as decode_tags


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def write_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
        tmp = Path(handle.name)
    tmp.replace(path)


def write_rows(path, rows):
    write_file(path, b"".join(json_bytes(row) + b"\n" for row in rows))


def receipt(root, path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest}


def parse_own(payload):
    """Record currently visible friendly minions as TURN changes from recruit to combat."""
    reader = OpponentBoards()
    state = {}
    snapshots = {}
    for kind, data in power_events(payload):
        if kind == 5:
            reader.setup(data)
            # A reconnect CREATE_GAME includes the current turn and a fresh entity dump.
            game_entity = next(value for key, value in fields(data) if key == 1)
            game_tags = decode_tags(value for key, value in fields(game_entity) if key == 2)
            reader.turn = game_tags.get(T.TURN, 0)
            state = {}
        elif kind in (1, 2, 9):
            eid, card, tags = entity(data)
            old = state.get(eid)
            if old is None or kind == 1:
                state[eid] = [card, tags]
            else:
                old[0] = card or old[0]
                old[1].update(tags)
        elif kind == 3:
            row = dict(fields(data))
            if row[1] in state:
                state[row[1]][1][T.ZONE] = row[2]
        elif kind == 4:
            row = dict(fields(data))
            eid, tag, value = row[1], row[2], row.get(3, 0)
            if eid in state:
                state[eid][1][tag] = value
            if eid != reader.game_id or tag != T.TURN:
                continue
            old_turn, reader.turn = reader.turn, value
            if old_turn != value - 1 or value <= 0 or value % 2 or value // 2 in snapshots:
                continue
            units, heroes = [], []
            try:
                for card, tags in state.values():
                    if tags.get(T.CONTROLLER) != reader.own or tags.get(T.ZONE) != Zone.PLAY:
                        continue
                    if tags.get(T.CARDTYPE) == CardType.MINION:
                        units.append(minion(card, tags))
                    if tags.get(T.CARDTYPE) == CardType.HERO and CARD_ID.fullmatch(card):
                        heroes.append(card)
            except ValueError:
                continue
            units.sort(key=lambda m: m["position"])
            if units and len(units) <= 7 and [m["position"] for m in units] == list(range(1, len(units) + 1)):
                snapshots[value // 2] = {"turn": value // 2, "minions": units,
                                         "hero": heroes[0] if len(heroes) == 1 else None}
    return list(snapshots.values())


def read_hsar(path):
    data = path.read_bytes()
    info = {k: v for k, v in fields(data[4:]) if k in (2, 3, 23)}
    mode = "solo" if info[3] == GameType.GT_BATTLEGROUNDS else "duos"
    opp = OpponentBoards().read(info[23])
    own = parse_own(info[23])
    gid = sha(data)[:16]
    for side, timing, boards in (("own", "recruit_to_combat_turn_change", own),
                                 ("opponent", "end_of_first_visible_combat_setup_block", opp)):
        for record in boards:
            record.update(game=gid, mode=mode, side=side, timing=timing)
    return own, opp


def hsar(root, folder, installation_replays, prior, workers):
    inventory, excluded, paths = {}, Counter(), []
    game_types = {int(GameType.GT_BATTLEGROUNDS): "solo", int(GameType.GT_BATTLEGROUNDS_DUO): "duos"}
    sources = [(path, "HSAng") for path in sorted(folder.rglob("*")) if path.is_file()]
    sources.extend((path, "Hearthstone/HsReplay") for path in sorted(installation_replays.glob("*.rp")))
    payload_games = {}
    for path, source in sources:
        data = path.read_bytes()
        if not data.startswith(b"HSAR"):
            excluded["non_hsar"] += 1
            continue
        header = {k: v for k, v in fields(data[4:]) if k in (2, 3, 23)}
        if header.get(3) not in game_types:
            excluded["other_game_type"] += 1
            continue
        digest = sha(data)
        if digest in inventory:
            excluded["byte_duplicate"] += 1
            continue
        target = root / "hsar/raw" / (digest + ".hsar")
        write_file(target, data)
        payload_hash = sha(header[23])
        canonical = payload_games.setdefault(payload_hash, digest[:16])
        if canonical == digest[:16]:
            paths.append(target)
        entry = dict(receipt(root, target), mode=game_types[header[3]], archive_version=header[2].decode(),
                     storage_source=source, game=canonical, framed_payload_sha256=payload_hash)
        if source == "Hearthstone/HsReplay" and re.fullmatch(r"\d{14}", path.stem):
            entry["archive_date_from_filename"] = f"{path.stem[:4]}-{path.stem[4:6]}-{path.stem[6:8]}"
        inventory[digest] = entry
    own, opp = [], []
    seen_boards = {}
    seen_histories = {}
    signature_collisions = Counter()
    possible_overlaps = []
    def signature(row):
        return (row["turn"], row["hero"], tuple((m["position"], m["card"], m["atk"], m["hp"]) for m in row["minions"]))
    with ProcessPoolExecutor(workers) as pool:
        for path, (friendly, opponent) in zip(paths, pool.map(read_hsar, paths)):
            history = sha(json_bytes([[{k: v for k, v in r.items() if k != "game"} for r in side]
                                      for side in (friendly, opponent)]))
            if len(opponent) >= 2 and friendly and history in seen_histories:
                inventory[path.stem]["game"] = seen_histories[history]
                inventory[path.stem]["duplicate_complete_board_histories"] = True
                continue
            seen_histories[history] = path.stem[:16]
            matches = Counter(g for r in opponent for g in seen_boards.get(signature(r), ()))
            # Coinciding early boards alone do not establish that two games are the same.
            # Preserve partially matching histories and disclose pairs for manual review.
            possible_overlaps.extend({"game": path.stem[:16], "other_game": g, "matched_turns": n}
                                     for g, n in matches.items() if n > 1)
            signature_collisions.update(matches.values())
            for r in opponent:
                seen_boards.setdefault(signature(r), set()).add(r["game"])
            own.extend(friendly)
            opp.extend(opponent)
    write_rows(root / "hsar/files.jsonl", inventory.values())
    prior_boards = [json.loads(s) for s in (prior / "opponents.jsonl").read_text(encoding="utf-8").splitlines()]
    solo = [{k: v for k, v in row.items() if k not in ("mode", "side", "timing")} for row in opp if row["mode"] == "solo"]
    key = lambda r: (r["game"], r["turn"])
    prior_by_key = {key(r): r for r in prior_boards}
    current_by_key = {key(r): r for r in solo}
    if any(current_by_key.get(k) != v for k, v in prior_by_key.items()):
        raise ValueError("Previously verified solo boards do not agree with this export")
    for path in ("opponents.jsonl", "summary.json", "a1-card-coverage.json"):
        write_file(root / "hsar/prior" / path, (prior / path).read_bytes())
    write_rows(root / "hsar/own_recruit_end.jsonl", own)
    write_rows(root / "hsar/opponents.jsonl", opp)
    def counts(rows):
        return {mode: {"games": len({r["game"] for r in rows if r["mode"] == mode}),
                       "nonempty_boards": sum(1 for r in rows if r["mode"] == mode),
                       "minion_instances": sum(len(r["minions"]) for r in rows if r["mode"] == mode)}
                for mode in ("solo", "duos")}
    return {"files_by_mode": dict(Counter(x["mode"] for x in inventory.values())), "excluded": dict(excluded),
            "storage_source_mode_counts": {s: dict(Counter(x["mode"] for x in inventory.values() if x["storage_source"] == s))
                                          for s in sorted({x["storage_source"] for x in inventory.values()})},
            "unique_framed_payloads": len(payload_games),
            "pairs_by_number_of_exact_matching_visible_turns": dict(signature_collisions),
            "possible_partial_overlap_pairs": possible_overlaps,
            "bytes_raw": sum(r["bytes"] for r in inventory.values()), "own": counts(own), "opponent": counts(opp),
            "prior_solo_opponent_rows_matched": len(prior_boards),
            "duos_unit": "First opposing setup visible to the recorder each turn; excludes later partner switches."}


def hdt(root, directory):
    snapshots = {}
    def add(data):
        doc = ET.fromstring(data)
        if doc.tag != "BgsLastGames":
            raise ValueError("Unexpected HDT document")
        digest = sha(data)
        if digest not in snapshots:
            target = root / "hdt/raw" / (digest + ".xml")
            write_file(target, data)
            snapshots[digest] = doc
    # HDT rotates these lists. Earlier snapshots may still be the only copy of a board.
    for candidate in sorted((root / "hdt/raw").glob("*.xml")):
        add(candidate.read_bytes())
    for candidate in (directory / "BgsLastGames.xml", directory / "BgsLastGames.xml.bak"):
        if candidate.is_file():
            add(candidate.read_bytes())
    for archive in sorted((directory / "Backups").glob("*.zip")):
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                if Path(entry.filename).name.lower() in ("bgslastgames.xml", "bgslastgames.xml.bak"):
                    add(z.read(entry))
    records = {}
    for doc in snapshots.values():
        for game in doc.findall("Game"):
            attrs = game.attrib
            gid = sha(json_bytes([attrs["StartTime"], attrs["Hero"]]))[:16]
            mode = "duos" if attrs["Duos"].lower() == "true" else "solo"
            units = []
            for el in game.findall("FinalBoard/Minion"):
                tags = {int(t.get("Tag")): int(t.get("Value")) for t in el.findall("Tags")}
                units.append(minion(el.findtext("CardId"), tags))
            units.sort(key=lambda row: row["position"])
            if len(units) > 7 or [u["position"] for u in units] != list(range(1, len(units) + 1)):
                raise ValueError("Unverified HDT slot order")
            def integer(name):
                return int(attrs[name]) if attrs.get(name) else None
            row = {"game": gid, "date": attrs["StartTime"][:10], "mode": mode, "hero": attrs["Hero"],
                   "placement": integer("Placemenent"), "rating_before": integer("Rating"), "rating_after": integer("RatingAfter"),
                   "friendly_match": attrs.get("FriendlyGame", "").lower() == "true",
                   "side": "own", "timing": "recorded_final_board", "minions": units}
            if gid in records and records[gid] != row:
                raise ValueError("HDT backup disagrees with a saved game")
            records[gid] = row
    write_rows(root / "hdt/final_boards.jsonl", records.values())
    return {"distinct_xml_files": len(snapshots), "games_by_mode": dict(Counter(r["mode"] for r in records.values())),
            "nonempty_by_mode": dict(Counter(r["mode"] for r in records.values() if r["minions"])),
            "minions_by_mode": dict(Counter(r["mode"] for r in records.values() for _ in r["minions"]))}


NATIVE_TAGS = {t.name: t for t in (*KEYWORDS, T.CARDTYPE, T.HEALTH, T.DAMAGE, T.ATK, T.ZONE,
               T.ZONE_POSITION, T.PREMIUM, T.CONTROLLER, T.WINDFURY, T.PLAYER_TECH_LEVEL, T.TURN)}
NATIVE_TAGS["KEYWORD_RESILIENT"] = "KEYWORD_RESILIENT"
TEXT_CHANGE = re.compile(r"TAG_CHANGE Entity=(.*?) tag=(\w+) value=(\S+)")
TEXT_CREATE = re.compile(r"FULL_ENTITY - Creating ID=(\d+) CardID=(\w*)")
TEXT_SHOW = re.compile(r"(?:SHOW|CHANGE)_ENTITY - Updating Entity=(.*?) CardID=(\w*)")
BRACKET_ID = re.compile(r"\bid=(\d+)\b")


def native_value(tag, text):
    if text.lstrip("-").isdigit():
        return int(text)
    if tag == T.CARDTYPE and text in CardType.__members__:
        return int(CardType[text])
    if tag == T.ZONE and text in Zone.__members__:
        return int(Zone[text])
    return None


def native_id(text, game_eid):
    if text.isdecimal():
        return int(text)
    if text == "GameEntity":
        return game_eid
    match = BRACKET_ID.search(text)
    return int(match[1]) if match else None


def native_boards(path, game_prefix=None):
    """Read only GameState's power stream; task list logging repeats power events."""
    base = game_prefix or path.stem[:16]
    result = []
    session = None
    segment = 0
    game_number = 0
    first_turn = None
    previous_turn = None
    previous_seats = None
    pending = None
    build = mode = None
    players = set()

    def flush_entity():
        if pending is None:
            return
        create, eid, card, tags = pending
        if not create:
            if eid in session.units:
                session.units[eid][0] = card or session.units[eid][0]
                session.units[eid][1].update(tags)
            return
        if (not session.depth or not session.turn or session.turn % 2 or session.seen_attack
                or session.turn // 2 in session.boards or session.turn // 2 in session.excluded):
            return
        ctrl, zone, card_type = tags.get(T.CONTROLLER), tags.get(T.ZONE), tags.get(T.CARDTYPE)
        if ctrl == session.own and zone == Zone.SETASIDE and card_type == CardType.HERO and tags.get(T.PLAYER_TECH_LEVEL):
            session.tiers[session.turn // 2, card] = tags[T.PLAYER_TECH_LEVEL]
        if ctrl != session.opp or zone != Zone.PLAY or card_type not in (CardType.HERO, CardType.MINION):
            return
        if session.capture_depth is None:
            session.capture_depth = session.depth
        if card_type == CardType.HERO and not session.hero and CARD_ID.fullmatch(card):
            session.hero = card
        elif card_type == CardType.MINION:
            session.units[eid] = [card, tags]

    def finish():
        nonlocal game_number, previous_seats, previous_turn
        if session is not None:
            if len(players) != 2 or mode != "GT_BATTLEGROUNDS":
                return
            seats = tuple(sorted(players))
            if first_turn is None or seats != previous_seats or previous_turn is None or first_turn != previous_turn + 1:
                game_number += 1
            for turn, board in sorted(session.boards.items()):
                result.append(dict(board, game=f"{base}-{game_number}", segment=segment, client_build=build, mode="solo", side="opponent",
                                   tier=session.tiers.get((turn, board["hero"])),
                                   timing="end_of_first_visible_combat_setup_block"))
            previous_seats, previous_turn = seats, session.turn

    with path.open(encoding="utf8", errors="replace") as handle:
        for line in handle:
            if " GameState.DebugPrintGame() - " in line:
                key, _, value = line.strip().split(" - ", 1)[1].partition("=")
                if key == "GameType":
                    mode = value
                elif key == "BuildNumber":
                    build = int(value)
            if " GameState.DebugPrintPower() - " not in line:
                continue
            s = line.split(" - ", 1)[1].strip()
            if pending is not None:
                if s.startswith("tag="):
                    name, _, value = s[4:].partition(" value=")
                    tag = NATIVE_TAGS.get(name)
                    if tag is not None:
                        num = native_value(tag, value.split(" ", 1)[0])
                        if num is not None:
                            pending[3][tag] = num
                    continue
                flush_entity()
                pending = None
            if s == "CREATE_GAME":
                finish()
                mode = build = None
                first_turn = None
                segment += 1
                session = OpponentBoards()
                players = set()
            elif session is None:
                continue
            elif s.startswith("GameEntity EntityID="):
                session.game_id = int(s.split("=")[1].split()[0])
            elif s.startswith("Player EntityID="):
                players.add(int(s.split("PlayerID=")[1].split()[0]))
                if len(players) == 2 and max(players) - min(players) == 8:
                    session.own, session.opp = sorted(players)
            elif s.startswith("BLOCK_START"):
                if "BlockType=ATTACK " in s and session.turn > 0 and session.turn % 2 == 0:
                    session.seen_attack = True
                    session.start_block()
                session.depth += 1
            elif s == "BLOCK_END":
                if session.depth:
                    if session.depth == session.capture_depth:
                        session.finish_block()
                    session.depth -= 1
            elif s.startswith("TAG_CHANGE"):
                match = TEXT_CHANGE.match(s)
                if match and match[2] in NATIVE_TAGS:
                    eid = native_id(match[1], session.game_id)
                    tag = NATIVE_TAGS[match[2]]
                    value = native_value(tag, match[3])
                    if value is None:
                        continue
                    if eid == session.game_id and tag == T.TURN and value != session.turn:
                        if first_turn is None:
                            first_turn = value
                        session.turn = value
                        session.seen_attack = False
                        session.start_block()
                    if eid in session.units:
                        session.units[eid][1][tag] = value
            elif session.turn and session.turn % 2 == 0 and not session.seen_attack:
                if s.startswith("FULL_ENTITY"):
                    match = TEXT_CREATE.match(s)
                    if match:
                        pending = (True, int(match[1]), match[2], {})
                elif s.startswith(("SHOW_ENTITY", "CHANGE_ENTITY")):
                    match = TEXT_SHOW.match(s)
                    if match:
                        pending = (False, native_id(match[1], session.game_id), match[2], {})
    finish()
    return result


def native(root, directory):
    records = []
    boards = []
    for source in sorted(directory.rglob("Power*.log")):
        modes = Counter()
        starts = 0
        with source.open("rb") as f:
            for line in f:
                if b"GameState.DebugPrintGame() - GameType=" in line:
                    modes[line.rsplit(b"GameType=", 1)[1].strip().decode("ascii")] += 1
                if b"GameState.DebugPrintPower() - CREATE_GAME" in line:
                    starts += 1
        if not starts or sum(modes.values()) != starts or not set(modes).issubset({"GT_BATTLEGROUNDS", "GT_BATTLEGROUNDS_DUO"}):
            continue
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        target = root / "native/raw" / (digest + ".log")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f, source.open("rb") as reader:
                shutil.copyfileobj(reader, f)
                tmp = Path(f.name)
            tmp.replace(target)
        saved = receipt(root, target)
        if saved["sha256"] != digest:
            raise ValueError("Native log changed during archive copy")
        records.append(dict(saved, creates=starts, mode_markers=dict(modes)))
        boards.extend(native_boards(target))
    write_rows(root / "native/files.jsonl", records)
    write_rows(root / "native/opponents.jsonl", boards)
    return {"files": len(records), "bytes_raw": sum(r["bytes"] for r in records),
            "create_game_segments": sum(r["creates"] for r in records), "mode_markers": dict(sum((Counter(r["mode_markers"]) for r in records), Counter())),
            "segments_with_boards": len({(r["game"].split("-")[0], r["segment"]) for r in boards}),
            "game_groups_with_boards": len({r["game"] for r in boards}),
            "grouping": "Consecutive CREATE_GAME segments in one source file are joined only when controller pair and TURN progression agree.",
            "builds_by_board": dict(Counter(r["client_build"] for r in boards)),
            "nonempty_opponent_boards": len(boards), "minion_instances": sum(len(r["minions"]) for r in boards)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "hsar", "hdt", "logs", "prior"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root
    summary = {"source": "local gameplay archives",
               "hdt": hdt(root, args.hdt), "native": native(root, args.logs),
               "hsar": hsar(root, args.hsar, args.logs.parent / "HsReplay", args.prior, args.workers)}
    files = sorted(p for p in root.rglob("*") if p.is_file() and p != root / "manifest.json")
    summary["artifacts"] = [receipt(root, p) for p in files]
    write_file(root / "manifest.json", json.dumps(summary, indent=2).encode() + b"\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "artifacts"}, indent=2))


if __name__ == "__main__":
    main()
