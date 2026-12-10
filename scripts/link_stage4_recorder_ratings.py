"""Join prior native training games to the recorder's local HDT pregame rating."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from lxml import etree
from hearthstone.enums import GameTag

from read_netease_hsar import entity, fields, power_events


ROOT = Path(__file__).resolve().parents[1] / "results/diagnosis-37.2/opponents"


def recorder_hero(stream, known):
    own = None
    refs, cards = set(), {}
    for kind, event in power_events(stream):
        if kind == 5:
            players = {}
            for field, value in fields(event):
                if field == 2:
                    meta = {k: v for k, v in fields(value) if k in (1, 4)}
                    players[meta[1]] = next(v for k, v in fields(meta[4]) if k == 1)
            if len(players) != 2 or max(players) != min(players) + 8:
                raise ValueError("Unverified recorder mapping")
            active = players[min(players)]
            if own is not None and own != active:
                raise ValueError("Recorder entity changed during replay")
            own = active
        elif kind in (1, 2, 9):
            eid, card, _ = entity(event)
            if card in known:
                cards[eid] = card
        elif kind == 4:
            change = dict(fields(event))
            if change[1] == own and change[2] == GameTag.HERO_ENTITY:
                refs.add(change.get(3, 0))
    found = {cards[r] for r in refs if r in cards}
    if len(found) != 1:
        raise ValueError("Ambiguous recorder hero")
    return found.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hsar-folder", required=True, type=Path)
    parser.add_argument("--tracker", required=True, type=Path)
    parser.add_argument("--private-out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    home_data = Path.home() / ".local/share/heartstone-37.2"
    if not args.private_out.resolve().is_relative_to(home_data.resolve()):
        raise ValueError("Store linked recorder ratings in the local data directory")
    source = json.loads((ROOT / "v2/provenance.json").read_bytes())["sources"]
    ledger = json.loads((ROOT / "local-intake-20261202.json").read_bytes())
    train = {}
    for row in ledger["streams"]:
        ids = row["matches_native_entire_visible_history_and_tier"]
        if len(ids) == 1 and source[ids[0]]["role"] == "train" and row["eligible_setups_matching_frozen_exam"] == 0:
            train[row["stream_sha256"]] = ids[0]
    known = {c["id"] for c in json.loads((home_data / "inputs/258741-en.json").read_bytes()) if c.get("type") == "HERO"}
    legacy = {}
    for path in args.hsar_folder.glob("*.rp"):
        if not path.stem.startswith(("20261201", "20261202")):
            continue
        raw = path.read_bytes()
        if raw[:4] != b"HSAR":
            continue
        header = {k:v for k,v in fields(raw[4:]) if k in (2, 3, 23)}
        stream = header.get(23)
        if not stream or header.get(2) != b"37.2.0.0" or header.get(3) != 23:
            continue
        gid = train.get(hashlib.sha256(stream).hexdigest())
        if gid:
            legacy[gid] = (datetime.strptime(path.stem, "%Y%m%d%H%M%S"), recorder_hero(stream, known))
    matched = {}
    for _, node in etree.iterparse(str(args.tracker), events=("start",), tag="Game", resolve_entities=False, load_dtd=False, no_network=True):
        end = datetime.fromisoformat(node.get("EndTime"))
        if end.utcoffset() is None:
            continue
        for gid, (written, hero) in legacy.items():
            delay = (written - end.replace(tzinfo=None)).total_seconds()
            if not 0 <= delay <= 10 or node.get("Hero") != hero:
                continue
            if node.get("Duos") != "false" or node.get("FriendlyGame") != "false" or gid in matched:
                raise ValueError("Ambiguous game, mode or duplicate HDT record")
            matched[gid] = dict(pregame_external_rating=int(node.get("Rating")),
                                end_to_file_seconds=round(delay, 3))
    if set(matched) != set(train.values()):
        raise ValueError("Unmatched eligible training game")
    summary = dict(build=258741, native_training_source_games_with_hsar=len(legacy),
                   verified_recorder_ratings=len(matched), opponent_ratings=0, population_percentiles=0,
                   method="Exact pre-existing training HSAR payload and complete native opponent-history match, unique controlled hero equal to HDT Hero, HDT Solo, non-friendly, end at most ten seconds before HSAR filename clock, same local time.",
                   eligible_use="Recorder metadata only. Exact ratings stay in private local storage. No stage-5 reserved lobby ratings or placements extracted.")
    for path, value in ((args.private_out, matched), (args.report, summary)):
        raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Existing artifact differs")
        if not path.exists():
            path.write_bytes(raw)
    print(f"Confirmed {len(matched)} recorder-only ratings")


if __name__ == "__main__":
    main()
