"""Cross-check current NetEase replay streams against the frozen Season 15 transfer exam."""
import argparse
import hashlib
import json
from pathlib import Path

from hearthstone.enums import GameType

from read_netease_hsar import OpponentBoards, fields
from train_stage_a import write_json


def visible_board(row):
    return (row["turn"], row["hero"], tuple((m["card"], m["atk"], m["hp"], m["golden"]) for m in row["minions"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"results/patch-37.2/transfer")
    args = parser.parse_args()
    exam = json.loads((args.out / "exam-boards.json").read_bytes())
    boards = {visible_board(r):r for r in exam["rows"]}
    games = {}
    for folder in args.folders:
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            raw = path.read_bytes()
            if not raw.startswith(b"HSAR"):
                continue
            hdr = {k:v for k,v in fields(raw[4:]) if k in (2,3,23)}
            if hdr.get(2) != b"37.2.0.0" or hdr.get(3) != GameType.GT_BATTLEGROUNDS:
                continue
            payload = hdr[23]
            key = hashlib.sha256(payload).hexdigest()
            if key in games or b"BG37_" not in payload:
                continue
            rows = [r for r in OpponentBoards().read(payload) if r["tier"] and r["minions"]]
            games[key] = dict(boards=rows, matches_frozen_boards=sum(visible_board(r) in boards for r in rows),
                              master_thief_id_in_stream=b"BG34_Treasure_902" in payload,
                              ordinary_thief_id_in_stream=b"BG34_Treasure_966" in payload)
    pairs = [(r, boards[visible_board(r)]) for v in games.values() for r in v["boards"] if visible_board(r) in boards]
    units = [(x,y) for a,b in pairs for x,y in zip(a["minions"], b["minions"], strict=True)]
    result = dict(archive_version="37.2.0.0", scope="solo streams containing Season 15 content",
                  deduplication="SHA-256 of the framed packet stream",
                  overlap_key="turn, opponent hero and ordered visible card ID, attack, HP and Golden flag",
                  games=len(games), boards=sum(len(v["boards"]) for v in games.values()),
                  games_with_exam_overlap=sum(v["matches_frozen_boards"]>0 for v in games.values()),
                  matched_boards=len(pairs), tier_disagreements=sum(a["tier"] != b["tier"] for a,b in pairs),
                  matched_minions=len(units), resilient_minions=sum("RESILIENT" in x["keywords"] for x,_ in units),
                  resilient_disagreements=sum(("RESILIENT" in x["keywords"]) != ("RESILIENT" in y["keywords"]) for x,y in units),
                  master_thief_streams=sum(v["master_thief_id_in_stream"] for v in games.values()),
                  ordinary_thief_streams=sum(v["ordinary_thief_id_in_stream"] for v in games.values()),
                  role="independent decoder cross-check; overlapping games are never additional training data",
                  replays=games)
    write_json(args.out/"hsar-cross-check.json", result)
    print({k:v for k,v in result.items() if k!="replays"})


if __name__ == "__main__":
    main()
