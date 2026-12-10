"""Re-decode reconnect documents using only game-subrecord TURN in flattened GameEntity dumps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from lxml import etree

from build_firestone_season15_bank import save
from check_stage3_replay_view import source_header
from decode_firestone_dec05 import LOCAL
from read_firestone_season15 import Decoder, T, number


class GameTurns(Decoder):
    def __init__(self):
        super().__init__()
        self.corrected = self.inline = 0

    def start(self, kind, attrs):
        if kind == "GameEntity" and self.nodes and self.nodes[-1] == "Game":
            self.section = 1
            self.game_turn = None
            self.inline_player = False
        if kind == "Tag" and self.nodes and self.nodes[-1] == "GameEntity":
            tag = number(attrs["tag"])
            if tag == T.CARDTYPE:
                self.section = number(attrs["value"])
                self.inline_player |= self.section == 2
            if self.section == 1 and tag == T.TURN:
                self.game_turn = number(attrs["value"])
        super().start(kind, attrs)

    def end(self, kind):
        if self.nodes[-1] == "GameEntity" and self.inline_player:
            self.inline += 1
            self.corrected += self.entity[2].get(T.TURN) != self.game_turn
            if self.game_turn is None:
                self.entity[2].pop(T.TURN, None)
            else:
                self.entity[2][T.TURN] = self.game_turn
        super().end(kind)


def check(task):
    path, digest = task
    decoder = GameTurns()
    parser = etree.XMLParser(target=decoder, resolve_entities=False, load_dtd=False, no_network=True,
                             dtd_validation=False, attribute_defaults=False, huge_tree=False, recover=False)
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(262144), b""):
            hashed.update(chunk)
            parser.feed(chunk)
    parser.close()
    if hashed.hexdigest() != digest:
        raise ValueError("Raw input changed")
    original = json.loads((LOCAL / "decoded" / (digest + ".json")).read_bytes())["game"]
    game = json.loads(json.dumps(dict(decoder.result(), payload_sha256=digest)))
    changed = original != game
    if changed:
        overlay_sha = save(LOCAL / "reconnect-overlay" / (digest + ".json"), game)
    else:
        overlay_sha = None
    return dict(xml_sha256=digest, inline_gameentity=decoder.inline, turn_overrides=decoder.corrected,
                changed=changed, new_game_sha256=overlay_sha,
                strict_rows_changed=original["rows"] != game["rows"])


def run(folder, workers):
    ledger = json.loads((LOCAL / "decode-index.json").read_bytes())
    selected = {}
    for r in ledger["per_file"]:
        digest = r["xml_sha256"]
        g = json.loads((LOCAL / "decoded" / (digest + ".json")).read_bytes()).get("game")
        if g:
            selected[g["source_game"]] = digest
    tasks = []
    for p in sorted(folder.rglob("*.xml")):
        gid = source_header(p)
        if gid in selected:
            tasks.append((p,selected[gid]))
    if len(tasks) != len(selected):
        raise ValueError("Missing or duplicate XML")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = sorted(pool.map(check,tasks), key=lambda x:x["xml_sha256"])
    summary = {k:sum(row[k] for row in rows) for k in (
        "inline_gameentity","turn_overrides","changed","strict_rows_changed")}
    summary["checked_decodable_sources"] = len(rows)
    save(LOCAL / "reconnect-index.json", dict(summary=summary, files=rows))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    run(args.folder,args.workers)
