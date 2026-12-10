"""Resolve Blizzard's normal Tavern rotation against release-build card identities."""
import argparse
import csv
import html
import json
import re
import unicodedata
from pathlib import Path


def normalized(text):
    return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD", text).lower())


def extract(notes, client, output):
    panels = dict(re.findall(r'<div class="panel-collapse collapse" id="([^"]+)">\s*<div class="panel-body">(.*?)</div>', notes.read_text(encoding="utf-8"), re.S))
    records = json.loads(client.read_bytes())
    by_name = {}
    for card in records:
        by_name.setdefault(normalized(card["name"]), []).append(card)
    rows = []
    for section, body in panels.items():
        group = section.removesuffix("-with-Changes")
        if not group.endswith(("-Minions", "-Tavern-Spells")) or section == "Minions-and-Tavern-Spells":
            continue
        kind = "minion" if group.endswith("-Minions") else "spell"
        tag = "li" if section in {"Removed-Minions", "Returning-Minions", "Removed-Tavern-Spells", "Returning-Tavern-Spells"} else "p"
        for raw in re.findall(f"<{tag}>(.*?)</{tag}>", body, re.S):
            name = html.unescape(re.sub("<[^>]+>", "", raw)).strip()
            options = [c for c in by_name.get(normalized(name), []) if
                       (c["set"] == "BATTLEGROUNDS" or c["id"].startswith(("BG","TB_Bacon")))
                       and "battlegroundsNormalDbfId" not in c and not c["id"].endswith("_G")
                       and c["type"] == ("MINION" if kind == "minion" else "BATTLEGROUND_SPELL")]
            if len(options) > 1:
                ordinary = [c for c in options if c.get("isBattlegroundsPoolMinion") or c.get("isBattlegroundsPoolSpell")]
                if len(ordinary) == 1:
                    options = ordinary
            if not options:
                raise ValueError((section,name))
            for c in options:
                deity = c["id"] in {"BGFYM_000", "BGFYM_009", "BGFYM_011"}
                rows.append((section, name, c["id"], "deity" if deity else kind,
                             int(not section.startswith("Removed"))))
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("section","name","card_id","pool","in_pool"))
        writer.writerows(rows)
    print(f"{len(rows)} rotation records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("notes","client","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    extract(args.notes,args.client,args.output)
