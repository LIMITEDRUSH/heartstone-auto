"""Materialize release 258741 identities and offer data in the pinned FreshTavern source."""

import argparse
import csv
import importlib.util
import json
import subprocess
from pathlib import Path
import re
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
BASE = "1bdf5fdf4e54d0031643bf4976310bda8474dc67"
BUILD = "37.2.0.258741"
# Blizzard's December 1 server bans supersede the shipped client table.
TIMEWARP_BANS = {"BG34_HeroPowerSpell_017", "BG37_Giant_233"}
TRINKET_BANS = {"BG36_MagicItem_412", "BG36_MagicItem_412t2"}
CLIENT_COMMIT = "79371753e30aaeddf9d8bc33303813144bfc49ef"
TYPES = {"BEASTS":"BEAST", "MECH":"MECHANICAL", "MECHS":"MECHANICAL", "DEMONS":"DEMON",
         "DRAGONS":"DRAGON","MURLOCS":"MURLOC","PIRATES":"PIRATE","ELEMENTALS":"ELEMENTAL",
         "QUILBOARS":"QUILBOAR","QUILLBOAR":"QUILBOAR","NAGAS":"NAGA","ABERRATIONS":"ABERRATION"}


def release_tags(path):
    tags = {}
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag == "Entity":
            tags[node.attrib["CardID"]] = {int(t.attrib["enumID"]):(t.get("name",""),int(t.attrib["value"]))
                                           for t in node.findall("Tag") if t.get("value")}
            node.clear()
        elif node.tag == "CardDefs" and node.get("build") != "258741":
            raise ValueError("Wrong client build")
    return tags


def materialize(repo, inputs):
    file = repo/"crates/taverngym/data/cards.json"
    data = json.loads(subprocess.check_output(["git","-C",str(repo),"show",BASE+":crates/taverngym/data/cards.json"]))
    en = {r["dbfId"]:r for r in json.loads((inputs/"258741-en.json").read_bytes())}
    zh = {r["dbfId"]:r for r in json.loads((inputs/"258741-zh.json").read_bytes())}
    tags = release_tags(inputs/"CardDefs.Bacon.xml")
    aliases = {r["id"]:en[r["dbf"]]["id"] for r in data["cards"] if r["id"].startswith("DBF_")}
    aliases["HSBG_GrowingOoze"] = "BG36_305"
    regex = re.compile(r"\b(?:" + "|".join(map(re.escape,aliases)) + r")\b")
    replace = lambda s:regex.sub(lambda m:aliases[m[0]],s)
    rows = data["cards"]
    by_id = {r["id"]:r for r in en.values()}
    for suffix in ("", "_G"):
        blueprint = next(r for r in rows if r["id"] == "BGFYM_000" + suffix)
        x = by_id["BGFYM_009" + suffix]
        rows.append(dict(blueprint, id=x["id"], dbf=x["dbfId"], name=x["name"],
                         name_zh=zh[x["dbfId"]]["name"], text=x["text"],
                         text_zh=zh[x["dbfId"]]["text"], keywords=x["mechanics"],
                         atk=x["attack"], hp=x["health"],
                         normal="BGFYM_009" if suffix else "",
                         golden="" if suffix else "BGFYM_009_G"))
    expected = {}
    with (ROOT/"results/patch-37.2/cards.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if "Timewarp" in r["section"] and not r["section"].startswith("Removed"):
                expected[r["card_id"]] = 3 if "Minor" in r["section"] else 5
    # Listed by the release-day official library, tagged Minor in the client and
    # independently observed in Season 15 Firestone records; omitted from the notes.
    expected["BG34_Giant_207"] = 3
    for r in rows:
        preview = r["id"] in aliases
        for key,value in list(r.items()):
            if isinstance(value,str):
                r[key] = replace(value)
        if r["id"] == "BG36_305":
            r["dbf"] = 132156
        x = en.get(r["dbf"])
        if not x or x["id"] != r["id"]:
            if preview:
                raise ValueError(r["id"])
            continue
        tw = expected.get(r["normal"] or r["id"])
        pools = [pool for pool in r["pools"] if pool != "timewarp"]
        # Returning and changed returning Tavern spells, per the 37.2 patch notes.
        if r["id"] in {"BG28_814","BG33_817","BG35_149","EBG_Spell_014"} and "spell" not in pools:
            if not x.get("isBattlegroundsPoolSpell"):
                raise ValueError(r["id"])
            pools.append("spell")
            r["reachable"] = True
        t = tags.get(r["id"],{})
        if tw:
            if not r["normal"] and (4408 not in t or (4466 if tw==3 else 4467) not in t):
                raise ValueError(f"Patch notes disagree with client Timewarp tags on {r['id']}")
            pools.append("timewarp")
            r["reachable"] = True
            r["tw_types"] = sorted({TYPES.get(n,n) for name,v in t.values() if v and name.startswith("BACON_SUBSET_")
                                    for n in [name.removeprefix("BACON_SUBSET_")] if n != "ALL"})
            r["tw_weight"] = t.get(4479,("",100))[1]
            r["cost"] = x.get("cost",0)
        if (r["normal"] or r["id"]) in TIMEWARP_BANS:
            pools = [pool for pool in pools if pool != "timewarp"]
        if r["id"] in TRINKET_BANS:
            pools = [pool for pool in pools if pool != "trinket"]
        r["pools"] = pools
        if not (preview or tw or pools):
            continue
        for dest,source in (("tier","techLevel"),("atk","attack"),("hp","health"),("armor","armor")):
            if source in x:
                r[dest] = x[source]
        if r["kind"] in ("tavern_spell","hero_power"):
            r["cost"] = x.get("cost",r["cost"])
        if preview:
            r["name"],r["name_zh"] = x["name"],zh[r["dbf"]]["name"]
            clean = lambda s:" ".join(re.sub(r"<[^>]+>|\[x\]", "",s).split())
            r["text"] = clean(x.get("text",""))
            r["text_zh"] = clean(zh[r["dbf"]].get("text",""))
        if r["kind"]=="minion" and x.get("races"):
            r["races"] = [TYPES.get(n,n) for n in x["races"]]
    data["meta"].update(client_version=BUILD, server_patch="37.2", hsdata_commit=CLIENT_COMMIT,
                        source="FreshTavern preview corrected using the live 258741 client and 37.2 patch notes",
                        count=len(rows))
    ids = {r["id"] for r in rows}
    if len(ids)!=len(rows) or not expected.keys() <= ids:
        raise ValueError("Card table incomplete or ambiguous")
    spec = importlib.util.spec_from_file_location("generator",repo/"tools/gen_carddb.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    file.write_text(generator.render(generator.validate(data)),encoding="utf-8",newline="\n")
    for folder in ("crates","tests","python"):
        for path in (repo/folder).rglob("*"):
            if path.suffix not in {".rs",".py"}:
                continue
            original = path.read_text(encoding="utf-8")
            fixed = replace(original).replace("37.0.2.256589", BUILD)
            if fixed!=original:
                path.write_text(fixed,encoding="utf-8")
    print(f"{len(aliases)} preview aliases, {len(expected.keys() - TIMEWARP_BANS)} active Timewarp entries, {len(rows)} definitions")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("inputs",type=Path)
    args=ap.parse_args()
    materialize(args.source,args.inputs)
