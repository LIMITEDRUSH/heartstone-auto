"""Compare release card IDs and direct, unshielded Resilient hits to local Power.log files.

Only the GameState stream is used. Never persist raw log lines, players or entity IDs.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

CARD = re.compile(rb"\bcardid=([a-z0-9_]+)", re.I)
ENTITY = re.compile(rb"\bid=(\d+)", re.I)
TAG = re.compile(rb"\btag=([A-Z_]+) value=(-?\d+)\b")
DEFINITION = re.compile(rb"(?:FULL_ENTITY - (?:Creating|Updating)|SHOW_ENTITY - Updating|CHANGE_ENTITY - Updating)")
ROOT = Path(__file__).resolve().parents[1]


def scan(path, new):
    seen = set()
    hits = Counter()
    mismatches = Counter()
    totals = Counter()
    tag_counts = Counter()
    stack, entities = [], {}
    current = damage = None
    for raw in path.open("rb"):
        if b"GameState.DebugPrintPower() - " not in raw:
            continue
        line = raw.split(b"() - ", 1)[1].strip()
        if line == b"CREATE_GAME":
            entities.clear()
            stack.clear()
            current = damage = None
        if line.startswith(b"BLOCK_START"):
            stack.append({} if b"BlockType=ATTACK " in line else None)
        elif line.startswith(b"BLOCK_END"):
            if stack:
                stack.pop()
        attack = stack[-1] if stack else None
        if b"CardID=" in line or b"cardId=" in line:
            seen.update(m.decode() for m in CARD.findall(line))
        if DEFINITION.match(line):
            ids, cards = ENTITY.findall(line), CARD.findall(line)
            current = int(ids[0]) if ids else None
            if current is not None:
                if b"FULL_ENTITY - Creating" in line:
                    entities[current] = {}
                if cards:
                    obj = entities.setdefault(current, {})
                    obj["card"] = cards[-1].decode()
        elif line.startswith(b"META_DATA - Meta=DAMAGE "):
            damage = int(re.search(rb"Data=(\d+)", line)[1])
        elif line.startswith(b"Info[0]") and damage is not None:
            ids = ENTITY.findall(line)
            if attack is not None and ids and int(ids[0]) == attack.get("defender"):
                at = entities.get(attack.get("attacker"), {})
                de = entities.get(attack["defender"], {})
                if de.get("KEYWORD_RESILIENT") and not de.get("DIVINE_SHIELD"):
                    if "ATK" not in at:
                        hits["attack_not_observed"] += 1
                        damage = None
                        continue
                    if damage == 0:
                        hits["zero_damage"] += 1
                        damage = None
                        continue
                    expected = (at["ATK"]+1)//2
                    hits["matched" if expected == damage else "different"] += 1
                    if expected != damage:
                        mismatches[(at.get("card",""),de.get("card",""),at["ATK"],damage)] += 1
            damage = None
        elif line.startswith((b"tag=", b"TAG_CHANGE ")):
            match = TAG.search(line)
            if not match:
                continue
            key, value = match[1].decode(), int(match[2])
            if key == "BACON_TOTAL_TIMEWARPS_FOR_GAME":
                totals[value] += 1
            if key in {"BACON_TIMEWARPED","KEYWORD_RESILIENT"} and value == 1:
                tag_counts[key] += 1
            if line.startswith(b"TAG_CHANGE "):
                ids = ENTITY.findall(line)
                number = re.search(rb"Entity=(\d+) tag=",line)
                eid = int(ids[0]) if ids else int(number[1]) if number else None
                if attack is not None and b"Entity=GameEntity " in line:
                    if key in {"PROPOSED_ATTACKER","PROPOSED_DEFENDER"}:
                        attack[key.split("_")[1].lower()] = value
            else:
                eid = current
            if eid is not None and key in {"ATK","DIVINE_SHIELD","KEYWORD_RESILIENT"}:
                entities.setdefault(eid,{})[key] = value
    return seen & new, hits, totals, tag_counts, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_json", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    catalog = {c["id"]: c for c in json.loads(args.release_json.read_bytes())}
    with (ROOT/"results/patch-37.2/cards.csv").open(encoding="utf-8-sig") as f:
        new = {r["card_id"] for r in csv.DictReader(f) if r["section"].startswith("New-")}
    assert new <= catalog.keys()
    seen, hits, totals, tags, different = set(), Counter(), Counter(), Counter(), Counter()
    sessions = 0
    for log in args.logs:
        cards, counts, per_game, enabled, discrepancies = scan(log,new)
        if cards:
            sessions += 1
            seen.update(cards)
            hits.update(counts)
            totals.update(per_game)
            tags.update(enabled)
            different.update(discrepancies)
    report = dict(sessions=sessions,new_ids_seen=sorted(seen),new_count=len(seen),
                  total_new=len(new),configured_timewarp_counts=dict(totals),
                  tag_occurrences=dict(tags),direct_resilient_hits=dict(hits),
                  differing_hit_examples=[[*case,n] for case,n in different.most_common(12)])
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in report.items() if k not in {"new_ids_seen","differing_hit_examples"}})


if __name__ == "__main__":
    main()
