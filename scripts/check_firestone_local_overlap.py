"""Audit cross-source game identity without publishing game seeds or account data."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from lxml import etree

from archive_local_boards import native_boards
from train_stage_a import write_json
from verify_season15_source_groups import connections, segment_metadata


ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "results/diagnosis-37.2/opponents/v2"
OUTPUT = BANK.parent / "firestone-258741/source-overlap.json"
BUILD = 258741
SOLO = 23
SCENARIO = 3459
GAME_SEED_TAG = "2042"
POWER = b"GameState.DebugPrintPower() - "
GAME_SEED = re.compile(rb"tag=GAME_SEED value=(-?\d+)$")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized(seed):
    return int(seed) % (2**32)


def native_opening_seeds(path):
    segment = 0
    initial_entity = False
    by_segment = {}
    with path.open("rb") as stream:
        for line in stream:
            if POWER not in line:
                continue
            event = line.split(POWER, 1)[1].strip()
            if event == b"CREATE_GAME":
                segment += 1
                initial_entity = False
            elif event.startswith(b"GameEntity EntityID="):
                initial_entity = True
            elif initial_entity and event.startswith(b"tag="):
                match = GAME_SEED.fullmatch(event)
                if match:
                    seed = normalized(match[1])
                    if segment in by_segment or not seed:
                        raise ValueError("Invalid or repeated opening GAME_SEED in native segment")
                    by_segment[segment] = seed
            else:
                initial_entity = False
    return by_segment


def read_native(logs, provenance):
    evidence = provenance["sources"]
    servers, source_keys = defaultdict(set), defaultdict(set)
    cutoff = provenance["cutoff_session"]
    for folder in sorted(logs.glob("Hearthstone_2026_12_0*")):
        if folder.name > cutoff:
            continue
        power, = folder.glob("Power*log")
        server_data = segment_metadata(power, *connections(folder / "GameNetLogger.log"))
        opening_seeds = native_opening_seeds(power)
        eligible = {}
        for segment, meta in server_data.items():
            if (meta.get("BuildNumber"), meta.get("GameType")) != (str(BUILD), "GT_BATTLEGROUNDS"):
                continue
            if int(meta["ScenarioID"]) != SCENARIO or segment not in opening_seeds:
                raise ValueError("Missing expected scenario or seed on an eligible native segment")
            eligible[segment] = (BUILD, SOLO, SCENARIO, opening_seeds[segment])
            servers[meta["server"]].add(eligible[segment])

        prefix = sha(("heartstone/s15/source/" + folder.name).encode())[:20]
        for row in native_boards(power, prefix):
            group = row["game"]
            if group in evidence and row["segment"] in eligible and row["minions"] and row["tier"]:
                source_keys[group].add(eligible[row["segment"]])
    if source_keys.keys() != evidence.keys() or any(len(keys) != 1 for keys in source_keys.values()):
        raise ValueError("Missing native sources or inconsistent reconnect seed")
    if any(len(keys) != 1 for keys in servers.values()):
        raise ValueError("Server connection group disagrees with opening seed")
    registered = {next(iter(keys)): {"group": g, "role": evidence[g]["role"]} for g, keys in source_keys.items()}
    if len(registered) != len(servers) or {next(iter(keys)) for keys in servers.values()} != registered.keys():
        raise ValueError("Native game seed assignment is not one-to-one with server games")
    return registered


def read_firestone(path):
    # Read the already-provided file. Disable DTD loading, entity expansion and network access.
    header = None
    for event, el in etree.iterparse(str(path), events=("start", "end"), load_dtd=False,
                                    no_network=True, resolve_entities=False, huge_tree=False):
        if event == "start" and el.tag == "Game":
            if el.getparent() is None or el.getparent().tag != "HSReplay":
                raise ValueError("Unexpected Firestone document hierarchy")
            header = dict(el.attrib)
        elif event == "end" and el.tag == "GameEntity":
            seed_tags = [tag.get("value") for tag in el.findall("Tag") if tag.get("tag") == GAME_SEED_TAG]
            if header is None or len(seed_tags) != 1 or "gameSeed" not in header:
                raise ValueError("Missing replay header or GameEntity seed")
            raw_seed = int(header["gameSeed"])
            if not normalized(raw_seed) or normalized(raw_seed) != normalized(seed_tags[0]):
                raise ValueError("Firestone Game header and GameEntity seed disagree")
            key = (int(header["buildNumber"]), int(header["gameType"]), int(header["scenarioID"]),
                   normalized(raw_seed))
            if key[0] != BUILD or key[2] != SCENARIO:
                raise ValueError("Unexpected build or scenario in provided archives")
            source = "fs-" + sha(f"heartstone/firestone/{BUILD}/{raw_seed}".encode())[:24]
            return key, source, int(header["formatType"]), file_sha(path)
    raise ValueError("Unexpected end of XML before opening GameEntity")


def audit(xml, logs, native_manifest):
    native_blob = native_manifest.read_bytes()
    provenance = json.loads(native_blob)
    native = read_native(logs, provenance)
    files = sorted(p for p in xml.rglob("*") if p.is_file() and p.suffix.lower() == ".xml")
    if len(files) != 68:
        raise ValueError("Expected exactly 68 provided Firestone XML files")
    grouped = {}
    mode_counts = Counter()
    for path in files:
        key, source, fmt, file_hash = read_firestone(path)
        row = grouped.setdefault(key, {
            "source_game": source, "game_type": key[1], "scenario_id": key[2], "format_types": set(),
            "xml_sha256": set(), "xml_files": 0, "cross_source_native": native.get(key),
        })
        if row["source_game"] != source:
            raise ValueError("Potential alternate signed representation needs explicit alias review")
        row["format_types"].add(fmt)
        row["xml_sha256"].add(file_hash)
        row["xml_files"] += 1
        mode_counts[key[1], fmt] += 1
    groups = sorted(grouped.values(), key=lambda row: row["source_game"])
    if len({row["source_game"] for row in groups}) != len(groups):
        raise ValueError("Anonymized Firestone key collision")
    for row in groups:
        row["format_types"] = sorted(row["format_types"])
        row["xml_sha256"] = sorted(row["xml_sha256"])
    return {
        "build": BUILD,
        "identity_fields": ["client_build", "game_type", "scenario_id", "uint32_game_seed"],
        "native_manifest_sha256": sha(native_blob),
        "native_source_identity_sha256": provenance["source_identity_sha256"],
        "native_groups_by_role": dict(sorted(Counter(row["role"] for row in native.values()).items())),
        "native_groups_checked": len(native),
        "xml_files": len(files),
        "unique_xml_sha256": len({h for row in groups for h in row["xml_sha256"]}),
        "firestone_groups": len(groups),
        "same_game_multi_file_groups": sum(row["xml_files"] > 1 for row in groups),
        "native_overlap_groups": sum(row["cross_source_native"] is not None for row in groups),
        "mode_counts_by_game_type_and_format": {f"{mode}/{fmt}": n for (mode, fmt), n in sorted(mode_counts.items())},
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=Path("E:/Downloads/Firestone-37.2-68-XML"))
    parser.add_argument("--logs", type=Path, default=Path("E:/Battle.net/Hearthstone/Logs"))
    parser.add_argument("--native-manifest", type=Path, default=BANK / "provenance.json")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = audit(args.xml, args.logs, args.native_manifest)
    if args.out.exists():
        if json.loads(args.out.read_bytes()) != report:
            raise ValueError("Inputs changed; choose a separate output path")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, report)
    print({k: v for k, v in report.items() if k != "groups"})


if __name__ == "__main__":
    main()
