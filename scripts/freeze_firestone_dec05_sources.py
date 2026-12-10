"""Freeze outcome-blind source roles for the locally provided December 5 XML batch."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile
from xml.parsers import expat

from build_stage5_native_reserve import source_id, source_registry


ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path.home() / ".local/share/heartstone-37.2"
OLD = ROOT / "results/diagnosis-37.2/opponents"
OUT = ROOT / "results/curriculum-37.2/firestone-dec05/identity"
NEW_XML = Path("E:/Downloads/Firestone-37.2-New-2026-12-05")
OLD_XML = Path("E:/Downloads/Firestone-37.2-68-XML")
ROLES = ("train", "validation", "holdout")
TARGETS = (70, 15, 15)
SALT = "firestone-dec05-identity-v1"
UINT = 2**32


def hexhash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def hash_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def digest_set(items):
    return hexhash("\n".join(sorted(items)) + "\n")


def load(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    blob = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Existing frozen artifact differs: {path.name}")
    else:
        partial = path.with_suffix(".partial")
        with partial.open("xb") as writer:
            writer.write(blob)
        partial.replace(path)
    return sha256(blob).hexdigest()


class EndOfHeader(Exception):
    pass


def read_header(path):
    """Stop at two opening Player elements. Read no turns, cards, or results."""
    stack, seed_tag, recorders, players = [], [], [], []
    header = {}
    parser = expat.ParserCreate()

    def start(tag, attrs):
        if stack == ["HSReplay"] and tag == "Game":
            header.update(attrs)
        elif stack == ["HSReplay", "Game", "GameEntity"] and tag == "Tag" and attrs.get("tag") == "2042":
            seed_tag.append(int(attrs["value"]))
        elif stack == ["HSReplay", "Game"] and tag == "Player":
            players.append(set(attrs))
            if attrs.get("isMainPlayer") == "true":
                hi = int(attrs.get("accountHi", "0"))
                lo = int(attrs.get("accountLo", "0"))
                if hi and lo:
                    recorders.append(hexhash(f"{SALT}/recorder/{hi}/{lo}"))
            if len(players) == 2:
                raise EndOfHeader
        elif stack == ["HSReplay", "Game"] and tag not in {"GameEntity", "Player"}:
            raise EndOfHeader
        stack.append(tag)

    def reject_dtd(*args):
        raise ValueError("forbidden_xml_doctype")

    parser.StartDoctypeDeclHandler = reject_dtd
    parser.ExternalEntityRefHandler = reject_dtd
    parser.StartElementHandler = start
    parser.EndElementHandler = lambda tag: stack.pop()
    result = dict(sha256=hash_file(path), size=path.stat().st_size, key=None,
                  source_game=None, recorder_group=None, reason=None)
    try:
        with path.open("rb") as file:
            try:
                for chunk in iter(lambda: file.read(4096), b""):
                    parser.Parse(chunk, False)
                parser.Parse(b"", True)
            except EndOfHeader:
                pass
        build, mode, scenario, raw = (int(header[k]) for k in ("buildNumber", "gameType", "scenarioID", "gameSeed"))
        norm = raw % UINT
        if not (-(UINT//2) <= raw < UINT and 0 < norm < UINT-1 and
                len(seed_tag) == 1 and -(UINT//2) <= seed_tag[0] < UINT and seed_tag[0] % UINT == norm):
            raise ValueError("missing_or_conflicting_seed")
        result.update(key=(build, mode, scenario, norm), raw_negative=raw < 0,
                      header_tag_alternate_encoding=raw != seed_tag[0], header_fields=sorted(header),
                      player_fields=sorted(set().union(*players)), format=int(header["formatType"]),
                      source_game="fs-" + hexhash(f"heartstone/firestone/{build}/{raw}")[:24])
        if len(players) == 2 and len(recorders) == 1:
            result["recorder_group"] = recorders[0]
        if (build, mode, scenario) != (258741, 23, 3459):
            result["reason"] = "outside_target_mode_build_scenario"
        elif not result["recorder_group"]:
            result["reason"] = "unresolved_main_recorder"
    except (KeyError, ValueError, expat.ExpatError) as error:
        result["reason"] = str(error) if str(error) in {"forbidden_xml_doctype", "missing_or_conflicting_seed"} else "unreadable_identity"
    return result


def earlier_native():
    """Recover opening seeds from archived Power.log headers without reading any board fields."""
    archive = LOCAL / "dec02-parity/replay-inputs-20261202.zip"
    old_identity = load(OLD / "v2/source-identity.json")["games"]
    expected = Counter(key.split("-")[0] for key in old_identity)
    recovered = {}
    included = set()
    with ZipFile(archive) as reader:
        for name in reader.namelist():
            if not name.endswith("/Power_old.log"):
                continue
            prefix = hexhash("heartstone/s15/source/" + name.split("/")[1])[:20]
            if prefix not in expected:
                continue
            seen = set()
            game = {}
            opening = False

            def finish():
                if (game.get(b"BuildNumber"), game.get(b"GameType"), game.get(b"ScenarioID")) == (b"258741", b"GT_BATTLEGROUNDS", b"3459"):
                    if not game.get("seed"):
                        raise ValueError("Earlier native segment lacks an opening seed")
                    seen.add(game["seed"])

            with reader.open(name) as stream:
                for line in stream:
                    if b"GameState.DebugPrintGame() - " in line:
                        field, _, value = line.rstrip().split(b"GameState.DebugPrintGame() - ", 1)[1].partition(b"=")
                        if field in (b"BuildNumber", b"GameType", b"ScenarioID"):
                            game[field] = value
                    elif b"GameState.DebugPrintPower() - " in line:
                        if b" - CREATE_GAME" in line:
                            finish()
                            game, opening = {}, False
                        elif b"GameEntity EntityID=" in line and line.split(b"GameState.DebugPrintPower() - ", 1)[1].lstrip().startswith(b"GameEntity EntityID="):
                            opening = True
                        elif opening:
                            event = line.rstrip().split(b"GameState.DebugPrintPower() - ", 1)[1].strip()
                            if event.startswith(b"tag=GAME_SEED value="):
                                game["seed"] = int(event.rsplit(b"=", 1)[1]) % UINT
                            elif not event.startswith(b"tag="):
                                opening = False
                finish()
            if len(seen) != expected[prefix]:
                raise ValueError(f"Historical session count differs: expected {expected[prefix]}, recovered {len(seen)}")
            recovered[prefix] = len(seen)
            included.update(seen)
    if recovered.keys() != expected.keys() or len(included) != len(old_identity):
        raise ValueError("Incomplete historical native seed recovery")
    return included, dict(archive_sha256=hash_file(archive), sessions=len(recovered), original_games=len(included))


def check_native_recorders(files, roles_sha):
    paths = [LOCAL / "dec02-parity/replay-inputs-20261202.zip",
             *sorted((LOCAL / "stage5-native-20261205/originals").glob("*.zip"))]
    pattern = re.compile(rb"GameState\.DebugPrintPower\(\) -\s+Player EntityID=\d+ PlayerID=\d+ GameAccountId=\[hi=(\d+) lo=(\d+)\]")
    native = set()
    log_count = encounters = 0
    for path in paths:
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if Path(member).name != "Power_old.log":
                    continue
                log_count += 1
                with archive.open(member) as stream:
                    for line in stream:
                        if b"GameAccountId=[hi=" not in line:
                            continue
                        match = pattern.search(line)
                        if match:
                            hi, lo = map(int, match.groups())
                            if hi and lo:
                                encounters += 1
                                native.add(hexhash(f"{SALT}/recorder/{hi}/{lo}"))
    overlaps = Counter(r["role"] for r in files if r["recorder_group"] in native)
    report = dict(archives=len(paths), power_logs=log_count, nonzero_native_account_header_records=encounters,
                  distinct_native_nonzero_game_accounts_including_visible_opponents=len(native),
                  overlap_new_main_recorders_by_role=dict(overlaps), roles_sha256=roles_sha,
                  matching_method="Exact nonzero accountHi/Lo, including every visible GameAccountId on a native Player entity across these archives. Aliases across accounts cannot be established. No player identifiers retained.")
    publish(OUT / "native-recorder-overlap.json", report)


def freeze():
    protocol_hash = hash_file(OUT / "protocol.json")
    native_ids = load(ROOT / "results/curriculum-37.2/stage5/intake.json")
    recent = dict(native_ids["source_exclusions"])
    for role, data in native_ids["roles"].items():
        for key in data["source_ids"]:
            if key in recent:
                raise ValueError("Conflicting native registry membership")
            recent[key] = role
    assert len(recent) == native_ids["segment_inventory"]["distinct_original_keys"]
    historical_hashes = {}
    for group in load(OLD / "firestone-258741/source-overlap.json")["groups"]:
        for h in group["xml_sha256"]:
            historical_hashes[h] = group["source_game"]
    old_role = {}
    release = load(OLD / "firestone-258741/release.json")
    for role in (*ROLES, "friendly"):
        path = LOCAL / "firestone-258741" / f"{role}.json"
        if hash_file(path) != release["roles"][role]["sha256"]:
            raise ValueError("Earlier bank hash mismatch")
        for source in load(path)["source_games"]:
            if source in old_role:
                raise ValueError("Conflicting historical source roles")
            old_role[source] = role

    with ThreadPoolExecutor(max_workers=4) as pool:
        prior_native_future = pool.submit(earlier_native)
        registry_future = pool.submit(source_registry)
        prior = list(pool.map(read_header, sorted(OLD_XML.glob("*.xml"))))
        rows = list(pool.map(read_header, sorted(NEW_XML.glob("*.xml"))))
        native, native_info = prior_native_future.result()
        registry, archive_info = registry_future.result()
    if {r["sha256"] for r in prior} != set(historical_hashes) or len(rows) != 265:
        raise ValueError("Historical or new file set differs from declared drop")
    prior_keys = {}
    rec_roles = defaultdict(set)
    for r in prior:
        if historical_hashes[r["sha256"]] != r["source_game"] or r["key"] is None:
            raise ValueError("Historical identity mismatch")
        role = old_role[r["source_game"]]
        prior_keys[r["key"]] = role
        if role in ROLES and r["recorder_group"]:
            rec_roles[r["recorder_group"]].add(role)

    unique = {r["sha256"]: r for r in rows}
    game_files = defaultdict(set)
    for r in unique.values():
        if r["key"]:
            game_files[r["key"]].add(r["sha256"])
    groups = defaultdict(list)
    overlap_counts = Counter()
    for r in unique.values():
        if r["key"]:
            key, role = r["key"], prior_keys.get(r["key"])
            if r["sha256"] in historical_hashes:
                overlap_counts["previous_firestone_identical_xml"] += 1
            if role:
                overlap_counts["previous_firestone_game_" + role] += 1
            if key[:3] == (258741, 23, 3459):
                if key[3] in native:
                    overlap_counts["original_native"] += 1
                labels = registry.get(key[3], set())
                for tag in labels:
                    overlap_counts[tag] += 1
                latest = recent.get("native-" + source_id(key[3]))
                if latest:
                    overlap_counts["recent_native_" + latest] += 1
            else:
                labels, latest = set(), None
            if role:
                r["reason"] = "previous_firestone_" + role
            elif key[:3] == (258741, 23, 3459) and key[3] in native:
                r["reason"] = "previous_native"
            elif latest:
                r["reason"] = "previous_native_" + latest
            elif labels:
                r["reason"] = "previous_hsar_or_registered_xml"
            elif len(game_files[key]) > 1:
                r["reason"] = "multiple_payloads_one_game"
        if not r["reason"]:
            recorder = r["recorder_group"]
            if len(rec_roles[recorder]) > 1:
                r["reason"] = "recorder_in_conflicting_prior_roles"
            else:
                groups[recorder].append(r)
    target_total = sum(map(len, groups.values()))
    assigned = {}
    counts = Counter()
    for recorder, group in groups.items():
        if rec_roles[recorder]:
            role, = rec_roles[recorder]
            counts[role] += len(group)
            assigned[recorder] = role
    free = sorted(groups.keys() - assigned.keys(), key=lambda g: (-len(groups[g]), hexhash(f"{SALT}/{g}")))
    for recorder in free:
        role_index = max(range(len(ROLES)), key=lambda i: target_total * TARGETS[i] - counts[ROLES[i]] * 100)
        role = ROLES[role_index]
        counts[role] += len(groups[recorder])
        assigned[recorder] = role
    files = []
    for h, r in sorted(unique.items()):
        role = "exclude" if r["reason"] else assigned[r["recorder_group"]]
        reason = r["reason"] or ("historical_recorder_role_pinned" if rec_roles[r["recorder_group"]] else "new_recorder_group")
        files.append(dict(sha256=h, source_game=r["source_game"], role=role, reason=reason, recorder_group=r["recorder_group"]))
    roles_sha = publish(LOCAL / "firestone-dec05/roles.json", dict(protocol_sha256=protocol_hash, files=files))
    retained = [r for r in files if r["role"] in ROLES]
    files_by_hash = {r["sha256"]: str(path) for r, path in zip(rows, sorted(NEW_XML.glob("*.xml")), strict=True)}
    publish(LOCAL / "firestone-dec05/train-paths.json", {r["sha256"]: files_by_hash[r["sha256"]] for r in retained if r["role"] == "train"})
    assert len({r["source_game"] for r in retained}) == len(retained)
    audit = dict(protocol_sha256=protocol_hash, roles_file_sha256=roles_sha, input_files=len(rows),
                 input_bytes=sum(r["size"] for r in rows), unique_input_sha256=len(unique), input_set_sha256=digest_set(unique),
                 exactly_identical_duplicate_files_within_drop=len(rows)-len(unique),
                 games_with_multiple_distinct_payloads=sum(len(v)>1 for v in game_files.values()),
                 unique_canonical_game_keys=len(game_files),
                 signed_negative_xml_headers=sum(bool(r.get("raw_negative")) for r in rows),
                 header_and_gameentity_seed_differ_only_in_signedness=sum(bool(r.get("header_tag_alternate_encoding")) for r in rows),
                 build_mode_scenario=Counter("/".join(map(str,r["key"][:3])) for r in rows if r["key"]),
                 format=Counter(r["format"] for r in rows if "format" in r),
                 observed_game_header_fields=sorted({k for r in rows for k in r.get("header_fields",())}),
                 observed_player_header_fields=sorted({k for r in rows for k in r.get("player_fields",())}),
                 known_recorders_in_drop=len({r["recorder_group"] for r in rows if r["recorder_group"]}),
                 missing_recorder_files=sum(not r["recorder_group"] for r in rows),
                 historical_native=native_info, recent_native_exclusion_universe=Counter(recent.values()),
                 historical_firestone_games=Counter(old_role.values()),
                 historical_firestone_files_validated=len(historical_hashes),
                 historical_firestone_files_with_unknown_recorder=sum(not r["recorder_group"] for r in prior),
                 unique_hsar_keys_by_class=Counter(v for labels in registry.values() for v in labels if "hsar" in v),
                 historical_hsar_and_native_shared_keys=sum("previous_hsar" in registry[k] for k in native),
                 inputs_considered=archive_info, matches_nonexclusive=overlap_counts,
                 excluded=Counter(r["reason"] for r in files if r["role"]=="exclude"),
                 role_summary={}, retained_games=len(retained),
                 unresolved_provenance="No sampling frame, per-game inclusion criteria or regional active-player denominator in these headers. No opponent MMR or regional rank inferred. Recorder grouping is based on exact nonzero account tuples, not a unique-human claim.")
    for role in ROLES:
        part = [r for r in retained if r["role"] == role]
        assert all({x["role"] for x in retained if x["recorder_group"] == r["recorder_group"]} == {role} for r in part)
        pinned = [r for r in part if r["reason"] == "historical_recorder_role_pinned"]
        audit["role_summary"][role] = dict(source_games=len(part), recorder_groups=len({r["recorder_group"] for r in part}),
                                          games_from_role_pinned_recorders=len(pinned), historical_recorders=len({r["recorder_group"] for r in pinned}),
                                          source_set_sha256=digest_set(r["source_game"] for r in part),
                                          xml_file_set_sha256=digest_set(r["sha256"] for r in part))
    publish(OUT / "audit.json", audit)
    check_native_recorders(files, roles_sha)
    print(json.dumps(dict(retained=len(retained), roles=counts, excluded=audit["excluded"], roles_file_sha256=roles_sha)))


if __name__ == "__main__":
    freeze()
