"""Reconcile the local release-day source partition using independent server connections."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tempfile

from archive_local_boards import NATIVE_TAGS, TEXT_CHANGE, TEXT_CREATE, native_boards, native_id, native_value
from prepare_season15_curriculum import EXAM, LAST_SESSION, OUTPUT, board, digest, native_key
from read_netease_hsar import minion
from season15_hsar import visible_board


STAMP = re.compile(r"^\w (\d\d):(\d\d):(\d\d)\.(\d+)")
CONNECTION = re.compile(r"GotoGameServe.*?\baddress\s*[:=]\s*([^\s,;)]+).*?\bgame\s*[:=]\s*(\d+)\b", re.I)
GAME_FIELDS = {"GameType", "ScenarioID", "FormatType", "BuildNumber"}
NATIVE_PHASE = "end_of_first_visible_combat_setup_block"


def timestamp(line):
    h, m, s, fraction = STAMP.match(line).groups()
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1_000_000 + int(fraction.ljust(6, "0")[:6])


def connections(path):
    times, keys = [], []
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        match = CONNECTION.search(line)
        if match:
            times.append(timestamp(line))
            keys.append(match.groups())
    if times != sorted(times):
        raise ValueError("Session crosses midnight or has unordered connections")
    return times, keys


def confirm_setup(path, segment, turn, row):
    """Verify both the pre-trigger template and its ordered opposing PLAY copies."""
    current_segment = 0
    active = False
    phase = None
    controllers = set()
    units, heroes = {}, []
    entity = None
    early, early_heroes = {}, {}
    trigger_line = setup_line = last_block_end = early_block_end = None
    expected = [{k: v for k, v in m.items() if k != "position"} for m in row["minions"]]
    with path.open(encoding="utf8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            if "GameState.DebugPrintPower() - " not in line:
                continue
            event = line.split(" - ", 1)[1].strip()
            if event == "CREATE_GAME":
                current_segment += 1
                controllers = set()
                if current_segment > segment:
                    break
            if current_segment != segment:
                continue
            if event.startswith("Player EntityID="):
                controllers.add(int(event.split("PlayerID=")[1].split()[0]))
            if event.startswith("TAG_CHANGE Entity=GameEntity tag=TURN value="):
                active = int(event.rsplit("=", 1)[1]) == 2 * turn
            if not active:
                continue
            if event.startswith("TAG_CHANGE Entity=GameEntity tag=STEP value="):
                phase = event.rsplit("=", 1)[1]
                if phase == "MAIN_START_TRIGGERS":
                    trigger_line = line_number
                    early_block_end = last_block_end
                    candidates = []
                    for u in early.values():
                        stats = minion(*u)
                        candidates.append({k: v for k, v in stats.items() if k != "position"})
                    matches = sum(candidates[i:i + len(expected)] == expected for i in range(len(candidates)))
                    if matches != 1 or early_heroes.get(row["hero"]) != row["tier"] or not early_block_end:
                        raise ValueError("No unique ordered pre-trigger template with the observed hero and tier")
                if phase == "MAIN_START" and not setup_line:
                    raise ValueError("Reached combat before verifying the complete setup")
            if event.startswith("BLOCK_START BlockType=ATTACK"):
                if not (early_block_end and trigger_line and setup_line
                        and early_block_end < trigger_line < setup_line < line_number):
                    raise ValueError("Attack preceded a verified setup")
                return dict(template_confirmed_at_pre_trigger_block_end_line=early_block_end,
                            main_start_triggers_line=trigger_line, opposing_play_setup_end_line=setup_line,
                            first_attack_line=line_number, before_MAIN_START=True,
                            ordered_pre_trigger_card_stats_golden_keywords_unique_match=True,
                            pre_trigger_hero_and_tier_match=True, positions_verified_in_play=True)
            if entity and event.startswith("tag="):
                name, _, value = event[4:].partition(" value=")
                entity[2][name] = value
                continue
            if entity:
                eid, card, tags = entity
                state = {NATIVE_TAGS[k]: native_value(NATIVE_TAGS[k], v)
                         for k, v in tags.items() if k in NATIVE_TAGS}
                if (not trigger_line and tags.get("ZONE") == "SETASIDE" and len(controllers) == 2
                        and tags.get("CONTROLLER") == str(min(controllers))):
                    if tags.get("CARDTYPE") == "MINION":
                        early[eid] = (card, state)
                    elif tags.get("CARDTYPE") == "HERO" and "PLAYER_TECH_LEVEL" in tags:
                        early_heroes[card] = int(tags["PLAYER_TECH_LEVEL"])
                if (tags.get("ZONE") == "PLAY" and len(controllers) == 2
                        and max(controllers) - min(controllers) == 8
                        and tags.get("CONTROLLER") == str(max(controllers))):
                    if tags.get("CARDTYPE") == "HERO":
                        heroes.append(card)
                    elif tags.get("CARDTYPE") == "MINION":
                        units[eid] = (card, state)
                entity = None
            if event.startswith("BLOCK_START"):
                units, heroes = {}, []
            elif event == "BLOCK_END":
                last_block_end = line_number
                if phase == "MAIN_START_TRIGGERS" and not setup_line:
                    lineup = sorted((minion(*u) for u in units.values()), key=lambda m: m["position"])
                    if heroes == [row["hero"]] and lineup == row["minions"]:
                        setup_line = line_number
            elif match := TEXT_CREATE.match(event):
                entity = (int(match[1]), match[2], {})
            elif match := TEXT_CHANGE.match(event):
                eid = native_id(match[1], None)
                tracked = early if not trigger_line and eid in early else units
                if eid in tracked and match[2] in NATIVE_TAGS:
                    tag = NATIVE_TAGS[match[2]]
                    value = native_value(tag, match[3])
                    if value is not None:
                        tracked[eid][1][tag] = value
    raise ValueError("Incomplete timing witness")


def segment_metadata(path, times, keys):
    segments = {}
    spectator = False
    state = None
    with path.open(encoding="utf8", errors="replace") as stream:
        for line in stream:
            if "Begin Spectating" in line:
                spectator = True
            if "End Spectator Mode" in line:
                spectator = False
            if "GameState.DebugPrintPower() - CREATE_GAME" in line:
                now = timestamp(line)
                index = bisect_right(times, now) - 1
                if index < 0 or now - times[index] > 60_000_000:
                    raise ValueError("Unmatched connection at game-state boundary")
                state = dict(server=keys[index], join_delay_ms=(now - times[index]) // 1000,
                             spectator=spectator, mulligan=False)
                segments[len(segments) + 1] = state
            if state is not None:
                if "GameState.DebugPrintGame() - " in line:
                    key, _, value = line.split(" - ", 1)[1].strip().partition("=")
                    if key in GAME_FIELDS:
                        state[key] = value
                if "GameState.DebugPrintEntityChoices()" in line and "ChoiceType=MULLIGAN" in line:
                    state["mulligan"] = True
    return segments


def release(logs, original, target):
    orig = json.loads((original / "provenance.json").read_bytes())
    train_bytes = (original / "train.json").read_bytes()
    validation = (original / "validation.json").read_bytes()
    if (digest(train_bytes), digest(validation), digest(EXAM.read_bytes())) != (
            orig["train_sha256"], orig["validation_sha256"], orig["frozen_sha256"]):
        raise ValueError("Original release hash mismatch")
    train = json.loads(train_bytes)
    frozen_keys = {native_key(r) for r in json.loads(EXAM.read_bytes())["rows"]}
    policies = {g: dict(v) for g, v in orig["sources"].items()}
    source_keys, source_rows, observed = {}, defaultdict(dict), {}
    all_servers, eligible_servers, witnessed_segments = set(), set(), defaultdict(set)
    other_source_boards = set()
    for session in sorted(logs.glob("Hearthstone_2026_12_0*")):
        if session.name > LAST_SESSION:
            continue
        power, = session.glob("Power*log")
        times, keys = connections(session / "GameNetLogger.log")
        segments = segment_metadata(power, times, keys)
        all_servers.update(keys)
        prefix = digest(("heartstone/s15/source/" + session.name).encode())[:20]
        rows = native_boards(power, prefix)
        for number, meta in segments.items():
            if meta.get("BuildNumber") == "258741" and meta.get("GameType") == "GT_BATTLEGROUNDS":
                eligible_servers.add(meta["server"])
                witnessed_segments[meta["server"]].add((prefix, number))
        for row in rows:
            if row["client_build"] != 258741 or row["mode"] != "solo" or not row["tier"] or not row["minions"]:
                continue
            game, segment = row["game"], row["segment"]
            info = segments[segment]
            if (info["GameType"], info["BuildNumber"], info["ScenarioID"]) != (
                    "GT_BATTLEGROUNDS", "258741", "3459"):
                raise ValueError("Different build, game type or scenario")
            server_key = info["server"]
            if source_keys.setdefault(game, server_key) != server_key:
                raise ValueError("Native group spans multiple server games")
            source_rows[game][native_key(row)] = board(row)
            if policies[game]["role"] != "quarantine":
                other_source_boards.add(visible_board(row))
                continue
            if (not info["spectator"] or info["mulligan"] or row["timing"] != NATIVE_PHASE
                    or info["FormatType"] != "FT_WILD"):
                raise ValueError("Unexpected capture type in a previously unassigned fragment")
            witness = confirm_setup(power, segment, row["turn"], row)
            proof = observed.setdefault(game, [])
            proof.append(dict(turn=row["turn"], tier=row["tier"], minions=len(row["minions"]),
                              segment=segment, join_delay_ms=info["join_delay_ms"], **witness))
    if set(source_keys) != set(policies) or set(source_keys.values()) != eligible_servers:
        raise ValueError("Incomplete original game inventory")
    if len(set(source_keys.values())) != len(source_keys):
        raise ValueError("Multiple native groups coalesce to one server game")
    for game, data in source_rows.items():
        if len(data) != policies[game]["boards"] or len(data.keys() & frozen_keys) != policies[game]["frozen_boards"]:
            raise ValueError("Source rows disagree with original audit")
    if sorted(len(v) for v in observed.values()) != [1, 2]:
        raise ValueError("Unexpected partial sources")
    seen = set(other_source_boards)
    for game, proof in sorted(observed.items()):
        rows = sorted(source_rows[game].values(), key=lambda r: r["turn"])
        if len(rows) != len(proof) or any(visible_board(row) in seen for row in rows):
            raise ValueError("Repeated spectator setup")
        seen.update(visible_board(r) for r in rows)
        train["source_games"].append(game)
        train["rows"].extend(dict(r, game=game, source_game=game, split="train") for r in rows)
        policies[game].update(role="train", capture="local_spectator_partial",
                              reason="distinct original server game and verified pre-attack setup")
    train["counts_by_turn"] = dict(sorted(Counter(r["turn"] for r in train["rows"]).items()))
    train_data = serialize(train)
    identity = dict(build=258741, mode="GT_BATTLEGROUNDS", scenario_id=3459, spectator_format="FT_WILD",
                    cutoff_session=LAST_SESSION, all_builds_server_games=len(all_servers),
                    distinct_release_solo_server_games=len(eligible_servers),
                    join="latest timestamped GotoGameServe endpoint and game number before each CREATE_GAME",
                    privacy="endpoint, game number, player IDs and spectator keys omitted",
                    server_side_hotfix="not independently identified by these native logs",
                    observer_limit="partial local observations; recorder participation, opponent MMR, hidden effects, hand and counters unavailable",
                    games={g: dict(role=policies[g]["role"], capture=policies[g].get("capture", "original release"),
                                   native_segments=len(witnessed_segments[key]),
                                   observed_spectator_setups=observed.get(g, []))
                           for g, key in sorted(source_keys.items())})
    identity_bytes = serialize(identity)
    provenance = dict(orig, sources=policies, release="v2", parent_train_sha256=orig["train_sha256"],
                      train_sha256=digest(train_data), source_identity_sha256=digest(identity_bytes),
                      split_unit="original server game; one-to-one with native source group IDs across all roles",
                      previous_quarantine_released_as="training-only partial spectator setups")
    files = {"train.json": train_data, "validation.json": validation,
             "source-identity.json": identity_bytes, "provenance.json": serialize(provenance)}
    if target.exists():
        if any(not (target / k).is_file() or (target / k).read_bytes() != v for k, v in files.items()):
            raise ValueError("Existing release differs; preserve it")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            prepared = Path(tmp) / "release"
            prepared.mkdir()
            for k, v in files.items():
                (prepared / k).write_bytes(v)
            prepared.rename(target)
    print(json.dumps(dict(new_sources=len(observed), new_setups=sum(map(len, observed.values())),
                          hashes={k: digest(v) for k, v in files.items()}), indent=2))


def serialize(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, default=Path("E:/Battle.net/Hearthstone/Logs"))
    ap.add_argument("--original", type=Path, default=OUTPUT)
    ap.add_argument("--out", type=Path, default=OUTPUT / "v2")
    args = ap.parse_args()
    release(args.logs, args.original, args.out)
