"""Build source-isolated 258741 evaluation reserves from the preregistered local capture.

Only structural reads of candidate exams are performed. No trained policy is loaded.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from hearthstone.enums import GameTag as T, GameType, Step, Zone
from archive_local_boards import NATIVE_TAGS, TEXT_CHANGE, TEXT_CREATE, TEXT_SHOW, native_id, native_value
from build_firestone_season15_bank import RULES, convert, save, signature, state_signature
from check_firestone_local_overlap import read_firestone
from read_firestone_season15 import Decoder, HOME_DATA, public_cards
from read_netease_hsar import fields, power_events, tags
from season15_hsar import visible_board
from snapshot_stage5_client_inputs import LOCAL, REPORT, ROOT
from verify_season15_source_groups import CONNECTION, GAME_FIELDS, timestamp


NATIVE = ROOT / "results/diagnosis-37.2/opponents"
EXAM = ROOT / "results/patch-37.2/transfer/exam-boards.json"
GAME_ENTITY = re.compile(r"GameEntity EntityID=(\d+)")
PLAYER = re.compile(r"Player EntityID=\d+ PlayerID=(\d+)")
HIDE = re.compile(r"HIDE_ENTITY - Entity=(.*?) tag=ZONE value=(\w+)")
POWER = " GameState.DebugPrintPower() - "
SOURCE_TAGS = dict(NATIVE_TAGS, STEP=T.STEP, GAME_SEED=2042)
SESSION_DAY = 86400 * 1_000_000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def source_id(seed):
    return sha(f"stage5/258741/23/3459/{seed}".encode())[:24]


def time_in_session(line, start):
    value = timestamp(line)
    return value + SESSION_DAY if value < start - SESSION_DAY // 2 else value


def connection_table(ar, start):
    times, keys = [], []
    with ar.open("GameNetLogger.log") as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8", errors="replace"):
            if match := CONNECTION.search(line):
                times.append(time_in_session(line, start))
                keys.append(match.groups())
    if times != sorted(times):
        raise ValueError("Nonchronological network stream")
    return times, keys


def tag_value(name, text):
    if name == "STEP" and text in Step.__members__:
        return T.STEP, int(Step[text])
    tag = SOURCE_TAGS.get(name)
    return (tag, native_value(tag, text)) if tag is not None else (None, None)


class Segment:
    def __init__(self, key, spectator):
        self.server = key
        self.spectator = spectator
        self.mulligan = self.turn_one = False
        self.meta = {}
        self.seed = self.pending = None
        self.d = Decoder()

    def flush(self):
        if self.pending is None:
            return
        kind, eid, card, values = self.pending
        self.pending = None
        d = self.d
        if kind == "game":
            d.raw_turn = values.get(T.TURN)
            if values.get(2042) is not None:
                self.seed = values[2042] % (2**32)
        elif d.round:
            if kind == "full" and d.blocks and len(d.players) == 2 and max(d.players) - min(d.players) == 8:
                d.round.create(eid, card, values, min(d.players), max(d.players), d.blocks[-1])
            elif kind == "show":
                d.round.update(eid, card, values)

    def process(self, s, index):
        d = self.d
        d.event = index
        if self.pending and s.startswith("tag="):
            name, sep, value = s[4:].partition(" value=")
            if sep:
                tag, val = tag_value(name, value.split(" ", 1)[0])
                if val is not None:
                    self.pending[3][tag] = val
            return
        self.flush()
        if m := GAME_ENTITY.fullmatch(s):
            d.game_entity = int(m[1])
            self.pending = ("game", d.game_entity, "", {})
        elif m := PLAYER.match(s):
            d.players.add(int(m[1]))
        elif s.startswith("BLOCK_START "):
            d.blocks.append(index)
            if d.round and "BlockType=ATTACK " in s and d.round.attack is None:
                d.round.attack = index
        elif s == "BLOCK_END":
            if d.blocks:
                block = d.blocks.pop()
                if d.round and d.round.block == block and d.round.close is None:
                    d.round.finish_block(index)
        elif m := TEXT_CHANGE.match(s):
            eid = native_id(m[1], d.game_entity)
            tag, val = tag_value(m[2], m[3])
            if eid is not None and val is not None:
                if eid == d.game_entity and tag == T.TURN and val == 1:
                    self.turn_one = True
                d.tag_change(eid, tag, val)
        elif d.round and (m := TEXT_CREATE.match(s)):
            self.pending = ("full", int(m[1]), m[2] if m[2] in public_cards() else "", {})
        elif d.round and (m := TEXT_SHOW.match(s)):
            eid = native_id(m[1], d.game_entity)
            if eid is not None:
                self.pending = ("show", eid, m[2] if m[2] in public_cards() else "", {})
        elif d.round and (m := HIDE.match(s)):
            eid, zone = native_id(m[1], d.game_entity), m[2]
            if eid is not None and zone in Zone.__members__:
                d.round.update(eid, "", {T.ZONE: int(Zone[zone])})

    def finish(self):
        self.flush()
        self.d.finish_round()
        return self


def read_session(session, capture_boards):
    h, m, s = map(int, session.split("_")[-3:])
    start = ((h * 60 + m) * 60 + s) * 1_000_000
    with ZipFile(LOCAL / "originals" / (session + ".zip")) as ar:
        times, keys = connection_table(ar, start)
        current, spectator = None, False
        with ar.open("Power_old.log") as stream:
            for index, line in enumerate(io.TextIOWrapper(stream, encoding="utf-8", errors="replace"), 1):
                if "Begin Spectating" in line:
                    spectator = True
                elif "End Spectator Mode" in line:
                    spectator = False
                if POWER in line:
                    event = line.split(POWER, 1)[1].strip()
                    if event == "CREATE_GAME":
                        if current:
                            yield current.finish()
                        now = time_in_session(line, start)
                        conn = bisect_right(times, now) - 1
                        key = keys[conn] if conn >= 0 and now - times[conn] <= 60_000_000 else None
                        current = Segment(key, spectator)
                    elif current and (capture_boards or current.seed is None):
                        current.process(event, index)
                elif current and "GameState.DebugPrintGame() - " in line:
                    key, _, value = line.strip().split(" - ", 1)[1].partition("=")
                    if key in GAME_FIELDS:
                        current.meta[key] = value
                elif current and "GameState.DebugPrintEntityChoices()" in line and "ChoiceType=MULLIGAN" in line:
                    current.mulligan = True
        if current:
            yield current.finish()


def source_registry():
    registry = defaultdict(set)
    archive_stats = {}
    payload_keys = {}
    roots = {
        "install_replays": Path("E:/Battle.net/Hearthstone/HsReplay"),
        "box_replays": Path.home() / "OneDrive/Documents/HSAng/replays",
        "archived_local_hsar": Path.home() / ".local/share/heartstone-stage-a/real-board-downloads/local/hsar/raw",
    }
    old_streams = {s["stream_sha256"] for s in json.loads((NATIVE / "local-intake-20261202.json").read_bytes())["streams"]}
    for label, directory in roots.items():
        count = Counter()
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            raw = path.read_bytes()
            if raw[:4] != b"HSAR":
                continue
            count["HSAR"] += 1
            head = {k: v for k,v in fields(raw[4:]) if k in (2,3,23)}
            if head.get(2) != b"37.2.0.0" or head.get(3) != GameType.GT_BATTLEGROUNDS:
                continue
            count["version_solo"] += 1
            payload = head[23]
            stream = sha(payload)
            if stream not in payload_keys:
                keys = set()
                for kind, packet in power_events(payload):
                    if kind == 5:
                        ge = next(v for k,v in fields(packet) if k == 1)
                        seed = tags(v for k,v in fields(ge) if k == 2).get(2042)
                        if seed:
                            keys.add(seed % (2**32))
                if len(keys) != 1:
                    raise ValueError("Unlinked binary stream")
                payload_keys[stream] = keys.pop()
            registry[payload_keys[stream]].add("previous_hsar" if stream in old_streams else "incoming_hsar")
        archive_stats[label] = dict(count)
    xml = Path("E:/Downloads/Firestone-37.2-68-XML")
    existing = json.loads((NATIVE / "firestone-258741/source-overlap.json").read_bytes())
    registered = {h for g in existing["groups"] for h in g["xml_sha256"]}
    seen = set()
    for path in sorted(xml.glob("*.xml")):
        key, _, _, digest = read_firestone(path)
        if digest not in registered:
            raise ValueError("New XML needs a separately verified allocation")
        if key[1] == 23:
            registry[key[3]].add("previous_xml")
        seen.add(digest)
    if seen != registered:
        raise ValueError("Registered Firestone hashes differ")
    archive_stats["authorized_xml"] = dict(files=len(seen), registered=len(registered))
    return registry, archive_stats


def exposed_signatures():
    releases = json.loads((NATIVE / "v2/provenance.json").read_bytes())
    sources = [(NATIVE / "v2/train.json", releases["train_sha256"]),
               (NATIVE / "v2/validation.json", releases["validation_sha256"]),
               (EXAM, releases["frozen_sha256"])]
    fire = json.loads((NATIVE / "firestone-258741/release.json").read_bytes())
    for role, detail in fire["roles"].items():
        sources.append((HOME_DATA / "firestone-258741" / (role + ".json"), detail["sha256"]))
    results = set()
    for path, expected in sources:
        raw = path.read_bytes()
        if sha(raw) != expected:
            raise ValueError("Prior split hash mismatch")
        results.update(visible_board(r) for r in json.loads(raw)["rows"])
    return results


def verify_injections(rows_by_role):
    sys.path.insert(0, str(HOME_DATA / ".venv/Lib/site-packages"))
    import orjson
    import taverngym as gym
    from bgagent.library import inject
    from bgagent.replay import EntryBuilder
    if gym.game_version() != "37.2.0.258741" or gym.build_info()["source_hash"] != "6c2afe6701810e7c":
        raise ValueError("Wrong simulator build")
    env = gym.BatchEnv(1, seed=650711, controlled=(0,1), config=RULES, threads=1)
    base = env.save(0)
    cards = {c["id"]: c for c in json.loads(gym.catalog_json())}
    builder = EntryBuilder()
    builder.kw_bit["RESILIENT"] = 1 << 12
    builder.tag_mask |= builder.kw_bit["RESILIENT"]
    ok, rejected = defaultdict(list), Counter()
    for role, rows in rows_by_role.items():
        for row in rows:
            entry, expected, reason = convert(row, cards, builder)
            if reason:
                rejected[reason] += 1
                continue
            state = orjson.loads(base)
            inject(state["game"], 1, entry, scale=1.)
            env.load(0, orjson.dumps(state).decode())
            actual = orjson.loads(env.save(0))["game"]["players"][1]
            if actual["tier"] != row["tier"] or state_signature(actual["board"], builder.tag_mask) != expected:
                raise ValueError("Native readback differs from the recorded board")
            ok[role].append(row)
    return ok, rejected


def build():
    plan_file = REPORT / "intake-plan.json"
    roles = json.loads(plan_file.read_bytes())["native_session_roles"]
    registry, archive_stats = source_registry()
    prior_boards = exposed_signatures()
    stats = Counter()
    membership = defaultdict(set)
    queues = defaultdict(lambda: defaultdict(list))
    starts, servers = defaultdict(set), defaultdict(set)
    seed_to_server = defaultdict(set)
    missing_linked_server, missing_linked_seed = set(), set()
    for session, role in roles.items():
        for seg in read_session(session, role != "rules_development"):
            stats["all_segments"] += 1
            if (seg.meta.get("BuildNumber"), seg.meta.get("GameType"), seg.meta.get("ScenarioID")) != (
                    "258741", "GT_BATTLEGROUNDS", "3459"):
                stats["other_mode_build_scenario_segments"] += 1
                continue
            stats["solo_segments"] += 1
            if seg.server is None or not seg.seed:
                stats["unmatched_segments"] += 1
                if seg.server:
                    missing_linked_server.add(seg.server)
                if seg.seed:
                    missing_linked_seed.add(seg.seed)
                continue
            seed = seg.seed
            membership[seed].add(role)
            servers[seg.server].add(seed)
            seed_to_server[seed].add(seg.server)
            if seg.spectator:
                stats["spectator_segments"] += 1
                continue
            if seg.mulligan and seg.turn_one:
                starts[seed].add(session)
            for turn, candidates in seg.d.rounds.items():
                queues[seed][turn].extend(candidates)
    bad_link = set(missing_linked_seed)
    for server, seeds in servers.items():
        if len(seeds) > 1 or server in missing_linked_server:
            bad_link.update(seeds)
    bad_link.update(k for k,v in seed_to_server.items() if len(v) != 1)
    stats["distinct_original_keys"] = len(membership)
    reasons, rejects, potential = {}, Counter(), defaultdict(list)
    for seed, known in membership.items():
        if "rules_development" in known:
            reasons[seed] = "rule_development_session"
        elif len(known) != 1:
            reasons[seed] = "cross_reserve_role"
        elif registry[seed] & {"previous_xml","previous_hsar"}:
            reasons[seed] = "previous_source_key"
        elif seed in bad_link:
            reasons[seed] = "ambiguous_source_link"
        elif not starts[seed]:
            reasons[seed] = "no_non_spectator_fresh_mulligan_and_turn_one"
        if seed in reasons:
            continue
        for turn, candidates in sorted(queues[seed].items()):
            good = [r for r,_ in candidates if r]
            if not good:
                rejects[sorted({why for _,why in candidates})[0]] += 1
                continue
            if len(good) != len(candidates) or len({signature(r) for r in good}) != 1:
                rejects["conflicting_or_incomplete_repeat"] += 1
                continue
            role, = known
            row = dict(good[0], source_game="native-" + source_id(seed), split=role)
            if visible_board(row) in prior_boards:
                reasons[seed] = "overlap_previously_exposed_board"
            potential[seed].append(row)
        if not potential[seed]:
            reasons[seed] = "no_strict_pretrigger_rows"
    # A reused setup across different source identities needs review, including rare early-board coincidences.
    by_visual = defaultdict(set)
    for seed, rows in potential.items():
        for row in rows:
            by_visual[visible_board(row)].add(seed)
    for collision in by_visual.values():
        if len(collision) > 1:
            for seed in collision:
                reasons.setdefault(seed, "candidate_content_collision")
    rows_by_role = defaultdict(list)
    for seed in sorted(potential, key=source_id):
        if seed not in reasons:
            role, = membership[seed]
            rows_by_role[role].extend(potential[seed])
    accepted, native_rejects = verify_injections(rows_by_role)
    artifact_roles = {}
    kept_ids = set()
    timing = []
    for role in ("promotion_reserve", "later_reserve"):
        rows = accepted[role]
        ids = sorted({r["source_game"] for r in rows})
        kept_ids.update(ids)
        timing.extend(dict(role=role, source_game=r["source_game"], turn=r["turn"],
                           board_sha256=signature(r), proof=r["phase_proof"]) for r in rows)
        counts = dict(sorted(Counter(r["turn"] for r in rows).items()))
        rows = [dict(turn=r["turn"], hero=r["hero"], tier=r["tier"], minions=r["minions"],
                     source_game=r["source_game"], game=r["source_game"], split=role) for r in rows]
        bank = dict(build=258741, role=role, source_games=ids, counts_by_turn=counts, rows=rows)
        file_hash = save(LOCAL / "banks" / (role + ".json"), bank)
        artifact_roles[role] = dict(source_games=len(ids), boards=len(rows), source_ids=ids,
                                    counts_by_turn=counts, bank_sha256=file_hash)
    for seed in membership:
        if seed not in reasons and "native-" + source_id(seed) not in kept_ids:
            reasons[seed] = "no_native_compatible_rows"
    if len(kept_ids) + len(reasons) != len(membership):
        raise AssertionError("Source counts do not reconcile")
    save(LOCAL / "timing-proof.json", dict(
        timing="Strict original Power_old.log line indices, recorded at completed opposing PLAY setup. "
        "Require close before MAIN_START and attack, and a unique pretrigger ordered template when applicable.",
        missing=["opposing hidden hand", "private effect counters", "opponent rating", "server-only hotfix"],
        records=timing))
    return dict(build=258741, native_hash="6c2afe6701810e7c", plan_sha256=sha(plan_file.read_bytes()),
                local_raw_receipt_sha256=sha((LOCAL / "raw-receipt.json").read_bytes()),
                raw_sessions=len(roles), segment_inventory=dict(stats), new_source_accounting={
                  "admitted":len(kept_ids), "other":dict(sorted(Counter(reasons.values()).items()))},
                source_exclusions={"native-"+source_id(s):v for s,v in sorted(reasons.items(),key=lambda x:source_id(x[0]))},
                native_origin="Exact-build mode and scenario, timestamped connection and opening GAME_SEED; same lobby across joins collapsed. Admitted sources have a non-spectator hero-selection and observed raw TURN=1 two or more days after prior native cutoff.",
                prior_native="Old native inputs have rotated out of client Logs. Admission uses a new dated fresh start plus disjoint whole-board signatures of all prior published roles. The existing earlier native ledger did not publish raw seed/server pairs.",
                other_inputs=archive_stats, distinct_incoming_hsar_keys_without_native_match=sum(
                    "incoming_hsar" in assigned and key not in membership for key,assigned in registry.items()),
                cross_tool={"previous_xml_keys_matched":sum("previous_xml" in registry[k] for k in membership),
                    "previous_hsar_keys_matched":sum("previous_hsar" in registry[k] for k in membership),
                    "distinct_earlier_board_signatures":len(prior_boards)},
                timing_rejections=dict(sorted(rejects.items())), native_rejections=dict(native_rejects),
                roles=artifact_roles, candidate_models_evaluated=0,
                limitations=["Single local capture installation. No measured opponent MMR, target percentile, independent server hotfix ID or bound on source sampling error.",
                    "Only non-spectator verified opponent setups are emitted. No opposing hand, hidden counters or exact client reconstruction of all private effects.",
                    "Both reserves are separate source games and time slices from the two rule-development sessions. Metadata and rule occurrence counts across all sessions may have been reviewed; no model outcome was opened."])


if __name__ == "__main__":
    result = build()
    save(REPORT / "intake.json", result)
    print(json.dumps({"accounting":result["new_source_accounting"],"roles":{r:(d["source_games"],d["boards"])
        for r,d in result["roles"].items()}},indent=2))
