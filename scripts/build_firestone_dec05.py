"""Release the December 5 training, validation and holdout banks from frozen source roles."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import io
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

from build_firestone_season15_bank import (
    RULES, SMOKE_SEED, convert, counts, group_hash, save, sha, smoke_games, state_signature,
)
from decode_firestone_dec05 import LOCAL, file_sha
from index_firestone_dec05_native import visual_sha
from read_firestone_season15 import HOME_DATA
from archive_local_boards import native_boards


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/curriculum-37.2/firestone-dec05/banks"
OLD = ROOT / "results/diagnosis-37.2/opponents"
STAGE5 = ROOT / "results/curriculum-37.2/stage5"
ROLES = ("train", "validation", "holdout")


def read(path):
    return json.loads(path.read_bytes())


def legacy_native_sources():
    """Reuse the original native reader on archived files without writing plaintext logs."""
    class ArchiveLog:
        def __init__(self, archive, name):
            self.archive, self.name = archive, name

        def open(self, **kwargs):
            return io.TextIOWrapper(self.archive.open(self.name), **kwargs)

    archive = HOME_DATA / "dec02-parity/replay-inputs-20261202.zip"
    identity = read(REPORT.parent / "identity/audit.json")
    if file_sha(archive) != identity["historical_native"]["archive_sha256"]:
        raise ValueError("Historical native archive changed")
    known = read(OLD / "v2/provenance.json")["sources"]
    prefix_set = {gid.rsplit("-",1)[0] for gid in known}
    by_source = defaultdict(set)
    with ZipFile(archive) as reader:
        for name in reader.namelist():
            if not name.endswith("/Power_old.log"):
                continue
            prefix = sha(("heartstone/s15/source/" + name.split("/")[1]).encode())[:20]
            if prefix not in prefix_set:
                continue
            for row in native_boards(ArchiveLog(reader, name),prefix):
                if (row["client_build"] != 258741 or row["mode"] != "solo" or not row["tier"] or not row["minions"]):
                    continue
                if row["game"] not in known:
                    raise ValueError("Unidentified historical game in archive")
                by_source[row["game"]].add(visual_sha(row))
    if set(known) != set(by_source):
        raise ValueError("Historical native grouping did not recover all protected sources")
    return by_source


def prior_signatures():
    """The central exam does not store lobby IDs; additionally index source-labelled raw streams."""
    sources = defaultdict(set)
    sections = {}
    native = read(OLD / "v2/provenance.json")

    def add(label, path, expected):
        if file_sha(path) != expected:
            raise ValueError(f"Changed prior release: {label}")
        rows = read(path)["rows"]
        for row in rows:
            key = visual_sha(row)
            gid = row.get("source_game", row.get("game")) or "unattributed-board-" + key
            sources[label, gid].add(key)
        sections[label] = dict(rows=len(rows), sha256=expected)

    for role in ("train", "validation"):
        add("native-v2/" + role, OLD / "v2" / (role + ".json"), native[role + "_sha256"])
    add("native-v2/frozen", ROOT / "results/patch-37.2/transfer/exam-boards.json", native["frozen_sha256"])
    recovered = legacy_native_sources()
    originals = set()
    for gid, keys in recovered.items():
        category = native["sources"][gid]["role"]
        sources["native-v2-original/" + category, gid].update(keys)
        if category == "frozen":
            originals.update(keys)
    if not {visual_sha(r) for r in read(ROOT / "results/patch-37.2/transfer/exam-boards.json")["rows"]} <= originals:
        raise ValueError("Unable to reconstruct every sealed legacy board under its source lobby")
    fire = read(OLD / "firestone-258741/release.json")
    for role, detail in fire["roles"].items():
        add("old-firestone/" + role, HOME_DATA / "firestone-258741" / (role + ".json"), detail["sha256"])
    path = HOME_DATA / "firestone-intake/games.jsonl"
    if file_sha(path) != fire["source_sha256"]:
        raise ValueError("Changed original Firestone round extraction")
    for line in path.read_bytes().splitlines():
        game = json.loads(line)
        sources["old-firestone/strict-xml", game["source_game"]].update(visual_sha(r) for r in game["rows"])
    reserves = read(STAGE5 / "intake.json")
    for role, detail in reserves["roles"].items():
        add("native-dec05/" + role, HOME_DATA / "stage5-native-20261205/banks" / (role + ".json"),
            detail["bank_sha256"])
    extra = read(LOCAL / "native-overlap-index.json")
    for gid, keys in extra["source_signatures"].items():
        label = "native-HSAR" if gid.startswith("hsar-") else "native-dec05/all-raw"
        sources[label, gid].update(keys)
    reverse = defaultdict(set)
    for prior, keys in sources.items():
        for key in keys:
            reverse[key].add(prior)
    return reverse, dict(banks=sections, original_native_sources_recovered=len(recovered),
                         frozen_native_rounds_recovered=sections["native-v2/frozen"]["rows"],
                         raw_strict_old_firestone_sha256=fire["source_sha256"],
                         additional_native_index_sha256=file_sha(LOCAL / "native-overlap-index.json"),
                         **{k:v for k,v in extra.items() if k != "source_signatures"})


def read_inputs(roles_path):
    decoded = read(LOCAL / "decode-index.json")
    if file_sha(roles_path) != read(REPORT.parent / "identity/audit.json")["roles_file_sha256"]:
        raise ValueError("Roles do not match independent source identity receipt")
    corrected = {r["xml_sha256"]:r for r in read(LOCAL / "reconnect-index.json")["files"]}
    if set(corrected) != {r["xml_sha256"] for r in decoded["per_file"] if r["status"] == "decoded"}:
        raise ValueError("Incomplete reconnect readback")
    roles = read(roles_path)["files"]
    indexed = {r["xml_sha256"]:r for r in decoded["per_file"]}
    if (len(indexed) != decoded["files"] or len(roles) != len(indexed)
            or set(indexed) != {r["sha256"] for r in roles}):
        raise ValueError("Source roles and input file ledger differ")
    games, assignments, excluded = {}, {}, []
    source_rejects = Counter()
    for role in roles:
        digest = role["sha256"]
        path = LOCAL / "decoded" / (digest + ".json")
        if file_sha(path) != indexed[digest]["decoded_sha256"]:
            raise ValueError("Decoded file hash changed")
        record = read(path)
        if record["xml_sha256"] != digest:
            raise ValueError("Cache key mismatch")
        game = record.get("game")
        if game and corrected[digest]["changed"]:
            overlay = LOCAL / "reconnect-overlay" / (digest + ".json")
            if file_sha(overlay) != corrected[digest]["new_game_sha256"]:
                raise ValueError("Reconnect overlay hash changed")
            game = read(overlay)
        if game and (game["source_game"] != role["source_game"] or game["payload_sha256"] != digest):
            raise ValueError("Decoder and role key disagree")
        if role["role"] == "exclude":
            source_rejects["identity/" + role["reason"]] += 1
            if game:
                excluded.append(game)
            continue
        if role["role"] not in ROLES:
            raise ValueError("Unknown assigned role")
        if game is None:
            source_rejects["decoder/" + record["reason"]] += 1
            continue
        if (game["build"], game["game_type"], game["scenario"]) != (258741, 23, 3459):
            raise ValueError("Role includes an ineligible game")
        gid = game["source_game"]
        if gid in games:
            raise ValueError("Duplicate accepted source")
        if len({r["turn"] for r in game["rows"]}) != len(game["rows"]):
            raise ValueError("Duplicate source turn after reconnect handling")
        games[gid] = game
        assignments[gid] = role
    return decoded, games, assignments, excluded, source_rejects


def content_check(games, assignments, excluded):
    prior, coverage = prior_signatures()
    for game in excluded:
        if game["source_game"] in games:
            raise ValueError("Canonical active source also appears in source exclusions")
        for row in game["rows"]:
            prior[visual_sha(row)].add(("excluded-incoming", game["source_game"]))
    new = defaultdict(list)
    for gid, game in games.items():
        for row in game["rows"]:
            if row["source_game"] != gid:
                raise ValueError("Invalid source inside round")
            new[visual_sha(row)].append((gid, row["turn"]))
    old_pairs, new_pairs = defaultdict(set), defaultdict(set)
    old_hits = defaultdict(set)
    for key, occurrences in new.items():
        for gid, turn in occurrences:
            # Several tools may contain the same original capture. Never add their turn counts together.
            for protected in prior.get(key, ()):
                old_pairs[gid, protected].add(turn)
                old_hits[gid, turn].add(protected[0])
        for (gid, turn), (other, second_turn) in combinations(sorted(occurrences), 2):
            if turn != second_turn or gid == other:
                raise ValueError("Unexpected visual key or repeated source turn")
            new_pairs[gid, other].add(turn)
    quarantine = set()
    for (gid, _), turns in old_pairs.items():
        if len(turns) > 1:
            quarantine.add(gid)
    for pair, turns in new_pairs.items():
        if len(turns) > 1:
            quarantine.update(pair)
    drop = {key:"protected_source_single_turn_match" for key in old_hits}
    for (a, b), turns in new_pairs.items():
        if assignments[a]["role"] != assignments[b]["role"]:
            for gid in (a,b):
                for turn in turns:
                    drop.setdefault((gid,turn), "cross_role_single_turn_match")
    report = dict(protected=coverage, single_matching_turn_in_prior_source_pairs=sum(
            len(v) == 1 for v in old_pairs.values()),
            exposed_prior_categories_by_distinct_incoming_turn=dict(sorted(Counter(
                role for labels in old_hits.values() for role in labels).items())),
            multi_turn_prior_pairs=sum(len(v) > 1 for v in old_pairs.values()),
            single_turn_new_source_pairs=sum(len(v) == 1 for v in new_pairs.values()),
            multi_turn_new_source_pairs=sum(len(v) > 1 for v in new_pairs.values()),
            multi_turn_quarantined_new_sources=len(quarantine),
            single_turn_snapshots_removed_by_turn=dict(sorted(Counter(t for gid,t in drop if gid not in quarantine).items())),
            single_turn_snapshots_removed_by_reason=dict(Counter(v for (gid,_),v in drop.items() if gid not in quarantine)),
            method="Match turn, opposing hero, ordered card IDs, attack, health and golden status. Two or more distinct turns matching one pair quarantine incoming sources; a single old or cross-partition match removes only the incoming matching turn(s). Within-role one-turn coincidences are retained. Native original logs restore the source of all 116 old exam boards; archived HSAR and December native originals also contribute signatures.")
    return quarantine, drop, report


def build(roles_path):
    sys.path.insert(0, str(HOME_DATA / ".venv/Lib/site-packages"))
    import orjson
    import taverngym as gym
    from bgagent.library import inject
    from bgagent.replay import EntryBuilder
    from evaluate_season15_transfer import recorded_exam

    index, games, assignments, excluded, source_rejects = read_inputs(roles_path)
    quarantine, drop, overlap = content_check(games, assignments, excluded)
    engine = gym.build_info()["source_hash"]
    if gym.game_version() != "37.2.0.258741" or engine != "6c2afe6701810e7c":
        raise ValueError("Wrong native engine")
    catalog = json.loads(gym.catalog_json())
    cards = {c["id"]: c for c in catalog}
    builder = EntryBuilder()
    builder.kw_bit["RESILIENT"] = 1 << 12
    builder.tag_mask |= builder.kw_bit["RESILIENT"]
    env = gym.BatchEnv(1, seed=SMOKE_SEED, controlled=(0, 1), config=RULES, threads=1)
    base = env.save(0)
    checks, reason_counts, methods = Counter(), Counter(), Counter()
    accepted, rejected = defaultdict(list), defaultdict(dict)
    for gid, game in sorted(games.items()):
        for row in game["rows"]:
            turn = row["turn"]
            why = "source_quarantine" if gid in quarantine else drop.get((gid,turn))
            if why is None:
                entry, expected, why = convert(row, cards, builder)
            if why:
                rejected[gid][turn] = why
                reason_counts[why] += 1
                continue
            state = orjson.loads(base)
            inject(state["game"], 1, entry, scale=1.)
            env.load(0, orjson.dumps(state).decode())
            player = orjson.loads(env.save(0))["game"]["players"][1]
            if (player["tier"] != row["tier"] or state_signature(player["board"], builder.tag_mask) != expected
                    or any(m["mission"] != 0 or m["mission_done"] for m in player["board"])):
                raise ValueError("Native roundtrip changed visible fields or Mission defaults")
            accepted[gid].append(row)
            checks["boards"] += 1
            checks["minions"] += len(expected)
            checks["golden"] += sum(m["golden"] for m in row["minions"])
            checks["resilient"] += sum("RESILIENT" in m["keywords"] for m in row["minions"])
            checks["with_first_attack_witness"] += int(row["phase_proof"]["first_attack"] is not None)
            methods[row["phase_proof"]["method"]] += 1
    for gid in games:
        if not accepted[gid]:
            source_rejects["multi_turn_source_quarantine" if gid in quarantine else "no_usable_rows"] += 1
    reports, role_visuals, active_recorders = {}, {}, {}
    for role in ROLES:
        assigned = [games[g] for g in sorted(assignments) if assignments[g]["role"] == role]
        ids = [g["source_game"] for g in assigned if accepted[g["source_game"]]]
        rows = [dict(r, game=gid, split=role) for gid in ids for r in accepted[gid]]
        role_visuals[role] = {visual_sha(r) for r in rows}
        active_recorders[role] = {assignments[gid]["recorder_group"] for gid in ids}
        bank_path = LOCAL / "banks" / (role + ".json")
        per_turn = dict(sorted(Counter(r["turn"] for r in rows).items()))
        digest = save(bank_path, dict(build=258741, role=role, source_games=ids, counts_by_turn=per_turn, rows=rows))
        bank, info = recorded_exam(bank_path, catalog)
        if info["unique_boards"] != len(rows) or info["rejected"]:
            raise ValueError("Released bank has inconsistent loader counts")
        if role == "train":
            smoke = smoke_games(gym, bank)
        reports[role] = dict(sha256=digest, source_set_sha256=group_hash(ids), source_games=len(ids),
                             boards=len(rows), recorder_groups=len(active_recorders[role]), counts_by_turn=per_turn,
                             assigned_decodable_rounds=counts(assigned, accepted, rejected))
    for a,b in combinations(ROLES,2):
        if role_visuals[a] & role_visuals[b] or active_recorders[a] & active_recorders[b]:
            raise ValueError("Remaining cross-role board or source-recorder group")
    admitted = sum(v["source_games"] for v in reports.values())
    if admitted + sum(source_rejects.values()) != index["files"]:
        raise ValueError("Source totals differ")
    status = dict(files=index["files"], bytes=index["bytes"], decodable=index["status_counts"],
                  frozen_assignment_decodable=len(games), source_rejections=dict(source_rejects),
                  admitted_source_games=admitted, admitted_boards=checks["boards"],
                  strict_xml_rows_from_assignment=sum(len(g["rows"]) for g in games.values()),
                  row_rejections_after_strict_xml=dict(reason_counts),
                  reconnect_sections_over_one=sum(g["segments"]>1 for g in games.values()),
                  source_turns_with_repeated_observations=sum(len(g["repeated_combat_turns"]) for g in games.values()))
    receipt = dict(build=258741, game_type=23, scenario=3459, native_hash=engine,
                   decoder_index_sha256=file_sha(LOCAL / "decode-index.json"), roles_sha256=file_sha(roles_path),
                   identity_assignment="Predeclared source/recorder group role. Filtering may only exclude source/turns.",
                   inventory=status, overlap=overlap, roles=reports,
                   verification=dict(native_readback=dict(checks), phase_methods=dict(methods),
                       flattened_gameentity_reconnect_readback=read(LOCAL / "reconnect-index.json")["summary"],
                       reconnect_index_sha256=file_sha(LOCAL / "reconnect-index.json"),
                       training_only_smoke=smoke, candidate_models_evaluated=0,
                       cross_role_recorder_and_full_visible_board_intersections=0),
                   limitations=["Only observed board snapshots are injected. Opposing hand, private counters and Mission progress are unavailable. Native Missions start at zero/incomplete; seat hero and private state remain native.",
                      "Original review selection and opponent ratings are unknown at row level. This batch alone does not identify a percentile or independent population performance.",
                      "Mode/build verified with unknown server hotfix state. Missing or unproved pretrigger and reconnect turns are retained only as local diagnostics. Turn-wise re-sampling does not reconstruct one human's economy."])
    save(REPORT / "release.json", receipt)
    print(json.dumps(dict(status=status, roles={r:(v["source_games"],v["boards"]) for r,v in reports.items()})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", type=Path, default=LOCAL / "roles.json")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    build(parser.parse_args().roles)
