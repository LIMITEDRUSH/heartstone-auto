"""Repeat raw-field checks on training sources and identify unsupported visible card IDs in all splits."""
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path
from unittest.mock import patch

from audit_firestone_season15_fields import read_xml
from build_firestone_dec05 import REPORT, ROLES, read, read_inputs
from build_firestone_season15_bank import save
from check_stage3_replay_view import DisplayRound, EXTRA, decoder_for
from decode_firestone_dec05 import LOCAL, file_sha
import read_firestone_season15 as replay
from season15_data import release_tags


def check():
    root = replay.HOME_DATA
    sys.path.insert(0, str(root / ".venv/Lib/site-packages"))
    import taverngym as t
    if t.game_version() != "37.2.0.258741" or t.build_info()["source_hash"] != "6c2afe6701810e7c":
        raise ValueError("Unexpected verification engine")
    release = read(REPORT / "release.json")
    cards = {r["id"]:r for r in json.loads(t.catalog_json())}
    public = {r["id"]:r for r in read(root / "inputs/258741-en.json")}
    tags = release_tags(root / "inputs/CardDefs.Bacon.xml")
    train_path = LOCAL / "banks/train.json"
    if file_sha(train_path) != release["roles"]["train"]["sha256"]:
        raise ValueError("Train SHA does not match release")
    train = read(train_path)
    _, games, assignments, _, _ = read_inputs(LOCAL / "roles.json")
    missing_cards = defaultdict(lambda: defaultdict(Counter))
    for gid,g in games.items():
        role = assignments[gid]["role"]
        for row in g["rows"]:
            for key in {m["card"] for m in row["minions"]}:
                card = cards.get(key)
                if card and card["implemented"] and card["kind"] == "minion":
                    continue
                missing_cards[key][role]["rows"] += 1
                missing_cards[key][role]["golden_instances"] += sum(
                    m["golden"] for m in row["minions"] if m["card"] == key)
    issues = {}
    for k,roles in sorted(missing_cards.items()):
        native = cards.get(k, {})
        issues[k] = dict(name=public[k]["name"], tier=public[k].get("techLevel"), kind=native.get("kind"),
                         implemented=native.get("implemented"), native_normal_id=native.get("normal_id"),
                         native_golden_id=native.get("golden_id"), rows_by_role={r:roles[r]["rows"] for r in ROLES},
                         observed_golden_instances=sum(v["golden_instances"] for v in roles.values()))
    if sum(sum(c["rows_by_role"].values()) for c in issues.values()) != release["inventory"][
            "row_rejections_after_strict_xml"]["unimplemented_or_missing_minion"]:
        raise ValueError("Unsupported card totals require row-level adjudication")
    by_source = defaultdict(dict)
    for r in train["rows"]:
        by_source[r["source_game"]][r["turn"]] = r
    paths = read(LOCAL / "train-paths.json")
    sample = sorted((assignments[g]["sha256"], g) for g in train["source_games"])[:6]
    field_totals, proof = Counter(), Counter()
    with patch.object(replay, "FIELDS", replay.FIELDS | EXTRA), patch.object(replay, "Round", DisplayRound):
        for digest,gid in sample:
            path = Path(paths[digest])
            lower, hashed = read_xml(path,tags)
            if hashed != digest or lower.document_mode != 23:
                raise ValueError("Raw training source hash differs")
            for field in ("resilient","bacon_mission","bacon_timewarped","player_tech_level","4701_unmapped"):
                field_totals[field] += lower.fields[field]["positive"]
            decoder = decoder_for(path)
            for turn, expected in by_source[gid].items():
                matches = [r for r,_ in decoder.rounds[turn] if r]
                if not matches:
                    raise ValueError("Missing frozen training turn in expanded read")
                r = matches[0]
                if any(r[k] != expected[k] for k in ("hero","tier","minions","phase_proof")):
                    raise ValueError("Expanded raw PLAY parser disagrees with frozen visible board")
                phase = r["phase_proof"]
                if not (phase["main_start_triggers"] < phase["main_start"]
                        and phase["opposing_play_block_end"] < phase["main_start"]
                        and phase["opposing_play_block_end"] < phase["first_attack"]):
                    raise ValueError("First attack does not follow completed setup")
                proof["checked_opposing_hero_tier_board_and_first_attack_order"] += 1
                for m,(card,values) in zip(r["minions"],r["display"],strict=True):
                    if (card != m["card"] or values[replay.T.ATK] != m["atk"] or
                        values[replay.T.HEALTH] - values.get(replay.T.DAMAGE,0) != m["hp"] or
                        bool(values.get(4983)) != ("RESILIENT" in m["keywords"])):
                        raise ValueError("Re-read PLAY fields differ from frozen visible minion")
                    proof["minions"] += 1
                    proof["observed_resilient"] += "RESILIENT" in m["keywords"]
                    proof["static_mission_card"] += 4607 in tags[card]
                    proof["static_timewarp_card"] += 4408 in tags[card]
                    proof["mission_card_with_explicit_script_data_num_1_at_play"] += (
                        4607 in tags[card] and 2 in values)
    result = dict(native=t.game_version(), native_hash=t.build_info()["source_hash"],
                  release_sha256=file_sha(REPORT / "release.json"), train_sha256=file_sha(train_path),
                  training_raw_selection="First six SHA-256 in the final released training source set",
                  raw_xml_sources=len(sample), raw_positive_tag_events=dict(field_totals),
                  accepted_training_rows_raw_readback=dict(proof), unsupported_native_cards=issues,
                  interpretation="Printed card tags identify forms. Packet-level positive tags count observations, not unique cards or private progress. Hidden counters and cross-lobby history are not inferred. Unsupported cards are real public forms with a native implementation flag; preserve all versioned banks.")
    save(REPORT / "raw-spot-check.json", result)
    print(json.dumps(result["accepted_training_rows_raw_readback"]))


if __name__ == "__main__":
    check()
