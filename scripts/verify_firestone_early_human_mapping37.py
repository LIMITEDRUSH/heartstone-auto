"""Independently read the raw early human route landmarks and index the enhanced reconstruction."""
from collections import Counter, defaultdict
from pathlib import Path

from lxml import etree

import audit_firestone_human_mapping37 as m


V2 = m.HUMAN / "reconstruction-v2"
PATTERN = "upgrade_next_turn_open_shop_higher_tier_buy_field.T2-T3.1-to-2"
FIELDS = {"49": "zone", "50": "controller", "202": "type", "263": "position",
          "1377": "tier", "26": "resources", "25": "resources_used", "295": "temporary_resources"}


def original(path, legs, source_sha):
    """Read only hashed training XML, from the opening through the actual final deployed entity."""
    if m.sha(path) != source_sha:
        raise ValueError("Original XML content does not match the frozen role roster")
    doc = etree.parse(str(path), etree.XMLParser(no_network=True, load_dtd=False, resolve_entities=False))
    points = {a["ordinal"]: (stage, True) for stage, a in legs.items()}
    points.update({a["end_ordinal"]: (stage, False) for stage, a in legs.items()})
    state, last_menu, recorder = defaultdict(dict), None, None
    observations = {}
    checks = Counter()
    for ord_, obj in enumerate(doc.getroot().iter(), 1):
        tag, parent = obj.tag, obj.getparent()
        ptag = parent.tag if parent is not None else None
        if tag == "GameEntity" and ptag == "Game":
            state.clear()
            last_menu = recorder = None
        elif tag == "Options":
            last_menu = (ord_, obj)
        elif tag == "Player" and obj.get("isMainPlayer") == "true":
            recorder = m.num(obj.get("id"))
        elif tag == "FullEntity":
            state.pop(m.num(obj.get("id") or obj.get("entity")), None)
        elif ((tag == "TagChange" and ptag in ("Game", "Block")) or
              (tag == "Tag" and ptag in ("Player", "FullEntity", "ShowEntity", "ChangeEntity"))):
            if obj.get("tag") in FIELDS:
                entity = m.num(obj.get("entity") if tag == "TagChange" else parent.get("id") or parent.get("entity"))
                state[entity][FIELDS[obj.get("tag")]] = m.num(obj.get("value"))
        elif tag == "HideEntity" and ptag in ("Game", "Block") and obj.get("zone"):
            state[m.num(obj.get("entity"))]["zone"] = m.num(obj.get("zone"))
        if ord_ not in points:
            continue
        stage, opening = points[ord_]
        event = legs[stage]
        actor, target = (event["action_block"][k] for k in ("entity", "target"))
        chosen = target if stage == "buy" else actor
        if opening:
            if (ptag != "Game" or tag != "Block" or obj.get("type") != "7" or m.num(obj.get("entity")) != actor
                    or m.num(obj.get("target")) != target or last_menu is None):
                raise ValueError("Incorrect PLAY locator")
            menu_ord, menu = last_menu
            wire = event["client_menu"]["menu"]
            if wire["ordinal"] != menu_ord or wire["id"] != m.num(menu.get("id")):
                raise ValueError("Linked Options is not the latest preceding XML menu")
            opts = [o for o in menu.findall("Option") if o.get("type") == "3" and o.get("error") == "-1"
                    and m.num(o.get("entity")) == actor]
            if target is not None:
                opts = [o for o in opts if any(m.num(t.get("entity")) == target and t.get("error") in (None, "-1")
                                              for t in o.iter("Target"))]
            indices = [m.num(o.get("index")) for o in opts]
            if not indices or set(indices) != set(m.client_matches(event)):
                raise ValueError("Enabled actor/target menu failed independent original readback")
            for zone in ("shop", "board", "hand"):
                for row in event["pre"][zone]:
                    for field in ("zone", "controller", "type", "position"):
                        if row[field] is not None:
                            if state[row["entity"]].get(field) != row[field]:
                                raise ValueError("Public pre-action coordinates differ")
                            checks["known_pre_zone_fields"] += 1
            resources = event["pre"]["resources"]
            for field, value in {**resources["tags"], "tier": resources["tier"]}.items():
                if value is not None:
                    if state[recorder].get(field) != value:
                        raise ValueError("Public pre-action resources or tier differ")
                    checks["known_pre_resource_fields"] += 1
            observations[stage] = dict(ordinal=ord_, actor=actor, target=target, menu_ordinal=menu_ord,
                                       enabled_menu_indices=indices, pre_entity=dict(state[chosen]),
                                       pre_resources=dict(resources), native_projection=m.crosswalk(event))
            checks["positive_latest_enabled_menu_and_play"] += 1
        else:
            obs = observations[stage]
            obs["post_entity"] = dict(state[chosen])
            obs["post_tier"] = state[recorder].get("tier")
            if stage == "upgrade":
                ok = obs["pre_resources"]["tier"] == 1 and obs["post_tier"] == 2
            else:
                values = tuple((z.get("zone"), z.get("controller")) for z in (obs["pre_entity"], obs["post_entity"]))
                owner = legs["field"]["actor"]["controller"]
                ok = (values == ((1, owner+8), (3, owner)) if stage == "buy" else values == ((3, owner), (1, owner)))
            if not ok:
                raise ValueError("Original XML effect failed at mapped actor or target")
            checks["original_raw_post_effect_matches"] += 1
            if stage == "field":
                break
    if observations["buy"]["target"] != observations["field"]["actor"]:
        raise ValueError("Buy and deployment did not concern the same recorder entity")
    return observations, checks


def audit():
    protocol = m.read(V2/"protocol.json")
    metadata = m.read(V2/"summary.json")
    roles_path = m.TRAIN/"roles.json"
    if m.sha(roles_path) != protocol["roles_sha256"] or m.sha(m.TRAIN/"banks/train.json") != m.TRAIN_HASH:
        raise ValueError("Frozen train roster mismatch")
    train = set(m.read(m.TRAIN/"banks/train.json")["source_games"])
    rows = {r["source_game"]: r["sha256"] for r in m.read(roles_path)["files"] if r["role"] == "train"}
    paths = m.read(m.TRAIN/"train-paths.json")
    if set(rows) != train or len(train) != 185 or set(paths) != set(rows.values()) or set(metadata["source_records"]) != train:
        raise ValueError("Train-only identity mismatch")
    cases = V2/"candidate-routes.json"
    if m.sha(cases) != metadata["candidate_routes_sha256"] or m.sha(V2/"protocol.json") != metadata["protocol_sha256"]:
        raise ValueError("Changed human reconstruction")
    examples = {e["source_game"]: e for e in m.read(cases)["patterns"][PATTERN]["examples"]}
    by_family, ledger, sequences = defaultdict(Counter), {}, {}
    summary, raw_checks = Counter(), Counter()
    for src in sorted(train):
        item = metadata["source_records"][src]
        filename = V2/item["path"]
        if m.sha(filename) != item["sha256"] or item["source_sha256"] != rows[src]:
            raise ValueError("Frozen source record mismatch")
        s = m.read(filename)
        if (s["source_sha256"] != rows[src] or s["source_game"] != src
                or s["protocol_sha256"] != metadata["protocol_sha256"]):
            raise ValueError("Record has inconsistent lineage")
        rounds = {t["turn"]: t for t in s["rounds"]}
        events = {e["ordinal"]: e for t in s["rounds"] for e in t["events"]}
        ledger[src] = {}
        for o,e in events.items():
            action = m.crosswalk(e)
            if e["family"] == "hero_power":
                action["status"] = "power_slot_requires_native_hero_identity"
            elif e["family"] == "board_entity_action":
                action["status"] = "board_effect_does_not_identify_native_action"
            if e["family"] == "choose_entities":
                action["receipt"] = (e.get("receipt") or {}).get("kind")
                action["selected_entity_ids"] = e["entities"]
            by_family[e["family"]][action["status"]] += 1
            ledger[src][o] = action
        if src not in examples:
            continue
        example = examples[src]
        o = example["ordinals"]
        if not (example["gap_free"] and example["all_landmarks_in_latest_logged_menu"]
                and example["target_in_first_logged_next_turn_pre_action_shop"] and s["final_place"] == 1):
            raise ValueError("Unexpected route nomination")
        legs = {stage:events[o[stage]] for stage in ("upgrade", "buy", "field")}
        raw, checked = original(Path(paths[rows[src]]), legs, rows[src])
        raw_checks.update(checked)
        u,b,p = (raw[k]["native_projection"] for k in ("upgrade","buy","field"))
        first = [e["ordinal"] for e in rounds[3]["events"][:2]] == [o["buy"],o["field"]]
        strict = first and all(e["ordinal"] <= o["upgrade"] for e in rounds[2]["events"])
        if (legs["field"]["action_block"]["entity"] != example["target_entity"]
                or legs["buy"]["target"]["printed_tier"] != 2 or legs["field"]["actor"]["card"] != example["target_card"]):
            raise ValueError("Source entity/card bind failed")
        summary["positive_sources"] += 1
        summary["targetless_initial_deployment"] += raw["field"]["target"] is None
        summary["T3_first_two_buy_and_immediate_field"] += first
        summary["no_interleaving_from_T2_upgrade_through_T3_field"] += strict
        summary["T2_only_upgrade_and_T3_first_two"] += first and len(rounds[2]["events"]) == 1
        summary["conditional_single_buy_slot"] += len(b["indices"]) == 1
        summary["conditional_single_deployment_slot"] += len(p["indices"]) == 1
        summary["multiple_combinatorial_deployment_slots"] += len(p["indices"]) > 1
        summary["unknown_deployment_slot_context"] += not p["indices"]
        sequences[src] = dict(source_sha256=rows[src], source_record_sha256=item["sha256"], recorder_group=s["recorder_group"],
                              card=example["target_card"], dbf=example["target_dbf_id"], same_entity=example["target_entity"],
                              first_two=first, no_interleave=strict, stages=raw)
    dest = m.OUT/"reconstruction-v2"
    ledger_hash = m.publish(dest/"mapped-actions.json.gz", ledger)
    route_hash = m.publish(dest/"early-route-original-xml.json.gz", sequences)
    result = dict(human_protocol_sha256=m.sha(V2/"protocol.json"), human_summary_sha256=m.sha(V2/"summary.json"),
                  candidate_routes_sha256=m.sha(cases), train_sha256=m.TRAIN_HASH, roster_sha256=m.sha(roles_path),
                  verifier_sha256=m.sha(Path(__file__)), base_verifier_sha256=m.sha(Path(m.__file__)),
                  native_mapper_sha256=m.sha(Path(m.mapping.__file__)), ledger_sha256=ledger_hash, sequences_sha256=route_hash,
                  train_sources=len(rows), total_decisions=sum(sum(c.values()) for c in by_family.values()), pattern=PATTERN,
                  coverage=summary, raw_checks=raw_checks, independent_discrepancies=0,
                  raw_checked_distinct_recorders=len({s["recorder_group"] for s in sequences.values()}),
                  mapped_action_families=by_family, exact_native_human_states=0,
                  limitations="Each human buy slot or play index is conditional on client/native zone ordering. "
                  "No complete human native masks were recovered. Play candidates enumerate placements on the visible "
                  "board; the submitted insertion and hidden engine state remain unknown. A source targetless initial "
                  "PLAY may cause a later choice. Positive winner traces alone do not estimate outcome advantage.")
    m.publish(dest/"mapping-evidence.json", result)
    print(dict(summary), dict(raw_checks), "source and effect mismatches", 0)


if __name__ == "__main__":
    audit()
