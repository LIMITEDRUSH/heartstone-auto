"""Audit human pre-action receipts and candidate 37.2 indices without assuming full-state parity."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from lxml import etree
import firestone_human_action_mapping37 as mapping


BASE = Path(__file__).resolve().parents[1] / "results/curriculum-37.2/transition-followup/firestone-human-routes-v1"
HUMAN, OUT = BASE / "human", BASE / "mapping"
TRAIN = Path.home() / ".local/share/heartstone-37.2/firestone-dec05"
TRAIN_HASH = "cfd795be0e38d216d4c2b89e113d657de6e4045c3a78a739b2f4df656fd4e159"
TAGS = {"49": "zone", "50": "controller", "202": "type", "263": "position",
        "1377": "tier", "25": "resources_used", "26": "resources", "295": "temporary_resources"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        return json.load(f)


def publish(path, value):
    data = (json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=4, mtime=0)
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Existing mapping receipt differs at {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix+".partial")
        tmp.write_bytes(data)
        tmp.replace(path)
    return sha(path)


def num(v):
    return None if v is None or not str(v).lstrip("-").isdigit() else int(v)


def client_matches(event):
    proof = event.get("client_menu", {})
    menu = proof.get("menu")
    if not menu:
        return []
    wire = event["action_block"]
    actor, target = wire["entity"], wire.get("target")
    hits = []
    for o in menu["options"]:
        if o["type"] != 3 or o["error"] != -1 or o["entity"] != actor:
            continue
        if target is None or target <= 0:
            hits.append(o["index"])
            continue
        children = [o]+[sub for sub in o["sub_options"] if sub.get("error") in (None, -1)]
        if any(t["entity"] == target and t.get("error") in (None, -1)
               for child in children for t in child["targets"]):
            hits.append(o["index"])
    return hits


def crosswalk(event):
    family = event["family"]
    if family == "choose_entities":
        choice = event.get("preceding_choices")
        picked = event.get("entities", [])
        indices = [] if not choice or len(picked) != 1 else [
            i for i, opt in enumerate(choice["options"]) if opt and opt["entity"] == picked[0]]
        return dict(family=family, client_choice_ordinal=indices[0] if len(indices)==1 else None,
                    indices=[], status="client_choice_requires_native_pending_identity")
    block, pre = event["action_block"], event["pre"]
    menu = event.get("client_menu", {}).get("menu")
    matched = client_matches(event)
    receipt = event.get("receipt")
    base = dict(family=family, receipt=(receipt or {}).get("kind"), menu_ordinal=menu["ordinal"] if menu else None,
                menu_options=matched, target=block.get("target"), indices=[])
    if not matched:
        return dict(base, status="no_matching_logged_menu")
    if not receipt:
        return dict(base, status="no_applied_event_receipt")
    if family in mapping.SCALARS:
        return {**base, "indices":[mapping.SCALARS[family]], "status":"scalar_semantics"}
    if family in ("buy_minion", "buy_spell", "sell"):
        zone, cap, first = ("board", 7, 16) if family == "sell" else ("shop", 8, 8)
        slot = mapping.dense_position(pre[zone], block.get("target"), cap)
        if slot is None or pre["unknown_zone_entities"]:
            return dict(base, status="entity_effect_proved_slot_incomplete")
        return {**base, "indices":[first+slot], "status":"conditional_on_client_zone_order"}
    if family in ("play_minion", "cast_spell"):
        hand = mapping.dense_position(pre["hand"], block["entity"], 10)
        if hand is None or pre["unknown_zone_entities"]:
            return dict(base, status="hand_slot_or_page_incomplete")
        board = pre["board"]
        if family == "cast_spell":
            return {**base, "indices":[46+8*hand], "status":"spell_pos_zero_conditional_on_hand_order"}
        positions = [x.get("position") for x in board]
        if (len(board) >= 7 or any(type(i) is not int for i in positions)
                or sorted(positions) != list(range(1, len(board)+1))):
            return dict(base, status="board_insertion_context_incomplete")
        return {**base, "indices":[46+8*hand+p for p in range(len(board)+1)],
                "status":"minion_play_conditional_empty_board" if not board else "minion_placement_unobserved"}
    return dict(base, status="unmapped_action_family")


def independent_xml(path, source):
    """Replay raw public tags to sampled action boundaries; compare menu rows and zone coordinates."""
    if sha(path) != source["source_sha256"]:
        raise ValueError("Training XML content hash changed")
    actions = {r["ordinal"]:r for turn in source["rounds"] for r in turn["events"] if "action_block" in r}
    verifications, mismatches = Counter(), Counter()
    raw = etree.parse(str(path), etree.XMLParser(no_network=True, load_dtd=False, resolve_entities=False))
    nodes = tuple(raw.getroot().iter())
    state, recorder = defaultdict(dict), None
    for i, node in enumerate(nodes, 1):
        if not isinstance(node.tag, str):
            raise ValueError("DOM includes non-action nodes that shift the frozen event ordinals")
        tag, parent = node.tag, node.getparent()
        parent_tag = parent.tag if parent is not None else None
        if tag == "GameEntity" and parent_tag == "Game":
            state.clear()
            recorder = None
        elif tag == "Player" and node.get("isMainPlayer", "").lower() in ("true", "1"):
            recorder = num(node.get("id") or node.get("entity"))
        elif tag == "FullEntity" and parent_tag in ("Game", "Block"):
            state.pop(num(node.get("id") or node.get("entity")), None)
        if tag in ("TagChange", "Tag") and node.get("tag") in TAGS:
            eid = num(node.get("entity")) if tag=="TagChange" else num(parent.get("id") or parent.get("entity"))
            if ((tag=="TagChange" and parent_tag in ("Game", "Block")) or
                    (tag=="Tag" and parent_tag in ("Player", "FullEntity", "ShowEntity", "ChangeEntity"))):
                state[eid][TAGS[node.get("tag")]] = num(node.get("value"))
        elif tag == "HideEntity" and parent_tag in ("Game", "Block") and node.get("zone"):
            state[num(node.get("entity"))]["zone"] = num(node.get("zone"))
        ev = actions.get(i)
        if not ev:
            continue
        wire = ev["action_block"]
        if (tag != "Block" or parent_tag != "Game" or num(node.get("type"))!=7
                or num(node.get("entity"))!=wire["entity"] or num(node.get("target"))!=wire["target"]):
            raise ValueError("Recorder action ordinal does not identify its original root PLAY")
        verifications["action_blocks"] += 1
        for zone in ("board", "hand", "shop"):
            for obj in ev["pre"][zone]:
                for field in ("zone","controller","type","position"):
                    value = obj.get(field)
                    if value is not None:
                        verifications["known_zone_fields"] += 1
                        if state[obj["entity"]].get(field)!=value:
                            mismatches["raw_zone_"+field] += 1
        if recorder is not None:
            res = ev["pre"]["resources"]
            for field, val in {**res["tags"], "tier":res["tier"]}.items():
                if val is not None:
                    verifications["known_resource_tier_fields"] += 1
                    if state[recorder].get(field)!=val:
                        mismatches["raw_resource_"+field] += 1
        menu = ev["client_menu"].get("menu")
        if not menu:
            continue
        orig = nodes[menu["ordinal"]-1]
        if orig.tag!="Options" or num(orig.get("id"))!=menu["id"] or menu["end_ordinal"]>=i:
            raise ValueError("Recorder menu locator is not a preceding Options element")
        hits = set(client_matches(ev))
        for option_index in hits:
            matches = [ch for ch in orig.findall("Option") if num(ch.get("index")) == option_index
                       and num(ch.get("type")) == 3 and num(ch.get("entity")) == wire["entity"] and ch.get("error")=="-1"]
            if len(matches)!=1:
                raise ValueError("Selected menu actor fails raw XML readback")
            target = wire["target"]
            if target is not None and target>0:
                targets = [t for t in matches[0].iter("Target") if num(t.get("entity"))==target
                           and t.get("error") in (None,"-1")]
                if not targets:
                    raise ValueError("Selected target absent from raw XML menu")
                verifications["actor_target_menu_matches"] += 1
        verifications["linked_menus"] += 1
    if mismatches:
        raise ValueError(f"Known pre-action fields disagree with independent XML decode: {dict(mismatches)}")
    return verifications


def target_check():
    import check_human_native_action_mapping37 as t
    engine, _, _, _, _ = t.post.inputs()
    mapping.verify_layout(engine)
    src = t.source.OUT/"confirm"
    m = t.routes.read(src/"roots-19001.json")
    f = src/"states-19001.json.gz"
    if sha(f) != m["archive_sha256"]:
        raise ValueError("Target fixture archive differs")
    root = next(r for r in m["items"] if r["id"]=="confirm.19001.072.t5.paid")
    s = t.post.fnd.fork.rerandomized_data(t.c.read_gz(f)[root["id"]], root, 0)
    env = t.post.fnd.env_at(engine, 1, 2_051_000_001)
    env.load(0, t.c.orjson.dumps(s["native"]).decode())
    clone = env.game(0)
    if not t.legal(clone)[4]:
        raise ValueError("Fixture no longer offers the targeted hero power")
    clone.step(0, 4)
    player = t.player(clone)
    options = player["pending"][-1]["Target"]["options"]
    actions = [mapping.resolve_native("target", player, t.legal(clone), target_entity=eid).unique() for eid in options]
    if actions != list(range(30, 30+len(options))) or len(actions) < 2:
        raise ValueError("Target order differs from the native pending choice")
    clone.step(0, actions[-1])
    if t.player(clone)["pending"] == player["pending"]:
        raise ValueError("Native target choice did not resolve")
    return dict(root=root["id"], root_sha256=root["state_sha256"], trigger=4, target_options=options,
                target_indices=actions, chosen_entity=options[-1], accepted_native_index=actions[-1])


def audit():
    summary = read(HUMAN/"summary.json")
    protocol_sha = sha(HUMAN/"protocol.json")
    if sha(TRAIN/"banks/train.json") != TRAIN_HASH or summary["protocol_sha256"] != protocol_sha:
        raise ValueError("Training bank or original human reconstruction protocol mismatch")
    allowed = set(read(TRAIN/"banks/train.json")["source_games"])
    paths = read(TRAIN/"train-paths.json")
    if set(summary["source_records"]) != allowed or len(allowed) != 185:
        raise ValueError("Human records differ from the authorized training source set")
    probes = set(sorted(allowed, key=lambda s: hashlib.sha256(("raw-mapping-v1/"+s).encode()).digest())[:12])
    xml = Counter()
    statuses, coverage, sources = defaultdict(Counter), Counter(), {}
    for src in sorted(allowed):
        file = HUMAN/"records"/f"{src}.json.gz"
        if sha(file) != summary["source_records"][src]["sha256"]:
            raise ValueError("Frozen human source record differs")
        s = read(file)
        if s["source_game"] != src or s["protocol_sha256"] != protocol_sha or s["source_sha256"] not in paths:
            raise ValueError("Human source lineage mismatch")
        if src in probes:
            xml.update(independent_xml(Path(paths[s["source_sha256"]]), s))
        mapped = {}
        for turn in s["rounds"]:
            for event in turn["events"]:
                r = crosswalk(event)
                statuses[r["family"]][r["status"]] += 1
                coverage["events"] += 1
                coverage["applied_receipts"] += bool(event.get("receipt"))
                coverage["matched_actor_menu"] += bool(r.get("menu_options"))
                if r.get("menu_options"):
                    matched = r["menu_options"]
                    if any(i not in event["client_menu"]["matches"] for i in matched):
                        raise ValueError("Independent menu match absent from producer")
                mapped[event["ordinal"]] = r
        sources[src] = mapped
    cases_file = HUMAN/"candidate-routes.json"
    if sha(cases_file) != summary["candidate_routes_sha256"]:
        raise ValueError("Nominated route list changed")
    patterns = {}
    for name, group in read(cases_file)["patterns"].items():
        cells, support = defaultdict(Counter), Counter()
        for example in group["examples"]:
            rows = sources[example["source_game"]]
            steps = {stage:rows[o] for stage,o in example["ordinals"].items() if o is not None}
            for stage, r in steps.items():
                cells[stage][r["status"]] += 1
            support["all_landmark_menu_and_receipt"] += all(r.get("receipt") and r.get("menu_options") for r in steps.values())
            support["all_landmarks_plus_gap_free"] += bool(example["gap_free"] and all(
                r.get("receipt") and r.get("menu_options") for r in steps.values()))
        patterns[name] = dict(examples=len(group["examples"]), coverage=support, mapped_landmarks=cells)
    ledger_sha = publish(OUT/"mapped-actions.json.gz", sources)
    result = dict(build=258741, train_sources=len(allowed), train_sha256=TRAIN_HASH,
                  human_protocol_sha256=protocol_sha, indexed_human_records_sha256=sha(HUMAN/"summary.json"),
                  candidate_routes_sha256=sha(cases_file), mapper_sha256=sha(Path(mapping.__file__)),
                  verifier_sha256=sha(Path(__file__)), mapped_sha256=ledger_sha, coverage=coverage,
                  family_status=statuses, source_route_landmarks=patterns, independently_scanned_sources=len(probes),
                  raw_xml_checks=xml, target_choice_fixture=target_check(), exact_live_native_states=0,
                  exact_human_native_mask_comparisons=0,
                  interpretation="A client menu entry and an applied PLAY are separate evidence. Scalar indices refer "
                     "to semantic action identity. Slot candidates assume the observed ordered client zone corresponds "
                     "to the native slot order. A resulting board position does not identify a requested insertion. "
                     "Client target IDs and native EIDs inhabit different namespaces; a native targeted follow-up "
                     "needs its actual pending entity list. No human simulator state or counterfactual return is inferred.")
    publish(OUT/"mapping-evidence.json", result)
    print("Audited", len(allowed), "sources and", coverage["events"], "events; raw XML checks", dict(xml), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("audit", "native-target"))
    if cli.parse_args().mode == "audit":
        audit()
    else:
        print(target_check())
