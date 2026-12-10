"""Transfer the audited early Upgrade and next-turn opening-shop acquisition."""

import hashlib
import json
from pathlib import Path

import evaluate_post_triple37 as prior
import firestone_human_action_mapping37 as mapping


L, recruit = prior.L, prior.recruit
ARMS = ("model", "route", "upgrade-only")
CONTRASTS = (("route", "model"), ("upgrade-only", "model"), ("route", "upgrade-only"))
CAPTURE_THROUGH_TURN = 2
ROOT_QUOTAS = {"pilot": {"paid": 4}, "confirm": {"paid": 16}}
DEPENDENCIES = (mapping.__file__,)
PATTERN = "upgrade_next_turn_open_shop_higher_tier_buy_field.T2-T3.1-to-2"
verify_engine = mapping.verify_layout


def protocol(proof_files):
    names = {(p.parent.name, p.name): p for p in proof_files}
    human_file = names["human", "protocol.json"]
    candidate_file = names["human", "candidate-routes.json"]
    summary_file = names["human", "summary.json"]
    human, candidate, summary, native, transfer = (json.loads(p.read_bytes()) for p in (
        human_file, candidate_file, summary_file, names["mapping", "native-action-checks.json"],
        names["mapping", "mapping-evidence.json"]))
    if (candidate["protocol_sha256"] != hashlib.sha256(human_file.read_bytes()).hexdigest()
            or summary["protocol_sha256"] != candidate["protocol_sha256"]
            or summary["candidate_routes_sha256"] != hashlib.sha256(candidate_file.read_bytes()).hexdigest()
            or human["build"] != 258741 or human["eligible_sources"] != 185
            or native["native_action_count"] != L.N_ACTIONS or native["native"] != "6c2afe6701810e7c"
            or native["train_bank"]["bank_sha256"] != human["train_bank_sha256"]
            or transfer["train_sha256"] != human["train_bank_sha256"]
            or transfer["human_protocol_sha256"] != candidate["protocol_sha256"]
            or transfer["candidate_routes_sha256"] != summary["candidate_routes_sha256"]
            or transfer["mapper_sha256"] != hashlib.sha256(Path(mapping.__file__).read_bytes()).hexdigest()
            or transfer["mapped_sha256"] != hashlib.sha256(names["mapping", "mapped-actions.json.gz"].read_bytes()).hexdigest()):
        raise ValueError("Human train proof, candidate selection and native mapping do not match")
    pattern = candidate["patterns"][PATTERN]
    if (transfer["source_route_landmarks"][PATTERN]["coverage"]["all_landmarks_plus_gap_free"]
            != pattern["gap_free_all_menus_sources"]
            or pattern["gap_free_all_menus_sources"] != pattern["target_in_first_logged_next_turn_shop_sources"]
            or pattern["gap_free_all_menus_sources"] < 2 or pattern["gap_free_all_menus_recorders"] < 2):
        raise ValueError("Recurrent opening Tier 2 route is not verified in the human records")
    counterparts = {name: data for name, data in candidate["patterns"].items()
                    if name.endswith(".T2-T3.1-to-2") and "refresh" in name}
    return dict(
        source_pattern=PATTERN, exact_sources=pattern["gap_free_all_menus_sources"],
        exact_recorder_groups=pattern["gap_free_all_menus_recorders"],
        broader_matching_sources=pattern["distinct_sources"],
        refresh_candidates={name: item["gap_free_all_menus_sources"] for name, item in counterparts.items()},
        root="Ordinary turn-2 tier-one decision with a paid legal Upgrade using all current available Gold, "
             "before the first voluntary action of the turn. This native resource guard is a conservative "
             "implementation choice. Unknown temporary Gold in human logs remains unknown.",
        route="Apply Upgrade once. Continue the same raw policy through any remaining turn-2 decisions. "
              "At the first ordinary turn-3 learner decision at tier two, consider only the untouched opening "
              "shop. Choose a minion of printed Tavern Tier 2 with the highest frozen-policy "
              "buy score among legal affordable offers whose exact entity can be fielded. Buy once, and "
              "field the same retained native entity at its highest-scoring legal insertion position.",
        comparator="Upgrade-only applies the same first action, then resumes the raw policy. Its entire "
                   "turn-2 path is shared with the mapped route. Raw model is unrestricted from the same root.",
        guard="No refresh, forced movement, sale or resource generation. Do not replace the target or attempt "
              "missing or hidden actions. Return to raw policy immediately if the opening shop, affordability, "
              "hand or board space, exact transfer, or ordinary play conditions fail. Keep outcomes of all "
              "assigned branches. Native IDs prove transfers within each replica, not equality to human file IDs.",
        fidelity="A transferable sequence relation, not a specific human's card-selection or position rule. "
                 "Selection among valid opening-shop candidates and final positions uses unchanged model scores. "
                 "The source nomination was restricted to terminal-verified recorder winners.")


def prefilter(view, _catalog):
    return (view["turn"] == 2 and view["tier"] == 1 and view["ordinary"] and view["price"] > 0
            and view["gold"] == view["price"] and bool(view["mask"][L.A_UPGRADE]))


def eligible(view, catalog):
    if not prefilter(view, catalog) or view["native"]["actions_this_turn"] != 0:
        return None
    if mapping.resolve_native("upgrade", view["native"], view["mask"]).actions != (L.A_UPGRADE,):
        return None
    return dict(initial_gold=view["gold"], upgrade_price=view["price"], acquisition_turn=3, target_printed_tier=2)


def opening_candidate(view, catalog):
    native = view["native"]
    if not view["ordinary"] or view["turn"] != 3 or view["tier"] != 2 or native["actions_this_turn"]:
        return None
    if len(native["board"]) >= L.N_BOARD or native["hand_count"] >= L.N_HAND:
        return None
    prior_copies = [m["card"] for m in native["board"] if not m["golden"]]
    prior_copies.extend(h["item"]["Minion"]["card"] for h in native["visible_hand"]
                        if "Minion" in h["item"] and not h["item"]["Minion"]["golden"])
    shop = recruit._rows(view["features"], "shop")
    cards = recruit._cards(view["cards"], "shop")
    choices = []
    for idx, slot in enumerate(native["shop"]):
        card = int(cards[idx])
        minion = slot["item"].get("Minion")
        if not card or not shop[idx, 1] or minion is None or minion["golden"] or minion["card"] + 1 != card:
            continue
        cost = recruit._int(shop[idx, 2], 5)
        if catalog.cards[card]["tier"] != 2 or cost <= 0 or cost > view["gold"] or prior_copies.count(card - 1) >= 2:
            continue
        actions = mapping.resolve_native("buy", native, view["mask"], entity=slot["sid"]).actions
        if actions == (L.A_BUY + idx,):
            action, = actions
            command = dict(phase="opening-shop-buy", action=action, shop_sid=slot["sid"], eid=minion["eid"],
                           native_card=minion["card"], card=catalog.cards[card]["id"], shown_price=cost)
            choices.append((float(view["scores"][action]), -idx, command))
    if not choices:
        return None
    return max(choices)[2]


def choose(arm, meta, view, history, catalog):
    if not history:
        if eligible(view, catalog) != meta["context"]:
            return {"stop": "early_upgrade_unavailable"}
        return dict(phase="T2-upgrade", action=L.A_UPGRADE, complete_after=arm == "upgrade-only")
    if view["turn"] < meta["context"]["acquisition_turn"]:
        return {"wait": True}
    if view["turn"] != meta["context"]["acquisition_turn"]:
        return {"stop": "no_T3_learner_decision"}
    if len(history) == 1:
        if not view["ordinary"] or view["native"]["actions_this_turn"]:
            return {"stop": "opening_shop_precondition_failed"}
        candidate = opening_candidate(view, catalog)
        return candidate if candidate else {"stop": "no_legal_affordable_opening_tier_2_purchase"}
    receipt = history[-1]["proof"]
    native = view["native"]
    if not view["ordinary"] or len(native["board"]) >= L.N_BOARD:
        return {"stop": "ordinary_same_entity_deploy_unavailable"}
    target = receipt["retained_hid"]
    choices = mapping.resolve_native("play", native, view["mask"], entity=target).actions
    if not choices:
        return {"stop": "mapped_held_entity_has_no_legal_play"}
    action = max(choices, key=lambda a: (float(view["scores"][a]), -a))
    return dict(phase="field-bought-entity", action=action, eid=receipt["native_eid"],
                native_card=receipt["native_card"], held_entity=target, complete_after=True)


def verify(_arm, _meta, command, _before, after, receipt):
    if command["phase"] == "opening-shop-buy":
        held = [h for h in after["visible_hand"] if h["item"].get("Minion", {}).get("eid") == command["eid"]
                and h["item"]["Minion"]["card"] == command["native_card"]]
        receipt["verified"] &= (receipt["shop_sid"] == command["shop_sid"] and len(held) == 1)
        receipt["retained_hid"] = held[0]["hid"] if len(held) == 1 else None
        if not receipt["verified"]:
            receipt["reason"] = "native_purchase_did_not_retain_the_exact_minion"
    elif command["phase"] == "field-bought-entity":
        receipt["verified"] &= any(m["eid"] == command["eid"] and m["card"] == command["native_card"]
                                   for m in after["board"])
        if not receipt["verified"]:
            receipt["reason"] = "exact_bought_native_entity_not_on_board"
    return receipt
