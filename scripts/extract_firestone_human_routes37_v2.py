"""Reconstruct recorder-side recruit events from pinned train-only Firestone XML."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path

from lxml import etree

from measure_stage4_recruitment import BUY, ENTITY_NODES, digest
from profile_firestone_training_bank import Recorder
from read_firestone_season15 import HOME_DATA
from verify_stage4_recruitment import read_rows


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/curriculum-37.2/transition-followup/firestone-human-routes-v1/human/reconstruction-v2"
RELEASE = ROOT / "results/curriculum-37.2/firestone-dec05/banks/release.json"
LOCAL = HOME_DATA / "firestone-dec05"
LOW, HIGH = 1, 10
TAGS = {"49":"zone", "50":"controller", "202":"type", "263":"position", "47":"atk", "45":"health",
        "44":"damage", "12":"premium", "48":"cost", "1377":"tier", "25":"resources_used",
        "26":"resources", "295":"temporary_resources"}
RESOURCE_NAMES = ("resources", "resources_used", "temporary_resources")
BUTTONS = {**{k: "buy_" + v for k, v in BUY.items()}, "TB_BaconShop_8p_Reroll_Button":"refresh",
           "TB_BaconShopLockAll_Button":"freeze", "TB_BaconShop_DragSell":"sell",
           **{f"TB_BaconShopTechUp0{i}_Button":"upgrade" for i in range(2, 8)}}


@cache
def catalog():
    rows = json.loads((HOME_DATA / "inputs/258741-en.json").read_bytes())
    return {m["id"]: (m.get("dbfId"), m.get("techLevel")) for m in rows}


def number(value):
    return int(value) if value is not None and str(value).lstrip("-").isdigit() else None


class Trace(Recorder):
    def __init__(self, source):
        super().__init__(source, catalog().keys())
        self.trace_state = defaultdict(dict)
        self.ordinal = 0
        self.capture = None
        self.last_menu = None
        self.menu = None
        self.option_stack = []
        self.choice = None
        self.last_choice = None
        self.choice_reply = None
        self.complete = {}
        self.gaps = Counter()
        self.repeated = set()

    def transition(self, raw_turn):
        if self.turn == raw_turn:
            return
        previous = self.round
        super().transition(raw_turn)
        if previous is not None and self.completed.get(previous["turn"]) is previous and self.capture is not None:
            t = previous["turn"]
            if t in self.complete:
                self.complete.pop(t)
                self.repeated.add(t)
                self.gaps["repeated_complete_turn_discarded"] += 1
            elif t not in self.repeated:
                self.capture.update(close_ordinal=self.ordinal, end_tier=previous["end"], complete=True)
                self.complete[t] = self.capture
        elif self.capture is not None:
            if previous is not None and previous["turn"] in self.ambiguous:
                self.complete.pop(previous["turn"],None)
                self.repeated.add(previous["turn"])
            self.gaps["incomplete_phase_boundary"] += 1
        self.capture, self.last_menu, self.last_choice = None, None, None
        if self.round is not None and LOW <= self.round["turn"] <= HIGH:
            self.capture = dict(segment=self.segments, turn=self.round["turn"], open_ordinal=self.ordinal,
                                start_tier=self.round["start"], events=[], gaps=[])

    def typed_row(self, eid):
        if eid is None:
            return None
        card = self.cards.get(eid)
        dbf, printed = catalog().get(card, (None, None))
        return dict(entity=number(eid), card=card if card in catalog() else None, dbf_id=dbf, printed_tier=printed,
                    **{key: self.trace_state[eid].get(key) for key in TAGS.values() if key not in RESOURCE_NAMES})

    def resources(self):
        p = self.trace_state.get(self.recorder, {})
        fields = {k: p.get(k) for k in RESOURCE_NAMES}
        a, b, temp = (fields[k] for k in RESOURCE_NAMES)
        implied = a-b+temp if None not in (a,b,temp) else None
        return dict(tags=fields, implied_gold=implied, tier=p.get("tier"))

    def snapshot(self):
        zones, unknown = {k:[] for k in ("board", "hand", "shop")}, []
        owner = int(self.owner)
        for eid, tags in self.trace_state.items():
            ctrl, zone, kind = (tags.get(k) for k in ("controller", "zone", "type"))
            family = ("board" if (ctrl,zone,kind)==(owner,1,4) else
                      "hand" if ctrl==owner and zone==3 else
                      "shop" if ctrl==owner+8 and zone==1 and kind in (4,42) else None)
            if family:
                zones[family].append(self.typed_row(eid))
            elif ((ctrl==owner and zone in (1,3)) or (ctrl==owner+8 and zone==1)) and kind is None:
                unknown.append(number(eid))
        integrity = {}
        for name, items in zones.items():
            items.sort(key=lambda x: (x["position"] is None, x["position"] or 0, x["entity"] or 0))
            pos = [x["position"] for x in items]
            integrity[name] = dict(all_cards_known=all(x["card"] for x in items),
                                   all_positions_observed=all(x is not None and x>0 for x in pos),
                                   positions_unique=len(set(pos)) == len(pos))
        return dict(**zones, unknown_zone_entities=sorted(x for x in unknown if x is not None),
                    integrity=integrity, resources=self.resources())

    def mark_gap(self, reason, **extra):
        if self.capture is not None:
            self.capture["gaps"].append(dict(ordinal=self.ordinal, reason=reason, **extra))
            self.gaps[reason] += 1

    def menu_proof(self, actor, target):
        if not self.last_menu:
            return dict(menu=None, matches=[])
        menu = self.last_menu
        matches = [opt["index"] for opt in menu["options"] if opt["entity"]==actor and opt["error"]==-1 and
                   (not target or any(t["entity"]==target and t["error"] in (None,-1) for t in opt["targets"]) or
                    any(t["entity"]==target and t["error"] in (None,-1) for s in opt["sub_options"] for t in s["targets"]))]
        return dict(menu=menu, matches=matches, freshness="last logged Options in this observed round; issuance is not SendOption")

    def begin_block(self, attrs):
        actor, target = attrs.get("entity"), attrs.get("target")
        ob = self.trace_state.get(actor,{})
        if ob.get("controller") != int(self.owner) or attrs.get("type") != "7":
            return
        card = self.cards.get(actor)
        family = BUTTONS.get(card)
        if family is None and ob.get("zone")==3:
            family = "play_minion" if ob.get("type")==4 else "cast_spell" if ob.get("type") in (5,42) else "unclassified_hand_play"
        if family is None and ob.get("type")==10:
            family = "hero_power"
        if family is None and ob.get("type")==4 and ob.get("zone")==1:
            family = "board_entity_action"
        if family is None:
            family = "other_recorder_play"
        self.active = dict(ordinal=self.ordinal, family=family, action_block=dict(
            entity=number(actor), target=number(target), type=number(attrs.get("type")), index=number(attrs.get("index")),
            sub_option=number(attrs.get("subOption"))), actor=self.typed_row(actor), target=self.typed_row(target),
                           pre=self.snapshot(), client_menu=self.menu_proof(number(actor),number(target)),
                           segment=self.segments, turn=self.capture["turn"])

    def end_block(self, buy):
        event = self.active
        self.active = None
        if (event is None or self.capture is None or event["turn"] != self.capture["turn"]
                or event["segment"] != self.capture["segment"]):
            return
        actor = str(event["action_block"]["entity"])
        target = str(event["action_block"]["target"])
        family = event["family"]
        after = self.resources()
        actor_after, target_after = self.typed_row(actor), self.typed_row(target) if event["target"] else None
        receipt = None
        if (family.startswith("buy_") and buy and buy["received"] and event["target"]):
            receipt = dict(kind="shop_target_to_recorder_hand_within_block", pre=event["target"], after=target_after)
        elif family == "play_minion" and actor_after["zone"] == 1 and actor_after["controller"] == int(self.owner):
            receipt = dict(kind="same_minion_entity_from_hand_to_board", pre=event["actor"], after=actor_after)
        elif family == "cast_spell" and actor_after["zone"] not in (None,3):
            receipt = dict(kind="same_spell_entity_left_hand_within_block", pre=event["actor"], after=actor_after)
        elif family == "hero_power":
            receipt = dict(kind="recorder_owned_hero_power_play_block")
        elif family == "board_entity_action":
            post = self.snapshot()["board"]
            prior = {x["entity"]:x["position"] for x in event["pre"]["board"]}
            changed = [dict(entity=x["entity"],before=prior[x["entity"]],after=x["position"]) for x in post
                       if x["entity"] in prior and prior[x["entity"]] is not None and x["position"] is not None
                       and prior[x["entity"]] != x["position"]]
            if changed:
                receipt = dict(kind="board_positions_changed_within_recorder_play", changed=changed)
        elif family == "upgrade" and event["pre"]["resources"]["tier"] is not None and after["tier"] is not None:
            if after["tier"]>event["pre"]["resources"]["tier"]:
                receipt = dict(kind="manual_button_and_tier_increase")
        elif family == "sell" and event["target"] and event["target"]["zone"]==1 and target_after["zone"] != 1:
            receipt = dict(kind="sell_target_left_board_within_block", pre=event["target"], after=target_after)
        elif family in ("refresh","freeze"):
            receipt = dict(kind="recorder_button_play")
            if family == "refresh":
                post_shop = self.snapshot()["shop"]
                old_eids = {m["entity"] for m in event["pre"]["shop"]}
                post_eids = {m["entity"] for m in post_shop}
                receipt.update(post_shop=post_shop, observed_shop_entity_set_changed=post_eids!=old_eids)
        event.update(end_ordinal=self.ordinal, after_resources=after, receipt=receipt)
        self.capture["events"].append(event)

    def update(self, eid, tag, value):
        if eid is not None and tag in TAGS:
            key = TAGS[tag]
            old = self.trace_state[eid].get(key)
            value = number(value)
            if (self.capture is not None and key=="position" and old is not None and value!=old and not self.blocks
                    and self.trace_state[eid].get("controller")==int(self.owner) and self.trace_state[eid].get("zone")==1
                    and self.trace_state[eid].get("type")==4):
                self.mark_gap("board_position_delta_without_action", entity=number(eid), before=old, after=value)
            self.trace_state[eid][key] = value

    active = None

    def start(self, name, attrs):
        self.ordinal += 1
        parent, context = self.stack[-1] if self.stack else (None,None)
        if name == "GameEntity" and parent == "Game":
            if self.capture is not None:
                self.gaps["reconnect_round_discarded"] += 1
            self.trace_state.clear()
            self.capture = self.last_menu = self.last_choice = self.active = None
        elif name == "FullEntity":
            self.trace_state.pop(attrs.get("id") or attrs.get("entity"), None)
        elif name == "Tag" and parent in ENTITY_NODES and parent != "GameEntity":
            self.update(context, attrs.get("tag"), attrs.get("value"))
        elif name == "TagChange" and parent in ("Game","Block"):
            self.update(attrs.get("entity"), attrs.get("tag"), attrs.get("value"))
        elif name == "HideEntity" and parent in ("Game","Block") and attrs.get("zone"):
            self.update(attrs.get("entity"), "49", attrs["zone"])
        if self.capture is not None:
            if name == "Block" and parent == "Game":
                self.begin_block(attrs)
            if name == "Options":
                self.menu = dict(ordinal=self.ordinal, id=number(attrs.get("id")), options=[])
                self.option_stack = []
            elif self.menu is not None and name in ("Option","SubOption"):
                node = {k:number(attrs.get(k)) for k in ("entity","error","index","type")}
                node.update(targets=[], sub_options=[])
                if name == "Option":
                    self.menu["options"].append(node)
                elif self.option_stack:
                    self.option_stack[-1]["sub_options"].append(node)
                self.option_stack.append(node)
            elif name == "Target" and self.option_stack:
                self.option_stack[-1]["targets"].append({k:number(attrs.get(k)) for k in ("entity","error","index")})
            # This XML attribute contains the Player entity, not the controller number.
            if name == "Choices" and attrs.get("playerID")==self.recorder:
                self.choice = dict(ordinal=self.ordinal, id=number(attrs.get("id")), source=number(attrs.get("source")), options=[])
            elif name == "Choice" and self.choice is not None and parent=="Choices":
                self.choice["options"].append(self.typed_row(attrs.get("entity")))
            elif name == "ChosenEntities" and attrs.get("playerID")==self.recorder:
                self.choice_reply = dict(ordinal=self.ordinal, count=number(attrs.get("count")), entities=[],
                                         entity_attribute=number(attrs.get("entity")),
                                         pre=self.snapshot(), preceding_choices=self.last_choice)
            elif name == "Choice" and self.choice_reply is not None and parent=="ChosenEntities":
                self.choice_reply["entities"].append(number(attrs.get("entity")))
        super().start(name, attrs)

    def end(self, name):
        parent = self.stack[-2][0] if len(self.stack)>1 else None
        if name=="Block" and parent=="Game" and self.active is not None:
            self.end_block(self.stack[-1][1])
        if name in ("Option","SubOption") and self.option_stack:
            self.option_stack.pop()
        if name=="Options" and self.menu is not None:
            self.menu["end_ordinal"] = self.ordinal
            self.last_menu, self.menu = self.menu, None
        if name=="Choices" and self.choice is not None:
            self.last_choice, self.choice = self.choice, None
        if name=="ChosenEntities" and self.choice_reply is not None:
            if self.capture is not None:
                selected = self.choice_reply
                offered = selected["preceding_choices"]
                options = {e["entity"] for e in offered["options"] if e} if offered else set()
                verified = selected["count"] == len(selected["entities"]) and bool(options) and set(selected["entities"]) <= options
                self.capture["events"].append(dict(selected, end_ordinal=self.ordinal, family="choose_entities",
                                                   turn=self.capture["turn"], segment=self.segments,
                                                   receipt=dict(kind="selected_entities_in_latest_own_choices") if verified else None))
                self.last_choice = None
            self.choice_reply = None
        super().end(name)


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError(f"Pinned train-side metadata changed: {path.name}")
    return json.loads(raw)


def roster():
    receipt = json.loads(RELEASE.read_bytes())
    train = pinned(LOCAL/"banks/train.json", receipt["roles"]["train"]["sha256"])
    roles = pinned(LOCAL/"roles.json", receipt["roles_sha256"])
    paths = json.loads((LOCAL/"train-paths.json").read_bytes())
    allowed = set(train["source_games"])
    selected = [x for x in roles["files"] if x["role"]=="train" and x["source_game"] in allowed]
    if (train["role"]!="train" or train["build"]!=258741 or len(allowed)!=185 or len(selected)!=185
            or {x["source_game"] for x in selected}!=allowed or {x["sha256"] for x in selected}!=set(paths)):
        raise ValueError("Train-only roster did not verify")
    return selected, paths, receipt


def scan_task(task):
    source, p, audit = task
    path = Path(p)
    if digest(path)!=source["sha256"]:
        raise ValueError("Training XML changed relative to its admitted hash")
    event = Trace(source["source_game"])
    xml = etree.XMLParser(target=event, no_network=True, load_dtd=False, resolve_entities=False)
    etree.parse(str(path), xml)
    if audit:
        mirror = read_rows(path)
        expected = {k:x for k,x in event.completed.items() if 6<=k<=12}
        if set(expected)!=set(mirror) or any(expected[t][k]!=mirror[t][k] for t in expected
                                             for k in ("start","end","rolls","buttons","receipts","offered","bought")):
            raise ValueError("Independent DOM recruitment audit disagrees")
        doc = etree.parse(str(path), etree.XMLParser(no_network=True, load_dtd=False, resolve_entities=False))
        all_nodes = tuple(doc.getroot().iter())
        audited = 0
        for trace in event.complete.values():
            for a in trace["events"]:
                if a["family"]=="choose_entities":
                    continue
                node = all_nodes[a["ordinal"]-1]
                wire = a["action_block"]
                if (node.tag!="Block" or number(node.get("entity"))!=wire["entity"]
                        or number(node.get("target"))!=wire["target"] or number(node.get("type"))!=wire["type"]):
                    raise ValueError("Event locator does not resolve to its original XML block")
                menu = a["client_menu"]["menu"]
                if menu and all_nodes[menu["ordinal"]-1].tag!="Options":
                    raise ValueError("Menu locator does not resolve to its original Options element")
                audited += 1
    else:
        audited = 0
    if event.capture:
        event.gaps["log_ended_inside_recruitment"] += 1
    return dict(source_game=source["source_game"], recorder_group=hashlib.sha256(source["recorder_group"].encode()).hexdigest()[:20],
                source_sha256=source["sha256"], final_place=event.final_place(), segments=event.segments,
                raw_recruitment_rejections=dict(event.rejected), observed_gaps=dict(event.gaps), independently_audited_blocks=audited,
                rounds=[dict(r,events=sorted(r["events"],key=lambda a:a["ordinal"])) for _,r in sorted(event.complete.items())])


def publish(path, value, gzip_output=False):
    import gzip

    contents = (json.dumps(value, ensure_ascii=True, separators=(",",":"), allow_nan=False)+"\n").encode()
    if gzip_output:
        contents = gzip.compress(contents, compresslevel=4, mtime=0)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes()!=contents:
            raise ValueError(f"Committed Firestone artifact changed: {path.name}")
    else:
        partial = path.with_suffix(path.suffix+".partial")
        partial.write_bytes(contents)
        partial.replace(path)
    return hashlib.sha256(contents).hexdigest()


def leg(a, family=None):
    return bool(a.get("receipt")) and (family is None or a["family"]==family)


def nomination(source, before, after, upgrade, refreshed, buy, field):
    steps = [upgrade, *([refreshed] if refreshed else []), buy, field]
    events = before["events"] + ([] if before is after else after["events"])
    first, last = upgrade["ordinal"], field["end_ordinal"]
    gaps = [g for r in ([before] if before is after else [before,after]) for g in r["gaps"] if first<g["ordinal"]<last]
    unexplained = [e["ordinal"] for e in events if first<e["ordinal"]<last
                   and (e["family"] in {"other_recorder_play","unclassified_hand_play","board_entity_action"}
                        or e["family"]=="choose_entities" and not e["receipt"])]
    latest_menu = all(e.get("client_menu",{}).get("matches") for e in steps)
    target = buy["target"]["entity"]
    opening_action = after["events"][0] if before is not after and after["events"] else None
    opening_hit = bool(opening_action and any(m["entity"]==target for m in opening_action["pre"]["shop"]))
    refreshed_to_target = bool(refreshed and not any(m["entity"]==target for m in refreshed["pre"]["shop"])
                               and any(m["entity"]==target for m in refreshed["receipt"]["post_shop"]))
    return dict(source_game=source["source_game"], recorder_group=source["recorder_group"], segment=before["segment"],
                upgrade_turn=before["turn"], acquisition_turn=after["turn"], old_tier=upgrade["pre"]["resources"]["tier"],
                new_tier=upgrade["after_resources"]["tier"], target_card=buy["target"]["card"],
                target_dbf_id=buy["target"]["dbf_id"], target_printed_tier=buy["target"]["printed_tier"],
                target_entity=buy["target"]["entity"], ordinals=dict(upgrade=upgrade["ordinal"],
                refresh=refreshed["ordinal"] if refreshed else None,buy=buy["ordinal"],field=field["ordinal"]),
                gap_free=not gaps and not unexplained, all_landmarks_in_latest_logged_menu=bool(latest_menu),
                target_appeared_in_refresh_block=refreshed_to_target if refreshed else None,
                first_logged_next_turn_action=opening_action["ordinal"] if opening_action else None,
                target_in_first_logged_next_turn_pre_action_shop=opening_hit if opening_action else None,
                buy_is_first_logged_next_turn_action=(opening_action["ordinal"]==buy["ordinal"]) if opening_action else None,
                gap_ordinals=[g["ordinal"] for g in gaps]+unexplained,
                interleaves=[dict(ordinal=e["ordinal"],turn=e["turn"],family=e["family"]) for e in events
                             if first<e["ordinal"]<last and e not in steps],
                gold_at_landmarks={e["family"]:e["pre"]["resources"] for e in steps})


def nominate(source):
    routes = defaultdict(list)
    rounds = {r["turn"]:r for r in source["rounds"]}
    for t, before in rounds.items():
        for i, up in enumerate(before["events"]):
            if not leg(up,"upgrade"):
                continue
            old = up["pre"]["resources"]["tier"]
            new = up["after_resources"]["tier"]
            if not old or new!=old+1:
                continue
            for extra in (0,1):
                after = rounds.get(t+extra)
                if not after or after["segment"]!=before["segment"] or after["start_tier"]!=new and extra:
                    continue
                work = after["events"] if extra else after["events"][i+1:]
                latest_refresh = None
                for j, buy in enumerate(work):
                    if leg(buy,"refresh"):
                        latest_refresh = buy
                    if (not leg(buy,"buy_minion") or not buy["target"]["printed_tier"]
                            or not old < buy["target"]["printed_tier"] <= new or (extra==0 and latest_refresh is None)):
                        continue
                    field = next((a for a in work[j+1:] if leg(a,"play_minion")
                                  and a["action_block"]["entity"]==buy["target"]["entity"]),None)
                    if field:
                        family = "upgrade_refresh_higher_tier_buy_field" if not extra else (
                                 "upgrade_next_turn_refresh_higher_tier_buy_field" if latest_refresh else
                                 "upgrade_next_turn_open_shop_higher_tier_buy_field")
                        routes[family].append(nomination(source,before,after,up,latest_refresh,buy,field))
    return routes


def run(workers):
    allowed, paths, release = roster()
    allowed.sort(key=lambda s:s["source_game"])
    audit = {s["source_game"] for s in sorted(allowed,key=lambda s:hashlib.sha256(
        ("human-route-dom-audit/"+s["source_game"]).encode()).digest())[:12]}
    protocol = dict(
        build=258741, mode="ordinary solo", eligible_sources=len(allowed), phase_turns=[LOW,HIGH],
        train_bank_sha256=release["roles"]["train"]["sha256"], roles_sha256=release["roles_sha256"],
        script_sha256=digest(Path(__file__)), pinned_card_catalog_sha256=digest(HOME_DATA/"inputs/258741-en.json"),
        coverage="Only SHA-verified XML from local train-paths manifest and admitted train roster. No native simulation or sealed sources read.",
        decoder="Only recorder-owned root PLAY blocks, own ChosenEntities, and ordered visible-zone tag snapshots. "
                "Ordinal is one-based XML preorder start-element count, including the HSReplay document node; "
                "end_ordinal is its last contained start-element ordinal. Drop incomplete or repeated ambiguous turns at reconnect or nonconsecutive phases.",
        uncertainty="An option matched semantically to the most-recent logged client menu is not an observed SendOption, "
                    "complete current legality, or a native action index. Position is logged zone position, not inferred click destination. "
                    "Group own board, own hand and ordinary shop by logged controller/zone/type. Missing tags remain null. "
                    "Gold is marked implied only when all three observed components are available; timing and exact simulator-equivalence remain unverified.",
        nomination="Terminal-verified recorder winners only. Manual button and actual tier increase; ordinary target "
                   "transfers from shop to hand in its own PLAY; the exact minion entity subsequently enters recorder board via PLAY. "
                   "Target printed tier above old tier and at most new tier. Same-turn candidates require explicit refresh; "
                   "adjacent-turn candidates split by observed intervening refresh and require two consecutive complete turns in one segment. "
                   "Track every intervening observed recorder action or known gap separately. Prefer a no-observed-gap, latest-menu-"
                   "matched example per source within exact family/turns/tier, then earliest upgrade and buy ordinals. "
                   "Retain source and recorder-group denominators.",
        independent_audit="Twelve admitted XML files selected by hashed source; call established independent DOM recruitment decoder "
                          "and verify exported PLAY/Options locators against DOM nodes. No placements used to select audit sample.",
    )
    protocol_sha = publish(DEST/"protocol.json",protocol)
    tasks = [(s,paths[s["sha256"]],s["source_game"] in audit) for s in allowed]
    index, repeated = {}, defaultdict(dict)
    all_rounds, all_places, winner_turns, manual, eligible = Counter(),Counter(),Counter(),Counter(),Counter()
    states, gaps, accepted_groups = defaultdict(Counter),Counter(),set()
    dom_blocks = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, source in enumerate(pool.map(scan_task,tasks),1):
            id_ = source["source_game"]
            file = DEST/"records"/f"{id_}.json.gz"
            source["protocol_sha256"] = protocol_sha
            checksum = publish(file,source,gzip_output=True)
            index[id_] = dict(path=file.relative_to(DEST).as_posix(), sha256=checksum, source_sha256=source["source_sha256"],
                              recorder_group=source["recorder_group"], final_place=source["final_place"],
                              completed_turns=len(source["rounds"]))
            dom_blocks += source["independently_audited_blocks"]
            all_places[str(source["final_place"])] += 1
            gaps.update(source["observed_gaps"])
            winner = source["final_place"]==1
            if winner:
                accepted_groups.add(source["recorder_group"])
            for turn in source["rounds"]:
                t = turn["turn"]
                all_rounds[t] += 1
                winner_turns[t] += int(winner)
                for e in turn["events"]:
                    family = e["family"]
                    info = states[family]
                    info.update(events=1, winner_events=int(winner), verified_receipt=int(bool(e.get("receipt"))),
                                menu_semantic_match=int(bool(e.get("client_menu",{}).get("matches"))),
                                complete_resource_components=int(e["pre"]["resources"]["implied_gold"] is not None),
                                unknown_zone_entities=int(bool(e["pre"]["unknown_zone_entities"])))
                    for zone, integ in e["pre"]["integrity"].items():
                        info[f"{zone}_observed_positions_unique_and_cards_known"]+=int(all(integ.values()))
                    if winner and leg(e,"upgrade"):
                        old,new = e["pre"]["resources"]["tier"], e["after_resources"]["tier"]
                        manual[f"T{t}:{old}->{new}"] += 1
            if winner:
                for kind, examples in nominate(source).items():
                    for x in examples:
                        family = f"{kind}.T{x['upgrade_turn']}-T{x['acquisition_turn']}.{x['old_tier']}-to-{x['new_tier']}"
                        eligible[family] += 1
                        previous = repeated[family].get(id_)
                        if previous is None or (not x["gap_free"],not x["all_landmarks_in_latest_logged_menu"],x["ordinals"]["upgrade"],
                                                x["ordinals"]["buy"]) < (not previous["gap_free"],not previous["all_landmarks_in_latest_logged_menu"],
                                                                        previous["ordinals"]["upgrade"],previous["ordinals"]["buy"]):
                            repeated[family][id_] = x
            if j==1 or j%15==0 or j==len(tasks):
                print(f"Firestone train traces {j}/{len(tasks)}; {len(repeated)} observed timing/tier patterns",flush=True)
    patterns = {}
    for family, candidates in sorted(repeated.items()):
        cases = list(candidates.values())
        strict = [x for x in cases if x["gap_free"] and x["all_landmarks_in_latest_logged_menu"]]
        supported = [x for x in cases if x["gap_free"]]
        patterns[family] = dict(raw_sequences=eligible[family], distinct_sources=len(cases),
                                distinct_recorders=len({x["recorder_group"] for x in cases}),
                                gap_free_sources=len(supported), gap_free_recorders=len({x["recorder_group"] for x in supported}),
                                gap_free_all_menus_sources=len(strict), gap_free_all_menus_recorders=len({x["recorder_group"] for x in strict}),
                                target_appeared_in_refresh_block_sources=sum(x["target_appeared_in_refresh_block"] is True for x in supported),
                                target_in_first_logged_next_turn_shop_sources=sum(x["target_in_first_logged_next_turn_pre_action_shop"] is True for x in supported),
                                buy_is_first_logged_next_turn_action_sources=sum(x["buy_is_first_logged_next_turn_action"] is True for x in supported),
                                examples=cases)
    cases_sha = publish(DEST/"candidate-routes.json",dict(protocol_sha256=protocol_sha, patterns=patterns))
    publish(DEST/"summary.json",dict(protocol_sha256=protocol_sha, candidate_routes_sha256=cases_sha,
            source_games=len(index), terminal_placements=dict(all_places), terminal_verified_winner_recorders=len(accepted_groups),
            complete_rounds_by_turn=dict(all_rounds), complete_winner_rounds_by_turn=dict(winner_turns),
            verified_manual_upgrade_steps_on_winner_rounds=dict(manual), per_action_visibility_and_receipts=dict(states),
            observed_gaps=dict(gaps), independent_dom_sources=len(audit), independent_dom_verified_blocks=dom_blocks,
            patterns={key:{k:v for k,v in value.items() if k!="examples"} for key,value in patterns.items()}, source_records=index))
    print(f"Completed {len(index)} training-source receipts; {all_places}; independently audited {dom_blocks} action locators",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    run(parser.parse_args().workers)
