"""Audit normal Timewarp offers and spell-sourced cross-game Discovers in 37.2 Power logs."""
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZipFile

from verify_season15_source_groups import CONNECTION, timestamp


BUILD = "258741"
SOLO = "GT_BATTLEGROUNDS"
MARKET = "BG34_BlackMarket"
ORDINARY = "BG34_Treasure_966"
MASTER = "BG34_Treasure_902"
POWER = b"GameState.DebugPrintPower() - "
CHOICES = b"GameState.DebugPrintEntityChoices() - "
CHOSEN = b"GameState.DebugPrintEntitiesChosen() - "
GAME = b"GameState.DebugPrintGame() - "
THIEF = re.compile(rb"\b(BG34_Treasure_(?:902|966))\b")
DAY = 86_400_000_000
CARD = re.compile(rb"\bcardId=(\w+)")
EID = re.compile(rb"\bid=(\d+)", re.I)
CREATE = re.compile(rb"FULL_ENTITY - Creating ID=(\d+) CardID=(\w*)")
REVEAL = re.compile(rb"(?:SHOW|CHANGE)_ENTITY - Updating Entity=(.+?) CardID=(\w*)")
CHANGE = re.compile(rb"TAG_CHANGE Entity=(.+?) tag=(\w+) value=(\S+)")


def source_id(seed):
    return sha256(f"stage5/258741/23/3459/{int(seed) % 2**32}".encode()).hexdigest()[:24]


def ref(text):
    card, entity = CARD.search(text), EID.search(text)
    return (int(entity[1]) if entity else None, card[1].decode() if card else None)


def read_network(path):
    times, keys = [], []
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        m = CONNECTION.search(line)
        if m:
            now = timestamp(line)
            if times:
                now += (times[-1] // DAY) * DAY
                if now < times[-1] - DAY // 2:
                    now += DAY
            times.append(now)
            keys.append(m.groups())
    return times, keys


def inventory(path):
    times, keys = read_network(path.parent / "GameNetLogger.log")
    segments = []
    segment = None
    spectating = game_header = False
    choice = selection = None
    clock = None
    digest = sha256()
    with path.open("rb") as lines:
        for lineno, raw in enumerate(lines, 1):
            digest.update(raw)
            if b"Begin Spectating" in raw:
                spectating = True
            if b"End Spectator Mode" in raw:
                spectating = False
            if POWER in raw:
                e = raw.partition(POWER)[2].strip()
                if e == b"CREATE_GAME":
                    now = timestamp(raw[:30].decode("ascii"))
                    if clock is not None:
                        now += (clock // DAY) * DAY
                        if now < clock - DAY // 2:
                            now += DAY
                    elif times and now < times[0] - DAY // 2:
                        now += DAY
                    clock = now
                    idx = bisect_right(times, now) - 1
                    segment = dict(number=len(segments)+1, spectating=spectating, menus=[], chosen={},
                                   terminal=False, mulligan=False, words=set(), played={}, taken={},
                                   connection=idx if idx >= 0 and now-times[idx] <= 60_000_000 else None)
                    segments.append(segment)
                    choice = selection = None
                    game_header = False
                elif segment is not None:
                    if e.startswith(b"GameEntity EntityID="):
                        game_header = True
                    elif game_header and e.startswith(b"tag="):
                        if e.startswith(b"tag=GAME_SEED value="):
                            segment["source"] = source_id(e.rsplit(b"=",1)[1])
                        if e.startswith(b"tag=TURN value="):
                            segment["turn"] = int(e.rsplit(b"=",1)[1])
                    else:
                        game_header = False
                    if e.startswith(b"TAG_CHANGE Entity=GameEntity tag=TURN value="):
                        segment["turn"] = int(e.rsplit(b"=",1)[1])
                    if e.startswith(b"TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE"):
                        segment["terminal"] = True
                    if b"BG34_Treasure_" in e:
                        segment["words"].update(x.decode() for x in THIEF.findall(e))
                        if b"cardId=BG34_Treasure_" in e:
                            entity, card = ref(e)
                            if e.startswith(b"BLOCK_START BlockType=PLAY ") and card in (MASTER,ORDINARY):
                                segment["played"].setdefault((entity,card),lineno)
                            if e.startswith(b"TAG_CHANGE ") and b"tag=ZONE value=HAND" in e:
                                segment["taken"].setdefault((entity,card),lineno)
            elif segment is not None and GAME in raw:
                k, _, v = raw.partition(GAME)[2].strip().partition(b"=")
                if k in (b"BuildNumber", b"GameType", b"ScenarioID"):
                    segment[k.decode()] = v.decode()
            elif segment is not None and CHOICES in raw:
                e = raw.partition(CHOICES)[2].strip()
                if e.startswith(b"id="):
                    choice = None
                    if b"ChoiceType=MULLIGAN" in e:
                        segment["mulligan"] = True
                        segment["owner"] = e.partition(b"Player=")[2].partition(b" TaskList=")[0]
                    if b"ChoiceType=GENERAL" in e:
                        choice = dict(id=int(e.split()[0][3:]), turn=segment.get("turn"), options=[], line=lineno)
                        segment["menus"].append(choice)
                elif choice is not None:
                    if e.startswith(b"Source="):
                        choice["source"] = ref(e)
                    elif e.startswith(b"Entities["):
                        choice["options"].append(ref(e))
            elif segment is not None and CHOSEN in raw:
                e = raw.partition(CHOSEN)[2].strip()
                if e.startswith(b"id="):
                    selection = int(e.split()[0][3:])
                elif selection is not None and EID.search(e):
                    segment["chosen"][selection] = (ref(e),lineno)
    return digest.hexdigest(), segments, keys


def group(segments):
    games = []
    for seg in segments:
        source = seg.get("source")
        if not games or source is None or games[-1]["source"] != source:
            games.append(dict(source=source, segments=[]))
        games[-1]["segments"].append(seg)
    return games


def solo(game):
    return all((s.get("BuildNumber"),s.get("GameType"),s.get("ScenarioID")) == (BUILD,SOLO,"3459")
               for s in game["segments"]) and game["source"] is not None


def owners(game):
    return {seg["owner"] for seg in game["segments"] if seg.get("owner")}


def menu_exam(game):
    complete = {}
    discovered = {}
    ready, casts, purchases = {}, {}, {}
    for s in game["segments"]:
        for entity, line in s["taken"].items():
            ready.setdefault(entity,line)
        for entity, line in s["played"].items():
            casts.setdefault(entity,line)
    for s in game["segments"]:
        for m in s["menus"]:
            spell = m.get("source")
            if not spell:
                continue
            opts = m["options"]
            cards = [card for eid, card in opts]
            selected, chosen_line = s["chosen"].get(m["id"],(None,None))
            if spell[1] == MARKET and m["turn"] in (11,17):
                if selected in opts and selected[1] in (ORDINARY,MASTER):
                    purchases.setdefault(selected,(m["line"],chosen_line))
                merchandise = [(eid,c) for eid,c in opts if c != MARKET+"_Skip"]
                if (len(merchandise) == 5 and len(opts) in (5,6) and all(cards)
                        and None not in [eid for eid,c in opts] and len({eid for eid,c in opts}) == len(opts)):
                    complete[m["turn"],tuple(merchandise)] = [c for _,c in merchandise]
            if spell[1] in (ORDINARY,MASTER):
                if selected is None or selected not in opts:
                    continue
                discovered[spell,tuple(opts)] = dict(card=spell[1], cast=spell in casts, obtained=spell in ready,
                    spell_eid=spell[0],raw_turn=m["turn"], option_ids=cards, selected=selected,
                    choice_line=m["line"], selected_line=chosen_line,segment=s["number"])
    for d in discovered.values():
        d["from_complete_offer"] = any((d["spell_eid"],d["card"]) in opt for _,opt in complete)
        spell = (d["spell_eid"], d["card"])
        menu_line, menu_chosen = purchases.get(spell,(None,None))
        steps = [menu_line,menu_chosen,ready.get(spell),casts.get(spell),d["choice_line"],d["selected_line"]]
        d["ordered_purchase_cast_discover_pick"] = None not in steps and steps == sorted(set(steps))
        d["market_offer_to_pick_lines"] = steps
    return complete,list(discovered.values())


def predecessor(games, index, network):
    j = index - 1
    while j >= 0 and all(s["spectating"] for s in games[j]["segments"]):
        j -= 1
    if j < 0:
        return None
    prior, current = games[j],games[index]
    if not (solo(prior) and solo(current) and len(owners(prior)) == 1 and owners(prior) == owners(current)
            and prior["segments"][-1]["terminal"] and not any(s["spectating"] for s in prior["segments"]+current["segments"])):
        return None
    chain = [s for game in games[j:index+1] for s in game["segments"]]
    indices = [s["connection"] for s in chain]
    if None in indices or indices != sorted(indices):
        return None
    observed_keys = {network[i] for i in indices}
    if any(key not in observed_keys for key in network[min(indices):max(indices)+1]):
        return None
    prior_servers = {network[s["connection"]] for s in prior["segments"]}
    current_servers = {network[s["connection"]] for s in current["segments"]}
    if len(prior_servers) != 1 or len(current_servers) != 1 or prior_servers == current_servers:
        return None
    return prior, index-j-1


def resolve_entities(path, prior, event):
    want = {s["number"] for s in prior["segments"]} | {event["segment"]}
    seg = 0
    state = {}
    last_snapshot = hand = None
    target_eid = event["selected"][0]
    tag_entity = None
    own = None
    with path.open("rb") as lines:
        for lineno, raw in enumerate(lines, 1):
            if POWER not in raw:
                continue
            e = raw.partition(POWER)[2].strip()
            if e == b"CREATE_GAME":
                seg += 1
                state = {}
                own = tag_entity = None
            if seg not in want:
                continue
            if e.startswith(b"tag=") and tag_entity is not None:
                k, _, v = e[4:].partition(b" value=")
                state[tag_entity][1][k] = v.split()[0] if v else b""
                continue
            tag_entity = None
            if e.startswith(b"Player EntityID="):
                controller = int(e.split(b"PlayerID=")[1].split()[0])
                own = min(controller,own) if own else controller
            elif m := CREATE.match(e):
                tag_entity = int(m[1])
                state[tag_entity] = [m[2].decode(),{}]
            elif m := REVEAL.match(e):
                target, _ = ref(m[1])
                if target is None and m[1].isdigit():
                    target = int(m[1])
                if target is not None:
                    tag_entity = target
                    state.setdefault(target,["",{}])
                    if m[2]:
                        state[target][0] = m[2].decode()
            elif m := CHANGE.match(e):
                if m[1] == b"GameEntity" and m[2] == b"TURN":
                    turn = int(m[3])
                    if seg != event["segment"] and turn > 0 and turn % 2 == 0 and own:
                        board = []
                        for card, tags in state.values():
                            if (tags.get(b"CONTROLLER"),tags.get(b"CARDTYPE"),tags.get(b"ZONE")) == (
                                    str(own).encode(),b"MINION",b"PLAY"):
                                board.append((int(tags.get(b"ZONE_POSITION",b"0")),card))
                        board.sort()
                        last_snapshot = dict(turn=turn//2, cards=[card for p,card in board],
                            positions_contiguous=[p for p,card in board] == list(range(1,len(board)+1)),
                            line=lineno)
                    continue
                target = int(m[1]) if m[1].isdigit() else ref(m[1])[0]
                if target not in state:
                    continue
                state[target][1][m[2]] = m[3]
                if seg == event["segment"] and target == target_eid and lineno > event["choice_line"] and (
                        m[2],m[3]) == (b"ZONE",b"HAND") and hand is None:
                    card,tags = state[target]
                    hand = dict(line=lineno, card=card, attack=int(tags.get(b"ATK",b"-1")),
                                health=int(tags.get(b"HEALTH",b"-1")))
    return last_snapshot, hand


def power_files(logs):
    snapshots = sorted(logs.glob("Hearthstone_*.zip"))
    live = sorted(logs.glob("Hearthstone_*/Power*.log"))
    if snapshots and live:
        raise ValueError("Choose one frozen or live input set to avoid counting the same session twice")
    if live:
        yield from live
    for snapshot in snapshots:
        with ZipFile(snapshot) as files, tempfile.TemporaryDirectory() as temp:
            power, = [n for n in files.namelist() if n in ("Power.log","Power_old.log")]
            for name in (power, "GameNetLogger.log"):
                with files.open(name) as source, (Path(temp)/name).open("wb") as target:
                    shutil.copyfileobj(source,target)
            yield Path(temp)/power


def audit(logs):
    sessions, cases, counts = [], [], Counter()
    target_sourced_games = set()
    for power in power_files(logs):
        checksum, segments, network = inventory(power)
        games = group(segments)
        local = Counter()
        for i,g in enumerate(games):
            if not solo(g) or not any(s["mulligan"] for s in g["segments"]) or any(s["spectating"] for s in g["segments"]):
                continue
            local["ordinary_solo_with_recorded_opening"] += 1
            menus, discoveries = menu_exam(g)
            for (turn,opts),cards in menus.items():
                local[f"complete_initial_menu_turn_{(turn+1)//2}"] += 1
                if ORDINARY in cards:
                    local["complete_menus_offering_ordinary"] += 1
                if MASTER in cards:
                    local["complete_menus_offering_master"] += 1
            for word in (MASTER,ORDINARY):
                if any(word in s["words"] for s in g["segments"]):
                    local["games_with_literal_"+word] += 1
            for event in discoveries:
                pair = predecessor(games,i,network)
                selected = event["selected"][1]
                row = {k:v for k,v in event.items() if k not in ("selected","spell_eid","segment")}
                row.update(successor=g["source"],selected=selected,power_sha256=checksum)
                target_sourced_games.add(g["source"])
                if pair:
                    prior, skipped = pair
                    target_sourced_games.add(prior["source"])
                    board, hand = resolve_entities(power,prior,event)
                    row.update(predecessor=prior["source"],intervening_spectator_only_games=skipped,
                               last_recruit_end=board, hand_entry=hand)
                    if board is not None:
                        row["discover_options_on_prior_board"] = Counter(event["option_ids"]) <= Counter(board["cards"])
                        row["last_recruit_is_terminal_combat"] = prior["segments"][-1].get("turn") == board["turn"] * 2
                cases.append(row)
        counts.update(local)
        sessions.append(dict(power_sha256=checksum,network_sha256=sha256((power.parent/"GameNetLogger.log").read_bytes()).hexdigest(),
                             segments=len(segments),counts=dict(local)))
    if not sessions or not counts.get("ordinary_solo_with_recorded_opening"):
        raise ValueError("No normal solo opening segments for the target build in these sessions")
    for key in ("complete_menus_offering_master","complete_menus_offering_ordinary",
                "games_with_literal_"+ORDINARY,"games_with_literal_"+MASTER):
        counts.setdefault(key,0)
    return dict(build=int(BUILD),mode=SOLO,scenario=3459, native="6c2afe6701810e7c",
                counts=dict(counts),sessions=sessions,discover_cases=cases,
                source_groups_used_for_previous_board_or_discover=sorted(target_sourced_games))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.logs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists() and json.loads(args.out.read_bytes()) != result:
        raise ValueError("Existing receipt differs. Use a new output for a new input set.")
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(result["counts"])
    print("Completed spell-sourced choices",len(result["discover_cases"]))
