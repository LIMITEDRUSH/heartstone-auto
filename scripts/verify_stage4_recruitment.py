"""Independent traversal of the frozen training XML for the recorder recruitment statistics."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from hearthstone.enums import BlockType, CardType, GameTag, OptionType, Zone
from lxml import etree

from check_stage3_replay_view import DATA, ROOT, sha, source_header


TURN = str(int(GameTag.TURN))
TIER = str(int(GameTag.PLAYER_TECH_LEVEL))
CONTROLLER = str(int(GameTag.CONTROLLER))
ZONE = str(int(GameTag.ZONE))
TYPE = str(int(GameTag.CARDTYPE))
BUTTON = {"TB_BaconShop_DragBuy":"minion", "TB_BaconShop_DragBuy_Spell":"spell"}
TYPES = {"minion":int(CardType.MINION), "spell":int(CardType.BATTLEGROUND_SPELL)}
LOW, HIGH = 6,12


def receipt(block, eid, owner):
    """Require the same shop target to enter HAND under recorder control inside this exact PLAY."""
    controller, zone = owner+8, int(Zone.PLAY)
    for node in block.iterdescendants("TagChange","FullEntity","ShowEntity","ChangeEntity","HideEntity"):
        if (node.get("entity") or node.get("id")) != eid:
            continue
        if node.tag == "TagChange":
            fields = [(node.get("tag"),node.get("value"))]
        elif node.tag == "HideEntity":
            fields = [(ZONE,node.get("zone"))] if node.get("zone") else []
        else:
            fields = [(t.get("tag"),t.get("value")) for t in node.iterchildren("Tag")]
        for key,value in fields:
            if key == ZONE:
                zone = int(value)
            elif key == CONTROLLER:
                controller = int(value)
            if zone == Zone.HAND and controller == owner:
                return True
    return False


def state_row(raw, opening):
    return dict(raw=raw, start=opening, tier_rises=0, menus=0, rolls=0, buttons=Counter(), receipts=Counter(),
                offered=set(), bought=set())


def read_rows(path):
    parser = etree.XMLParser(no_network=True,load_dtd=False,resolve_entities=False,huge_tree=False)
    with path.open("rb") as stream:
        doc = etree.parse(stream,parser)
    if doc.docinfo.doctype:
        raise ValueError("DTD forbidden")
    game, = doc.getroot().iterchildren("Game")
    if tuple(game.get(k) for k in ("buildNumber","gameType","scenarioID")) != ("258741","23","3459"):
        raise ValueError("Unexpected header")
    me = recorder = game_entity = raw = row = None
    entities = {}
    result = defaultdict(list)

    def change(eid,key,value):
        nonlocal raw,row
        if eid == game_entity and key == TURN:
            new = int(value)
            if raw != new:
                tier = entities.get(recorder,{}).get(TIER)
                if row is not None and new == row["raw"]+1 and tier in range(1,8):
                    row["end"] = tier
                    result[new//2].append(row)
                raw = new
                row = None
                if new%2 and LOW <= (new+1)//2 <= HIGH and tier in range(1,8):
                    row = state_row(new,tier)
        elif key in (TIER,ZONE,CONTROLLER,TYPE):
            obj = entities.setdefault(eid,{})
            now = int(value)
            if key == TIER and eid == recorder and row is not None and key in obj and now > obj[key]:
                row["tier_rises"]+=1
            obj[key] = now

    for node in game.iter():
        tag = node.tag
        if tag in ("GameEntity","Player","FullEntity","ShowEntity","ChangeEntity"):
            eid = node.get("id") or node.get("entity")
            if tag=="GameEntity":
                game_entity=eid
                raw=row=None
                entities={}
            elif tag=="Player" and node.get("isMainPlayer")=="true":
                recorder,me=eid,int(node.get("playerID"))
            if tag == "FullEntity":
                entities[eid]={}
            if node.get("cardID"):
                entities.setdefault(eid,{})["card"]=node.get("cardID")
            for t in node.iterchildren("Tag"):
                if eid == game_entity and t.get("tag") == TURN:
                    raw=int(t.get("value"))
                else:
                    change(eid,t.get("tag"),t.get("value"))
        elif tag=="TagChange":
            change(node.get("entity"),node.get("tag"),node.get("value"))
        elif tag=="HideEntity" and node.get("zone"):
            change(node.get("entity"),ZONE,node.get("zone"))
        elif row is not None and tag in ("Block","Options"):
            def target_ok(eid,kind):
                obj=entities.get(eid,{})
                return (obj.get(CONTROLLER)==me+8 and obj.get(ZONE)==Zone.PLAY
                        and obj.get(TYPE)==TYPES[kind] and bool(obj.get("card")))

            if tag=="Block" and int(node.get("type"))==BlockType.PLAY:
                actor=entities.get(node.get("entity"),{})
                if actor.get(CONTROLLER)!=me:
                    continue
                card=actor.get("card")
                if card in BUTTON:
                    kind,eid=BUTTON[card],node.get("target")
                    row["buttons"][kind]+=1
                    if target_ok(eid,kind) and receipt(node,eid,me):
                        row["receipts"][kind]+=1
                        row["bought"].add((kind,eid,entities[eid]["card"]))
                elif card=="TB_BaconShop_8p_Reroll_Button":
                    row["rolls"]+=1
            elif tag=="Options":
                row["menus"]+=1
                for option in node.iterchildren("Option"):
                    actor=entities.get(option.get("entity"),{})
                    if (option.get("error")!="-1" or int(option.get("type"))!=OptionType.POWER
                            or actor.get(CONTROLLER)!=me or actor.get("card") not in BUTTON):
                        continue
                    kind=BUTTON[actor["card"]]
                    for target in option.iterchildren("Target"):
                        eid=target.get("entity")
                        if target.get("error","-1")=="-1" and target_ok(eid,kind):
                            row["offered"].add((kind,eid,entities[eid]["card"]))
    return {t:rows[0] for t,rows in result.items() if all(r==rows[0] for r in rows)}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--xml",type=Path,required=True)
    cli.add_argument("--out",type=Path,default=ROOT/"results/curriculum-37.2/stage4/verification.json")
    args=cli.parse_args()
    output=ROOT/"results/curriculum-37.2/stage4/recorder-recruitment.json"
    reported=json.loads(output.read_bytes())
    train=DATA/"firestone-258741/train.json"
    if sha(train)!=reported["frozen_train_sha256"]:
        raise ValueError("Training partition mismatch")
    allowed=set(json.loads(train.read_bytes())["source_games"])
    seen=set()
    rounds=defaultdict(list)
    for path in sorted(args.xml.glob("*.xml")):
        src=source_header(path)
        if src not in allowed:
            continue
        if src in seen:
            raise ValueError("Duplicate source")
        seen.add(src)
        for t,r in read_rows(path).items():
            rounds[t].append(r)
    if seen!=allowed or len(seen)!=47:
        raise ValueError("Incomplete training split")
    differences={}
    per_card=defaultdict(Counter)
    verified={}
    for t in range(LOW,HIGH+1):
        rows=rounds[t]
        summary={"complete_recorder_rounds":len(rows),"rounds_with_options":sum(r["menus"]>0 for r in rows),
                 "start_tier_histogram":dict(Counter(str(r["start"]) for r in rows)),
                 "end_tier_histogram":dict(Counter(str(r["end"]) for r in rows)),
                 "rounds_with_tier_increase":sum(r["tier_rises"]>0 for r in rows),
                 "rounds_with_positive_net_tier_change":sum(r["end"]>r["start"] for r in rows),
                 "ordinary_reroll_button_plays":sum(r["rolls"] for r in rows)}
        verified[t]={k:summary[k] for k in ("complete_recorder_rounds","rounds_with_tier_increase")}
        for kind in TYPES:
            purchases=sum(r["receipts"][kind] for r in rows)
            stats=Counter()
            for row in rows:
                if not row["menus"]:
                    continue
                offers={x for x in row["offered"] if x[0]==kind}
                bought={x for x in row["bought"] if x[0]==kind}
                stats.update(dict(distinct_logged_buy_targets=len(offers),matched_bought_targets=len(offers&bought),
                                  bought_targets_missing_from_logged_options=len(bought-offers)))
                for k in offers:
                    per_card[(t,kind,k[2])].update(offers=1,bought=int(k in bought))
            summary[kind]=dict(buy_button_plays=sum(r["buttons"][kind] for r in rows),
                               verified_hand_receipts=purchases,**stats)
            verified[t][kind+"_hand_receipts"]=purchases
        discrepancies={k:{"independent":v,"published":reported["by_turn"][str(t)].get(k)}
                       for k,v in summary.items() if v!=reported["by_turn"][str(t)].get(k)}
        if discrepancies:
            differences[t]=discrepancies
    raw_cards={(r["turn"],r["kind"],r["card"]):{"offers":r["offers"],"bought":r["bought"]}
               for r in reported["per_card_turns"]}
    card_diffs=sum(per_card.get(k)!=raw_cards.get(k) for k in set(raw_cards)|set(per_card))
    verdict=dict(verified=not differences and not card_diffs,source_games=len(seen),
                 complete_source_rounds=sum(len(x) for x in rounds.values()),by_turn=verified,
                 source_round_aggregation="Each source-turn counted once after complete odd-to-next-even phase and exact boundary tiers. Segment-start snapshots do not create full rounds.",
                 purchase_verification="Independent DOM traversal. Resolve source button and target before PLAY, then inspect only descendants of that PLAY for the same target entering recorder HAND. Independently enumerate each option's direct targets and observe tiers at phase boundaries.",
                 matching_card_turn_type_rows=len(raw_cards)-card_diffs,card_row_differences=card_diffs,
                 differences=differences,reported_sha256=sha(output),audit_sha256=sha(Path(__file__)),
                 limitations=["Per-round offers count each distinct target entity and card once. Multiple observations and exposure duration are not separate opportunities.",
                              "Purchases use ordinary drag-button plays with confirmed transfers. They exclude other ways to acquire cards. Tier changes include effects, so they do not necessarily identify a paid upgrade.",
                              "The source is a winner-selected recorder sample with unverified rank percentiles. Coverage varies by turn and cannot estimate the target player population."])
    if args.out.exists() and json.loads(args.out.read_bytes())!=json.loads(json.dumps(verdict)):
        raise ValueError("Existing independent audit differs")
    args.out.write_text(json.dumps(verdict,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:verdict[k] for k in ("verified","source_games","complete_source_rounds","card_row_differences","differences")}),flush=True)
    if not verdict["verified"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
