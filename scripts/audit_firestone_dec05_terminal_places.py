"""Independently verify recorder placements on a deterministic subset of admitted train games."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path

from hearthstone.enums import CardType, GameTag, PlayState, State, Step
from lxml import etree

from freeze_firestone_dec05_sources import LOCAL, OUT, hash_file, hexhash, load, publish
from profile_firestone_training_bank import Recorder, card_ids


SALT = "firestone-dec05/terminal-identity-check/v1/"
INITIAL_PROFILE_SHA256 = "cfb7ec5eb4f7b13c6ae76f48ef906853cba67b95d58eb9a8c15e6269dfd4fea3"
TRACK = {GameTag.PLAYER_ID, GameTag.CARDTYPE, GameTag.ENTITY_ID, GameTag.STATE, GameTag.STEP,
         GameTag.PLAYSTATE, GameTag.HERO_ENTITY, GameTag.PLAYER_LEADERBOARD_PLACE, GameTag.CONTROLLER}


def tag_values(node):
    return {int(t.get("tag")): int(t.get("value")) for t in node.iterchildren("Tag") if int(t.get("tag")) in TRACK}


def place_from_terminal_segment(path):
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True, recover=False)
    doc = etree.parse(str(path), parser)
    if doc.docinfo.doctype:
        raise ValueError("DTD in replay")
    game, = doc.getroot().findall("Game")
    assert [game.get(k) for k in ("buildNumber","gameType","scenarioID")] == ["258741","23","3459"]
    segments = game.findall("GameEntity")
    terminal = segments[-1]
    main, = {(int(p.get("id")), int(p.get("playerID"))) for p in game.iterchildren("Player") if p.get("isMainPlayer") == "true"}
    actor, controller = main
    state = defaultdict(dict)
    # Reconnects sometimes place game and both player snapshots inside one
    # GameEntity. Their CARDTYPE and ENTITY_ID tags identify the separate records.
    record, records = None, []
    for node in terminal.iterchildren("Tag"):
        tag, value = int(node.get("tag")), int(node.get("value"))
        if tag == GameTag.CARDTYPE:
            record = {}
            records.append(record)
        if record is not None and tag in TRACK:
            record[tag] = value
    engine = int(terminal.get("id"))
    game_records = [r for r in records if r[GameTag.CARDTYPE] == CardType.GAME]
    assert len(game_records) == 1 and game_records[0][GameTag.ENTITY_ID] == engine
    inline_hero = None
    for record in records:
        eid = record[GameTag.ENTITY_ID]
        if record[GameTag.CARDTYPE] == CardType.PLAYER:
            if eid == actor:
                assert record[GameTag.PLAYER_ID] == controller
                inline_hero = record.get(GameTag.HERO_ENTITY)
        # CONTROLLER may precede its own record's CARDTYPE in flattened GameEntity data.
        record.pop(GameTag.CONTROLLER, None)
        state[eid].update(record)
    for sibling in terminal.itersiblings():
        for node in sibling.iter():
            parent = node.getparent().tag
            if node.tag == "TagChange" and parent in {"Game","Block"}:
                tag = int(node.get("tag"))
                if tag in TRACK:
                    state[int(node.get("entity"))][tag] = int(node.get("value"))
            elif node.tag in {"Player","FullEntity","ShowEntity","ChangeEntity"} and parent in {"Game","Block"}:
                eid = int(node.get("id") or node.get("entity"))
                state[eid].update(tag_values(node))
    hero = state[actor].get(GameTag.HERO_ENTITY)
    playstate = PlayState(state[actor].get(GameTag.PLAYSTATE, 0))
    place = state[hero].get(GameTag.PLAYER_LEADERBOARD_PLACE)
    checks = dict(valid_main_hero=hero is not None and hero != actor,
                  valid_hero_type=state[hero].get(GameTag.CARDTYPE) == CardType.HERO,
                  valid_hero_controller=state[hero].get(GameTag.CONTROLLER) == controller,
                  final_gameover_step=state[engine].get(GameTag.STEP) == Step.FINAL_GAMEOVER,
                  complete_game_state=state[engine].get(GameTag.STATE) == State.COMPLETE,
                  final_player_state=playstate in (PlayState.WON, PlayState.LOST, PlayState.TIED, PlayState.CONCEDED),
                  valid_final_hero_place=place in range(1,9))
    missing = [k for k,v in checks.items() if not v]
    return ("unverified" if missing else place), playstate.name, len(segments), inline_hero is not None, missing


def read_pair(task):
    g, digest, path = task
    assert hash_file(path) == digest
    place, play, seg, inline, missing = place_from_terminal_segment(path)
    production = Recorder(g, card_ids())
    etree.parse(str(path), etree.XMLParser(target=production, resolve_entities=False, load_dtd=False, no_network=True))
    return g, place, play, seg, inline, missing, production.final_place()


def main(all_train, workers):
    base = LOCAL / "firestone-dec05"
    bank = base / "banks/train.json"
    release = load(OUT.parent / "banks/release.json")
    assert release["roles"]["train"]["sha256"] == hash_file(bank)
    allowed = set(load(bank)["source_games"])
    paths = load(base / "train-paths.json")
    roles = base / "roles.json"
    assert hash_file(roles) == release["roles_sha256"]
    sources = {r["source_game"]: (r["sha256"], Path(paths[r["sha256"]])) for r in load(roles)["files"]
               if r["role"] == "train" and r["source_game"] in allowed}
    assert sources.keys() == allowed
    chosen = sorted(allowed, key=lambda g: hexhash(SALT + g))
    if not all_train:
        chosen = chosen[:12]
    result, plays, segments, comparison, missing_fields = Counter(), Counter(), Counter(), Counter(), Counter()
    packed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _, place, play, seg, inline, missing, prod_place in pool.map(read_pair, [(g, *sources[g]) for g in chosen]):
            result[str(place)] += 1
            plays[play] += 1
            segments[seg] += 1
            packed += int(inline)
            comparison[f"independent={place}, profile={prod_place}"] += 1
            missing_fields.update(missing)
    report = dict(sample_size=len(chosen), role="train", training_bank_sha256=hash_file(bank),
                  source_hash_order_salt=SALT, selected_source_set_sha256=hexhash("\n".join(sorted(chosen))+"\n"),
                  verified_terminal_recorder_placements=dict(result), recorder_terminal_playstates=dict(plays),
                  source_segments_histogram=dict(segments), final_segments_with_packed_recorder_hero=packed,
                  paired_result=dict(comparison), missing_terminal_evidence=dict(missing_fields),
                  validations=["Direct isMainPlayer Player entity and playerID",
                      "Last GameEntity opening and later sibling events only; embedded Player snapshots separated by CARDTYPE and ENTITY_ID",
                      "Recorder HERO_ENTITY pointer; target is HERO controlled by recorder playerID",
                      "Terminal game STEP FINAL_GAMEOVER, STATE COMPLETE, terminal recorder PLAYSTATE",
                      "Final PLAYER_LEADERBOARD_PLACE on matched recorder hero"], heldout_and_validation_sources_opened=0)
    profile_hash = hash_file(Path(__file__).with_name("profile_firestone_training_bank.py"))
    if all_train:
        report["profile_script_sha256"] = profile_hash
        publish(OUT / f"train-terminal-all-{profile_hash[:12]}.json", report)
    elif profile_hash == INITIAL_PROFILE_SHA256:
        publish(OUT / "train-terminal-check.json", report)
    else:
        report["profile_script_sha256"] = profile_hash
        publish(OUT / f"train-terminal-check-{profile_hash[:12]}.json", report)
    print(report)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--all-train", action="store_true")
    options.add_argument("--workers", type=int, default=3)
    args = options.parse_args()
    main(args.all_train, args.workers)
