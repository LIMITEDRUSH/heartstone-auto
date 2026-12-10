"""Extract locally licensed 258741 Firestone opponent setups without retaining player data."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import tempfile

from hearthstone.enums import BlockType, CardType, GameTag as T, Step, Zone
from lxml import etree

from read_netease_hsar import KEYWORDS, minion


HOME_DATA = Path.home() / ".local/share/heartstone-37.2"
MODES = {23: "solo", 24: "friendly_solo"}
FIELDS = {int(t) for t in (T.ZONE, T.CONTROLLER, T.CARDTYPE, T.ATK, T.HEALTH, T.DAMAGE,
                           T.ZONE_POSITION, T.PREMIUM, T.WINDFURY, T.PLAYER_TECH_LEVEL,
                           T.STEP, T.TURN, *KEYWORDS)} | {4983}
ENTITIES = {"FullEntity", "ShowEntity", "ChangeEntity", "GameEntity"}
SAFE_CHILDREN = {"Block", "TagChange", "HideEntity", "FullEntity", "ShowEntity", "ChangeEntity"}
NUMBER = re.compile(r"-?[0-9]{1,20}\Z")


def number(value):
    if value is None or not NUMBER.fullmatch(value):
        raise ValueError("unexpected_noninteger_field")
    return int(value)


@lru_cache(maxsize=1)
def public_cards():
    rows = json.loads((HOME_DATA / "inputs/258741-en.json").read_bytes())
    return {r["id"]: r["type"] for r in rows if r.get("type") in {"HERO", "MINION"}}


def visible(unit):
    return tuple(unit[k] for k in ("card", "atk", "hp", "golden")) + (tuple(unit["keywords"]),)


def entity_id(value):
    result = number(value)
    if not 0 < result < (1 << 31):
        raise ValueError("unexpected_entity_id")
    return result


class Round:
    def __init__(self, turn):
        self.turn = turn
        self.early = {}
        self.early_heroes = {}
        self.play = {}
        self.heroes = {}
        self.block = None
        self.template = []
        self.trigger = self.main_start = self.attack = self.close = None
        self.board = None
        self.reason = None
        self.diagnostic = None

    def phase(self, value, index):
        if value == Step.MAIN_START_TRIGGERS and self.trigger is None:
            self.trigger = index
            for card, state in self.early.values():
                try:
                    self.template.append(visible(minion(card, state)) if state.get(T.ZONE) == Zone.SETASIDE else None)
                except ValueError:
                    self.template.append(None)
        elif value == Step.MAIN_START and self.main_start is None:
            self.main_start = index

    def create(self, eid, card, tags, own, opp, block):
        ctrl, zone, kind = (tags.get(k) for k in (T.CONTROLLER, T.ZONE, T.CARDTYPE))
        if ctrl == own and zone == Zone.SETASIDE and self.trigger is None:
            if kind == CardType.MINION:
                self.early[eid] = [card, tags]
            elif kind == CardType.HERO:
                self.early_heroes[eid] = [card, tags]
        if (ctrl != opp or zone != Zone.PLAY or self.close or self.attack or self.main_start
                or kind not in (CardType.MINION, CardType.HERO)):
            return
        if self.block is None:
            self.block = block
        if kind == CardType.HERO:
            self.heroes[eid] = [card, tags]
        else:
            self.play[eid] = [card, tags]

    def update(self, eid, card, tags):
        groups = []
        if self.trigger is None:
            groups.extend((self.early, self.early_heroes))
        if self.close is None:
            groups.extend((self.play, self.heroes))
        for group in groups:
            if eid in group:
                if card:
                    group[eid][0] = card
                group[eid][1].update(tags)

    def finish_block(self, index):
        if not self.heroes:
            self.play.clear()
            self.block = None
            return
        self.close = index
        if len(self.heroes) != 1:
            self.reason = "ambiguous_opposing_hero"
            return
        hero, _ = next(iter(self.heroes.values()))
        try:
            if any(tags.get(T.ZONE) != Zone.PLAY for _, tags in [*self.play.values(), *self.heroes.values()]):
                raise ValueError("zone_changed_during_setup")
            units = sorted((minion(*v) for v in self.play.values()), key=lambda m: m["position"])
        except ValueError as exc:
            self.reason = str(exc)
            return
        if not units or len(units) > 7 or [m["position"] for m in units] != list(range(1, len(units) + 1)):
            self.reason = "empty_or_unverified_board_positions"
            return
        known = public_cards()
        if known.get(hero) != "HERO" or any(known.get(m["card"]) != "MINION" for m in units):
            self.reason = "card_not_in_release_public_allowlist"
            return
        self.board = dict(turn=self.turn, hero=hero, minions=units)

    def result(self):
        if not self.board:
            return None, self.reason or "no_complete_opposing_setup"
        tiers = {state.get(T.PLAYER_TECH_LEVEL) for card, state in self.early_heroes.values()
                 if card == self.board["hero"]}
        if len(tiers) != 1 or next(iter(tiers)) not in range(1, 7):
            return None, "missing_or_ambiguous_pretrigger_tier"
        if self.trigger is None or self.main_start is None or self.close >= self.main_start:
            return None, "unverified_phase_boundaries"
        if self.attack is not None and self.attack <= self.close:
            return None, "setup_at_or_after_attack"
        proof = dict(main_start_triggers=self.trigger, opposing_play_block_end=self.close,
                     main_start=self.main_start, first_attack=self.attack)
        if self.close < self.trigger:
            method = "opposing_play_block_closed_before_main_start_triggers"
        else:
            observed = [visible(m) for m in self.board["minions"]]
            n = len(observed)
            hits = sum(self.template[i:i+n] == observed for i in range(len(self.template)))
            if hits != 1:
                # Keep exact, unique identity/Golden alignments for offline diagnosis only.
                # Positions are read from the PLAY copy, not the SETASIDE entities.
                keys = [(v[0], v[3]) if v else None for v in self.template]
                target = [(v[0], v[3]) for v in observed]
                alignments = [i for i in range(len(keys)) if keys[i:i+n] == target]
                if len(alignments) == 1 and hits == 0:
                    start = alignments[0]
                    earlier = [dict(card=c, atk=a, hp=h, golden=g, keywords=kw)
                               for c, a, h, g, kw in self.template[start:start+n]]
                    self.diagnostic = dict(turn=self.turn, hero=self.board["hero"], tier=next(iter(tiers)),
                                           pretrigger_setaside=earlier, opposing_play=self.board["minions"],
                                           phase_proof=proof, reason="same_ordered_ids_golden_different_visible_fields")
                return None, "no_unique_pretrigger_setaside_match"
            method = "unique_ordered_pretrigger_setaside_match_to_opposing_play"
        return dict(self.board, tier=next(iter(tiers)), timing="end_of_first_visible_combat_setup_block",
                    phase_proof=dict(method=method, **proof)), None


class Decoder:
    """lxml SAX target. Only direct game events, block contents and numeric tags have meaning."""
    def __init__(self):
        self.nodes = []
        self.blocks = []
        self.event = 0
        self.game = None
        self.players = set()
        self.game_entity = None
        self.raw_turn = None
        self.round = None
        self.rounds = defaultdict(list)
        self.diagnostics = defaultdict(list)
        self.entity = None
        self.segments = 0

    def doctype(self, *args):
        raise ValueError("DTD_forbidden")

    def data(self, unused):
        pass

    def finish_round(self):
        if self.round:
            self.rounds[self.round.turn].append(self.round.result())
            if self.round.diagnostic:
                self.diagnostics[self.round.turn].append(self.round.diagnostic)
            self.round = None

    def start(self, kind, attrs):
        parent = self.nodes[-1] if self.nodes else None
        if not self.nodes:
            allowed = kind == "HSReplay"
        elif parent == "HSReplay":
            allowed = kind == "Game"
        elif parent in ("Game", "Block"):
            allowed = kind in SAFE_CHILDREN or (parent == "Game" and kind in ("Player", "GameEntity"))
        else:
            allowed = parent in ENTITIES and kind == "Tag"
        self.nodes.append(kind if allowed else "")
        if not allowed:
            return
        self.event += 1
        if kind == "Game":
            build, mode, scenario = (number(attrs.get(k)) for k in ("buildNumber", "gameType", "scenarioID"))
            seed = number(attrs.get("gameSeed"))
            if build != 258741 or mode not in MODES or scenario != 3459 or seed in (0, -1):
                raise ValueError("ineligible_build_mode_scenario_or_seed")
            game = ("fs-" + hashlib.sha256(f"heartstone/firestone/{build}/{seed}".encode()).hexdigest()[:24], mode)
            if self.game and self.game != game:
                raise ValueError("multiple_distinct_games_in_one_document")
            self.game = game
        elif kind == "GameEntity":
            self.finish_round()
            new_id = entity_id(attrs.get("id"))
            # Firestone preserves the game header and often omits both Player records on
            # reconnect. Keep the verified pair only under the same game and GameEntity.
            if self.game_entity != new_id:
                self.players.clear()
            self.raw_turn = None
            self.game_entity = new_id
            self.segments += 1
            self.entity = [self.game_entity, "", {}]
        elif kind == "Player":
            player = number(attrs.get("playerID"))
            if not 1 <= player <= 16:
                raise ValueError("unexpected_player_controller")
            self.players.add(player)
        elif kind == "Block":
            self.blocks.append(self.event)
            if self.round and number(attrs.get("type")) == BlockType.ATTACK and not self.round.attack:
                self.round.attack = self.event
        elif kind in ENTITIES:
            eid = entity_id(attrs.get("id") or attrs.get("entity"))
            card = attrs.get("cardID", "")
            self.entity = [eid, card if card in public_cards() else "", {}]
        elif kind in ("Tag", "TagChange"):
            tag = number(attrs.get("tag"))
            if tag in FIELDS:
                value = number(attrs.get("value"))
                if kind == "Tag":
                    self.entity[2][tag] = value
                else:
                    self.tag_change(entity_id(attrs.get("entity")), tag, value)
        elif kind == "HideEntity" and self.round:
            self.round.update(entity_id(attrs.get("entity")), "", {T.ZONE: number(attrs.get("zone"))})

    def tag_change(self, eid, tag, value):
        if eid == self.game_entity and tag == T.TURN and value != self.raw_turn:
            self.finish_round()
            self.raw_turn = value
            if value > 0 and value % 2 == 0:
                self.round = Round(value // 2)
        elif self.round and eid == self.game_entity and tag == T.STEP:
            self.round.phase(value, self.event)
        elif self.round:
            self.round.update(eid, "", {tag: value})

    def end(self, unused):
        kind = self.nodes.pop()
        if not kind:
            return
        self.event += 1
        if kind in ENTITIES:
            eid, card, tags = self.entity
            if kind == "GameEntity":
                # A reconnect may open midcombat. Only a subsequent observed turn transition qualifies.
                self.raw_turn = tags.get(T.TURN)
            elif self.round:
                if kind == "FullEntity" and self.blocks:
                    if len(self.players) != 2 or max(self.players) != min(self.players) + 8:
                        raise ValueError("unverified_solo_controller_pair")
                    self.round.create(eid, card, tags, min(self.players), max(self.players), self.blocks[-1])
                elif kind in ("ChangeEntity", "ShowEntity"):
                    self.round.update(eid, card, tags)
            self.entity = None
        elif kind == "Block":
            block = self.blocks.pop()
            if self.round and self.round.block == block and self.round.close is None:
                self.round.finish_block(self.event)
        elif kind == "Game":
            self.finish_round()

    def close(self):
        return None

    def result(self):
        if not self.game or not self.segments:
            raise ValueError("no_game")
        source, mode = self.game
        rows, diagnostic_rows, rejected = [], [], {}
        for turn, candidates in sorted(self.rounds.items()):
            good = [r for r, _ in candidates if r]
            contents = {json.dumps([r["hero"], r["tier"], r["minions"]], sort_keys=True) for r in good}
            if len(contents) > 1 or len(candidates) > 1 and len(good) != len(candidates):
                rejected[turn] = "conflicting_or_incomplete_repeat"
            elif good:
                rows.append(dict(good[0], source_game=source))
            else:
                rejected[turn] = sorted({reason for _, reason in candidates})[0]
                if len(candidates) == 1 and self.diagnostics[turn]:
                    diagnostic_rows.append(dict(self.diagnostics[turn][0], source_game=source))
        return dict(source_game=source, build=258741, scenario=3459, mode=MODES[mode],
                    game_type=mode, segments=self.segments, rows=rows, diagnostic_rows=diagnostic_rows,
                    repeated_combat_turns={t: len(v) for t, v in self.rounds.items() if len(v) > 1},
                    rejections=rejected)


def read_game(path):
    decoder = Decoder()
    parser = etree.XMLParser(target=decoder, resolve_entities=False, load_dtd=False, no_network=True,
                             dtd_validation=False, attribute_defaults=False, huge_tree=False, recover=False)
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(262144), b""):
            sha.update(part)
            parser.feed(part)
    parser.close()
    return dict(decoder.result(), payload_sha256=sha.hexdigest())


def manifest(games_path):
    groups = defaultdict(list)
    with games_path.open("rb") as stream:
        for line in stream:
            game = json.loads(line)
            groups[game["mode"]].append(game)
    counts = {}
    for mode, games in groups.items():
        rows = [r for g in games for r in g["rows"]]
        counts[mode] = dict(
            sources=len(games), eligible=len(rows),
            turns=dict(sorted(Counter(r["turn"] for r in rows).items())),
            phase_methods=dict(Counter(r["phase_proof"]["method"] for r in rows)),
            diagnostics_only=sum(len(g["diagnostic_rows"]) for g in games),
            rejections=dict(Counter(v for g in games for v in g["rejections"].values())),
            multiple_game_entity_sections=sum(g["segments"] > 1 for g in games),
            repeated_observed_combat_turns=sum(len(g["repeated_combat_turns"]) for g in games))
    with games_path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(build=258741, scenario=3459, source="locally licensed Firestone XML", sha256=sha,
                mode_counts=counts, source_key="namespaced build and gameSeed hash; unequal nonzero seeds required",
                phase_indices="ordered start/end callbacks for allowlisted XML elements; not XML source lines",
                diagnostics="only unique ordered card/Golden identity alignment with different visible fields",
                limitations=["winner-selected recording perspective", "hotfix state and opponent rating unverified",
                             "hidden counters, enchantments and hands not reconstructed",
                             "rounds missing from a reconnect dump can remain unobserved"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=HOME_DATA / "firestone-intake/games.jsonl")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    paths = sorted(args.folder.glob("*.xml"))
    if args.limit is not None:
        paths = paths[:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    modes, reasons, seen = Counter(), Counter(), set()
    boards = 0
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        target = Path(directory) / "games.jsonl"
        with target.open("wb") as stream:
            for path in paths:
                game = read_game(path)
                if game["source_game"] in seen:
                    raise ValueError("Duplicate source game across documents; adjudicate before release")
                seen.add(game["source_game"])
                modes[game["mode"]] += 1
                boards += len(game["rows"])
                reasons.update(game["rejections"].values())
                stream.write(json.dumps(game, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        if args.out.exists() and args.out.read_bytes() != target.read_bytes():
            raise ValueError("Output already exists with different contents")
        if not args.out.exists():
            target.rename(args.out)
        if args.manifest:
            payload = (json.dumps(manifest(args.out), indent=2, allow_nan=False) + "\n").encode()
            if args.manifest.exists() and args.manifest.read_bytes() != payload:
                raise ValueError("Existing manifest differs")
            if not args.manifest.exists():
                args.manifest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=args.manifest.parent, delete=False) as stream:
                    stream.write(payload)
                Path(stream.name).rename(args.manifest)
    print(json.dumps(dict(games=len(paths), boards=boards, modes=modes, rejected=reasons)))


if __name__ == "__main__":
    main()
