"""Visible, deterministic two-turn recruitment assist and per-action study measurements."""
import re

import numpy as np

from bgagent import layout as L


class RecruitCatalog:
    def __init__(self, cards):
        self.cards = {int(card["cid"]) + 1: card for card in cards}
        self.growth = {}
        for key, card in self.cards.items():
            text = card["text"].lower()
            recurring = re.search(r"whenever|after |(?:start|end) of your turn|every time", text)
            buff = re.search(r"\b(?:gain|give|double|consume)\b", text)
            self.growth[key] = bool(card["kind"] == "minion" and recurring and buff
                                    and ("+" in text or "stats" in text or "double" in text)
                                    and "until next turn" not in text and "until end of turn" not in text)


def _rows(features, zone):
    return features[slice(*L.F[zone])].reshape(-1, L.MINION_F if zone == "board" else L.ITEM_F)


def _cards(cards, zone):
    return cards[slice(*L.C[zone])]


def _int(v, scale):
    return int(round(float(v) * scale))


def _minion_score(data, key, catalog, board_cards):
    atk, hp = _int(data[1], 10), _int(data[2], 10)
    # Fixed small bonuses; the visible current stats remain the main replacement signal.
    shield, reborn, venom, cleave = data[9], data[11], max(data[12], data[13]), data[17]
    tribe = set(catalog.cards[key]["races"])
    support = sum(bool(tribe.intersection(catalog.cards[other]["races"])) for other in board_cards if other)
    return (atk + hp + shield * min(8, max(2, atk)) + reborn * min(6, max(1, atk))
            + 5 * venom + .5 * min(10, atk) * cleave + 4 * catalog.growth[key] + min(2, support))


def assisted_action(f, cards, mask, model_action, catalog):
    """Only intervene in ordinary minion trades/board filling; specials follow the policy."""
    original = int(model_action)
    if not mask[original]:
        raise ValueError("Base action must satisfy the applicable mask")
    if not f[L.F["pending"][0]] or original == L.A_UPGRADE:
        return original
    shop_ids, hand_ids, board_ids = (_cards(cards, z) for z in ("shop", "hand", "board"))
    hand = _rows(f, "hand")
    shop = _rows(f, "shop")
    # Preserve the model's spell purchases, spell plays, powers, pending choices and magnetic attachments.
    may_trade = (original in (L.A_END, L.A_REFRESH, L.A_FREEZE)
                 or (L.A_BUY <= original < L.A_SELL and shop[original - L.A_BUY, 1])
                 or L.A_SELL <= original < L.A_ACTIVATE
                 or (L.A_PLAY <= original < L.A_MAGNETIZE and hand[(original - L.A_PLAY) // L.N_POS, 1])
                 or original > L.A_MOVE)
    if not may_trade:
        return original
    board = _rows(f, "board")
    n = sum(bool(k) for k in board_ids)
    hand_options = []
    for i, key in enumerate(hand_ids):
        if not (key and hand[i, 1]) or hand[i, 3] or hand[i, 6]:
            continue
        score = _minion_score(hand[i, 9:], key, catalog, board_ids)
        hand_options.append((float(score), -i))
    if n < L.N_BOARD and hand_options:
        for _, neg_index in sorted(hand_options, reverse=True):
            start = L.A_PLAY - neg_index * L.N_POS
            legal = np.flatnonzero(mask[start:start + L.N_POS])
            if len(legal):
                if start <= original < start + L.N_POS:
                    return original
                return int(start + legal[-1])
    sales = [(float(_minion_score(board[i], key, catalog, np.delete(board_ids, i))), i)
             for i, key in enumerate(board_ids) if key and mask[L.A_SELL + i]]
    weak, weakest = min(sales) if sales else (float("inf"), None)
    if n == L.N_BOARD and hand_options and max(hand_options)[0] >= weak + 4:
        return int(L.A_SELL + weakest)
    buys = []
    for i, key in enumerate(shop_ids):
        if not (key and shop[i, 1] and mask[L.A_BUY + i]) or _int(shop[i, 2], 5) > _int(f[7], 10):
            continue
        owned = sum(k == key for k in board_ids) + sum(k == key for k in hand_ids)
        score = float(_minion_score(shop[i, 9:], key, catalog, board_ids))
        third = owned >= 2 and not shop[i, 9 + 5]
        if n < L.N_BOARD or score >= weak + 4 or third:
            buys.append((score + 8 * third, -i))
    if buys:
        return int(L.A_BUY - max(buys)[1])
    if L.A_SELL <= original < L.A_ACTIVATE and mask[L.A_END]:
        return L.A_END
    return original


def visible_snapshot(f, cards, catalog):
    board = []
    for key, data in zip(_cards(cards, "board"), _rows(f, "board")):
        if key:
            board.append(dict(card=catalog.cards[key]["id"], tier=_int(data[4], 6), atk=_int(data[1], 10),
                              hp=_int(data[2], 10), golden=bool(data[5]), growth=catalog.growth[key],
                              mission_open=bool(data[-2])))
    return dict(turn=_int(f[0], 20), tier=_int(f[10], 6), health=_int(f[5], 40), armor=_int(f[6], 20),
                gold=_int(f[7], 10), upgrade_price=_int(f[11], 10), board_size=len(board),
                total_atk_hp=sum(c["atk"] + c["hp"] for c in board), board=board,
                growth_sources=[c["card"] for c in board if c["growth"]],
                hand=[catalog.cards[k]["id"] for k in _cards(cards, "hand") if k],
                shop=[catalog.cards[k]["id"] for k in _cards(cards, "shop") if k])


def needs_entity_snapshot(action):
    return (action == L.A_END or L.A_BUY <= action < L.A_ACTIVATE
            or L.A_PLAY <= action < L.A_MOVE)


def _native_minion(player, zone, position):
    if player is None:
        return None
    if zone == "board":
        return player["board"][position]
    if zone == "hand":
        position += player.get("hand_page", 0) * L.N_HAND
    return player[zone][position]["item"].get("Minion")


class RecruitTrace:
    def __init__(self, catalog, fork_turn, base_tier):
        self.catalog, self.fork_turn, self.base_tier = catalog, int(fork_turn), int(base_tier)
        self.turns = {}
        self.views = {}
        self.next_turn_entry = None
        self.first = True
        self.fork_was_override = None

    def _offers(self, row, key, zone, f, cards, mask):
        ids = _cards(cards, zone)
        start = L.A_BUY if zone == "shop" else L.A_CHOOSE
        signature = (tuple(ids), tuple(bool(v) for v in mask[start:start+len(ids)]), _int(f[10], 6))
        if signature == self.views.get(key):
            return
        self.views[key] = signature
        offers = []
        for i, index in enumerate(ids):
            if index:
                c = self.catalog.cards[index]
                offers.append(dict(card=c["id"], tier=c["tier"], minion=c["kind"] == "minion",
                                   growth=self.catalog.growth[index], buyable=bool(mask[start+i]),
                                   above_start_tier=c["tier"] > self.base_tier))
        row["shop_views"].append(dict(source="normal" if zone == "shop" else "timewarp",
                                      tier=_int(f[10], 6), cards=offers))

    def observe(self, f, cards, native_mask, action, model_action, player=None):
        t, act = _int(f[0], 20), int(action)
        if not native_mask[act]:
            raise ValueError("Trace received an illegal action")
        if t == self.fork_turn + 2:
            if self.next_turn_entry is None:
                self.next_turn_entry = visible_snapshot(f, cards, self.catalog)
            return
        if t not in (self.fork_turn, self.fork_turn + 1):
            return
        k = str(t)
        if k not in self.turns:
            self.turns[k] = dict(start=visible_snapshot(f, cards, self.catalog), end=None,
                                 end_timing="no_explicit_end", events=[], shop_views=[], assisted_changes=0)
        row = self.turns[k]
        is_fork = self.first
        if self.first:
            self.fork_was_override = act != model_action
            self.first = False
        else:
            row["assisted_changes"] += int(act != model_action)
        ordinary = bool(f[L.F["pending"][0]])
        warp = bool(f[L.F["pending"][0]+8])
        if ordinary:
            self._offers(row, (k, "normal"), "shop", f, cards, native_mask)
        if warp:
            self._offers(row, (k, "timewarp"), "choice", f, cards, native_mask)
        kind, zone, i = None, None, None
        if L.A_BUY <= act < L.A_SELL:
            kind, zone, i = "buy", "shop", act - L.A_BUY
        elif L.A_SELL <= act < L.A_ACTIVATE:
            kind, zone, i = "sell", "board", act - L.A_SELL
        elif L.A_PLAY <= act < L.A_MAGNETIZE:
            kind, zone, i = "play", "hand", (act - L.A_PLAY) // L.N_POS
        elif L.A_MAGNETIZE <= act < L.A_MOVE:
            kind, zone, i = "magnetize", "hand", (act - L.A_MAGNETIZE) // L.N_BOARD
        elif warp and L.A_CHOOSE <= act < L.A_PLAY:
            kind, zone, i = "timewarp_choice", "choice", act - L.A_CHOOSE
        elif act == L.A_UPGRADE:
            kind = "upgrade"
        if kind is not None:
            index = int(_cards(cards, zone)[i]) if zone else 0
            c = self.catalog.cards.get(index, {})
            m = _native_minion(player, zone, i) if player is not None and zone in ("board","hand","shop") else None
            if m is not None and int(m["card"]) + 1 != index:
                raise ValueError(f"Card identity mismatch at {zone}[{i}]")
            row["events"].append(dict(kind=kind, card=c.get("id"), tier=c.get("tier"),
                                      minion=c.get("kind") == "minion", growth=self.catalog.growth.get(index, False),
                                      is_fork=is_fork, helper_changed=not is_fork and act != int(model_action),
                                      eid=int(m["eid"]) if m is not None else None,
                                      retained_at_end=None, retained_at_window_end=None))
        if act == L.A_END:
            row["end"] = visible_snapshot(f, cards, self.catalog)
            row["end_timing"] = "chosen_end"
            if player is not None:
                current = {m["eid"] for m in player["board"]}
                if len(current) != len(row["end"]["board"]):
                    raise ValueError("End-of-recruit board IDs disagree with the observation")
                # Retention follows the original entity. Tripling or magnetizing can transform it.
                row["end"]["board_eids"] = [m["eid"] for m in player["board"]]
                for e in row["events"]:
                    if e["eid"] is not None and e["kind"] in ("buy","play"):
                        e["retained_at_end"] = e["eid"] in current
                if t == self.fork_turn + 1:
                    for turn_row in self.turns.values():
                        for e in turn_row["events"]:
                            if e["eid"] is not None and e["kind"] in ("buy","play"):
                                e["retained_at_window_end"] = e["eid"] in current

    def finish(self):
        return dict(turns=self.turns, next_turn_entry=self.next_turn_entry,
                    fork_was_override=bool(self.fork_was_override))
