"""Bridge explicit recorder evidence to 37.2 action families and resolve actions on native states."""
from dataclasses import dataclass


LAYOUT = dict(A_END=0, A_REFRESH=1, A_FREEZE=2, A_UPGRADE=3, A_CANCEL=7, A_BUY=8,
              A_SELL=16, A_ACTIVATE=23, A_CHOOSE=30, A_PLAY=46, A_MAGNETIZE=126, A_MOVE=196,
              N_SHOP=8, N_BOARD=7, N_HAND=10, N_CHOICE=16, N_POS=8)
N_ACTIONS = 245
SCALARS = {"upgrade": 3, "refresh": 1, "freeze": 2, "end": 0}


def verify_layout(engine):
    layout = dict(engine.layout())
    if engine.N_ACTIONS != N_ACTIONS or any(layout.get(k) != v for k, v in LAYOUT.items()):
        raise ValueError("Native action layout differs from 37.2")


@dataclass(frozen=True)
class NativeChoice:
    actions: tuple
    status: str

    def unique(self):
        if len(self.actions) != 1:
            raise ValueError(f"Expected one supported legal native action: {self}")
        return self.actions[0]


def resolve_native(family, player, mask, *, entity=None, position=None, target_entity=None):
    """Return only legal choices in this concrete engine state.

    Entity arguments belong to this native game: Buy uses ShopSlot.sid, Sell board.eid,
    Play/Magnetize hand.hid, and Target the native selected entity. A card name or a recorder
    entity ID cannot identify a native instance. Positions are zero-based. Returning multiple
    play positions preserves ambiguity where the intended placement was not supplied.
    """
    if len(mask) != N_ACTIONS:
        raise ValueError("Expected the complete native 245-entry mask")
    if family in SCALARS:
        candidates = [SCALARS[family]]
    elif family == "buy":
        candidates = [8+i for i, slot in enumerate(player["shop"][:8]) if slot["sid"] == entity]
    elif family == "sell":
        candidates = [16+i for i, minion in enumerate(player["board"][:7]) if minion["eid"] == entity]
    elif family in ("play", "magnetize"):
        page = player.get("hand_page", 0) * 10
        cards = [(i, held["item"]) for i, held in enumerate(player["hand"][page:page+10])
                 if held["hid"] == entity]
        candidates = []
        for i, item in cards:
            if family == "magnetize":
                candidates.extend(126+7*i+j for j, m in enumerate(player["board"][:7])
                                  if m["eid"] == target_entity)
            else:
                slots = range(8) if position is None else (position,)
                candidates.extend(46+8*i+j for j in slots if type(j) is int and 0 <= j < 8
                                  and ("Minion" in item or j == 0))
    elif family == "target":
        pending = player["pending"][-1] if player["pending"] else {}
        options = pending.get("Target", {}).get("options", [])
        candidates = [30+i for i, target in enumerate(options[:16]) if target == target_entity]
    else:
        raise ValueError(f"Unsupported native action family {family}")
    if not candidates:
        return NativeChoice((), "entity_or_position_unavailable")
    legal = tuple(i for i in candidates if mask[i])
    if not legal:
        return NativeChoice((), "masked")
    return NativeChoice(legal, "unique" if len(legal) == 1 else "placement_ambiguous")


def dense_position(items, entity, capacity):
    """Identify the one-based client zone position using only the pre-action snapshot."""
    ordered = [x.get("position") for x in items]
    if (len(items) > capacity or any(type(x) is not int for x in ordered)
            or sorted(ordered) != list(range(1, len(items)+1))):
        return None
    matched = [x["position"]-1 for x in items if x["entity"] == entity]
    return matched[0] if len(matched) == 1 else None
