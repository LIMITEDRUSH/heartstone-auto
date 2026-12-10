"""Frozen 37.2 curriculum configurations shared by the trainer and CPU evaluation."""

STAGE1_HEROES = (
    "BG20_HERO_301", "BG21_HERO_000", "BG22_HERO_000", "BG22_HERO_305",
    "TB_BaconShop_HERO_01", "TB_BaconShop_HERO_11", "TB_BaconShop_HERO_12",
    "TB_BaconShop_HERO_14", "TB_BaconShop_HERO_22", "TB_BaconShop_HERO_34",
    "TB_BaconShop_HERO_35", "TB_BaconShop_HERO_36", "TB_BaconShop_HERO_38",
    "TB_BaconShop_HERO_39", "TB_BaconShop_HERO_52", "TB_BaconShop_HERO_60",
)


def simple_rules():
    """Three fixed tribes, ordinary recruitment and no seasonal visits or scheduled offers."""
    inactive_turn = (1 << 32) - 1
    return {
        "turn_action_caps": [50],
        "experimental_mode": False,
        "timewarp_enabled": False,
        "lesser_trinket_turn": inactive_turn,
        "greater_trinket_turn": inactive_turn,
        "dark_gift_unlock_turn": inactive_turn,
        "lobby_races": 3,
        "lobby_types": ["BEAST", "MECHANICAL", "MURLOC"],
        "aberration_forced": False,
        "hero_pool": list(STAGE1_HEROES),
        # Unmasked Identity can provide a hero power outside the fixed hero pool.
        "excluded_cards": ["EBG_Spell_037"],
    }


def full_rules():
    """Explicit Timewarp is required when overriding only part of the native default."""
    return {"turn_action_caps": [50], "timewarp_enabled": True}
