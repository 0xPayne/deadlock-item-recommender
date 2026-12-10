# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Warn about what is unusual in this game, like a lot of enemy healing, and
point out the items that help. These are our own rules, not Model 2.

Example:
    threats = find_threats(values)  # {"anti_heal": "They have a lot of healing (14 items)."}
"""

# "Unusual" = about the top 20% of games. Item counts grow during a game, so
# there is one number per 5 minutes: 0-5, 5-10, ..., 40+.
HIGH_HEALING = [4, 6, 9, 12, 13, 14, 15, 15, 14]  # enemy healing items
HIGH_CONTROL = [0, 1, 2, 4, 5, 6, 7, 8, 9]  # enemy slow / stun / silence items
MIN_ENEMY_ITEMS = 3  # fewer than this is never "a lot"
USUAL_DAMAGE = [539, 934, 1041, 1427, 1819, 2161, 2316, 2296, 2521]  # taken in 2 minutes

# (damage type, high share of the damage taken, item tag that helps)
DAMAGE = [("gun", 0.5, "bullet_resist"), ("spirit", 0.8, "spirit_resist"),
          ("melee", 0.2, "melee_resist")]

TIPS = {"bullet_resist": "protects you from their gun damage",
        "spirit_resist": "protects you from their spirit damage",
        "melee_resist": "protects you from their melee",
        "anti_heal": "cuts their healing",
        "cleanse": "helps you shake off their slows and stuns"}


def find_threats(values):
    """{item tag that helps: warning}. values: one item's inputs (see moves.py).

    Example: {"anti_heal": "They have a lot of healing (14 items)."}"""
    stage = min(int(values["game_minutes"] // 5), 8)
    healing, control = values["enemy_healing_lifesteal"], values["enemy_crowd_control"]
    threats = {}
    if sum(values[f"recent_{kind}_taken"] for kind, _, _ in DAMAGE) >= USUAL_DAMAGE[stage]:
        for kind, high_share, tag in DAMAGE:
            share = values[f"recent_{kind}_share"]
            if share >= high_share:
                threats[tag] = f"You're taking more {kind} damage than usual ({share:.0%} of it)."
    if healing >= MIN_ENEMY_ITEMS and healing > HIGH_HEALING[stage]:
        threats["anti_heal"] = f"They have a lot of healing ({healing:.0f} items)."
    if control >= MIN_ENEMY_ITEMS and control > HIGH_CONTROL[stage]:
        threats["cleanse"] = f"They have a lot of slows and stuns ({control:.0f} items)."
    return threats


def counter_tip(threats, values):
    """What an item does against this game's threats, or ""."""
    helps = [TIPS[tag] for tag in threats if values[f"item_{tag}"]]
    return f"{' and '.join(helps)}." if helps else ""
