# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""The words shown with Model 2's re-ranking.

why_up              why Model 2 moved an item up. Only names parts of the
                    situation that really pushed its score up (SHAP values).
find_threats        what is unusual about this game, e.g. a lot of enemy
                    healing. Game knowledge, NOT Model 2.
counter_tip         which of those threats an item helps against.

`values` is one candidate's inputs as {column name: value} (see features.py),
with the real hero id in "hero".

Example:
    "Moved above Plated Armor: it does well into spirit-heavy enemy builds."
"""
import numpy as np
import polars as pl

from data_retrieval.common import ASSETS_DIR
from model2.features import DAMAGE_TYPES, GROUPS, SLOTS, column_group

MAX_REASONS = 2
MIN_SHARE = 0.2  # a reason must make up at least this much of the item's lead

# "Unusual" = about the top 20% of test purchases. Counts grow during a game,
# so these are per 5 minutes: 0-5, 5-10, ..., 40+.
HIGH_HEALING = [4, 6, 9, 12, 13, 14, 15, 15, 14]  # enemy healing items
HIGH_CONTROL = [0, 1, 2, 4, 5, 6, 7, 8, 9]  # enemy slow / stun / silence items
USUAL_DAMAGE = [539, 934, 1041, 1427, 1819, 2161, 2316, 2296, 2521]  # taken in 2 minutes (median)
MIN_ENEMY_ITEMS = 3  # fewer than this is never "a lot"
HIGH_SHARE = {"gun": 0.5, "spirit": 0.8, "melee": 0.2}  # share of the damage taken

ITEM_NAMES = dict(pl.read_csv(ASSETS_DIR / "items.csv").select("item_id", "name").iter_rows())
HERO_NAMES = dict(pl.read_csv(ASSETS_DIR / "heroes.csv").select("hero_id", "name").iter_rows())


def join(names):
    """["A", "B", "C"] -> "A, B and C"."""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


# ---------- Why Model 2 moved an item ----------

def why_up(passed, lead, columns, support, values):
    """lead: how much higher the item scores than the items it passed;
    support: how much of that lead each input column is responsible for."""
    reasons = main_reasons(lead, columns, support, values)
    if not reasons:
        return f"Moved above {join(passed)}: a better buy overall, not specific to this game."
    return f"Moved above {join(passed)}: {join(reasons)}."


def main_reasons(lead, columns, support, values):
    """The parts of the situation behind at least MIN_SHARE of the lead each."""
    groups = np.array([column_group(column) for column in columns])
    totals = {group: support[groups == group].sum() for group in GROUPS if group != "item"}
    reasons = []
    for group in sorted(totals, key=totals.get, reverse=True):
        if totals[group] < MIN_SHARE * lead:
            break
        # The group's input that helped most (skipping heroes / items that aren't there)
        present = [c for c in np.flatnonzero(groups == group) if values[columns[c]] != 0]
        top = columns[max(present, key=lambda c: support[c])] if present else ""
        reason = REASONS[group](top, values)
        if reason not in reasons:
            reasons.append(reason)
    return reasons[:MAX_REASONS]


def id_in(column):
    return int(column.rpartition("_")[2])


def your_hero(top, values):
    if top == "hero":
        return f"it does well on {HERO_NAMES[values['hero']]}"
    return "it suits your current level and stats"


def your_build(top, values):
    if top.startswith("items_"):
        return f"it pairs well with your {ITEM_NAMES[id_in(top)]}"
    return "it fits the items you already have"


def recent_fight(top, values):
    kind = max(DAMAGE_TYPES, key=lambda kind: values[f"recent_{kind}_taken"])
    if top in (f"recent_{kind}_taken", f"recent_{kind}_share"):
        return f"it does well when you're taking a lot of {kind} damage"
    return "it does well after fights like your last one"


def game_state(top, values):
    if top in ("net_worth_lead", "kill_lead"):
        return f"it does well when your team is {'ahead' if values[top] > 0 else 'behind'}"
    return "it does well at this point in the game"


def enemy_items(top, values):
    slot = max(SLOTS, key=lambda slot: values[f"enemy_souls_{slot}"])
    if top == f"enemy_souls_{slot}":
        return f"it does well into {slot}-heavy enemy builds"
    return "it does well against what the enemies have bought"


def enemy_heroes(top, values):
    return f"it does well against {HERO_NAMES[id_in(top)]}"


def ally_team(top, values):
    if top.startswith("ally_hero_ids_"):
        return f"it does well with {HERO_NAMES[id_in(top)]} on your team"
    return "it fits what your team has bought"


REASONS = {"your_hero": your_hero, "your_build": your_build, "recent_fight": recent_fight,
           "game_state": game_state, "enemy_threat": enemy_items, "enemy_counters": enemy_items,
           "enemy_heroes": enemy_heroes, "ally_team": ally_team}


# ---------- Threats and tips (game knowledge) ----------

def find_threats(values):
    """What is unusual about this game, as {item tag that helps: sentence}."""
    stage = min(int(values["game_minutes"] // 5), len(HIGH_HEALING) - 1)
    healing, control = values["enemy_healing_lifesteal"], values["enemy_crowd_control"]
    threats = {}
    if sum(values[f"recent_{kind}_taken"] for kind in DAMAGE_TYPES) >= USUAL_DAMAGE[stage]:
        for kind in DAMAGE_TYPES:
            share = values[f"recent_{kind}_share"]
            if share >= HIGH_SHARE[kind]:
                tag = "bullet_resist" if kind == "gun" else f"{kind}_resist"
                threats[tag] = (f"You're taking more {kind} damage than usual "
                                f"({share:.0%} of your last 2 minutes).")
    if healing >= MIN_ENEMY_ITEMS and healing > HIGH_HEALING[stage]:
        threats["anti_heal"] = f"The enemies have a lot of healing ({healing:.0f} items)."
    if control >= MIN_ENEMY_ITEMS and control > HIGH_CONTROL[stage]:
        threats["cleanse"] = (f"The enemies have a lot of slows, stuns and silences "
                              f"({control:.0f} items).")
    return threats


TIPS = {"bullet_resist": "protects against their gun damage",
        "spirit_resist": "protects against their spirit damage",
        "melee_resist": "protects against their melee damage",
        "anti_heal": "cuts their healing",
        "cleanse": "helps against their slows, stuns or silences"}


def counter_tip(threats, values):
    """What the item does about this game's threats, or ""."""
    helps = [TIPS[tag] for tag in threats if values[f"item_{tag}"]]
    return f"{join(helps)}." if helps else ""
