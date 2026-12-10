# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""The reasons shown with Model 2's re-ranking, in a player's words.

REASONS lists things a player might say, e.g. "You're building gun, and this
adds to it". Each one has the inputs it is about and a check that it is true
in this game and fits the item. SHAP values decide which of them really
pushed the item up. If none did, the item doesn't move (see rerank.py). Your
hero is left out on purpose: Model 1 already knows it, and "strong on Haze"
says nothing about this game.

find_threats and counter_tip are game knowledge, NOT Model 2: what is unusual
about this game, and which items help against it.

`values` is one candidate's inputs as {column name: value} (see features.py).

Example:
    best_reason(support, values)  ->  (0.08, "You're building gun, and this adds to it.")
"""
import polars as pl

from data_retrieval.common import ASSETS_DIR
from model2.features import DAMAGE_TYPES, TAGS

MIN_SUPPORT = 0.03  # a reason must add at least this much to the item's lead

# "Unusual" = about the top 20% of test purchases. Counts grow during a game,
# so these are per 5 minutes: 0-5, 5-10, ..., 40+.
HIGH_HEALING = [4, 6, 9, 12, 13, 14, 15, 15, 14]  # enemy healing items
HIGH_CONTROL = [0, 1, 2, 4, 5, 6, 7, 8, 9]  # enemy slow / stun / silence items
USUAL_DAMAGE = [539, 934, 1041, 1427, 1819, 2161, 2316, 2296, 2521]  # taken in 2 minutes (median)
MIN_ENEMY_ITEMS = 3  # fewer than this is never "a lot"
HIGH_SHARE = {"gun": 0.5, "spirit": 0.8, "melee": 0.2}  # share of the damage taken
RESISTS = {"gun": "bullet_resist", "spirit": "spirit_resist", "melee": "melee_resist"}

MIN_BUILD = 1600  # souls in gun / spirit items before it's "your build"
BIG_LEAD = 5000  # team souls ahead / behind
LANE_ENDS, LATE_STARTS = 10, 25  # minutes
MISSING = {"bullet_resist": "bullet resist", "spirit_resist": "spirit resist",
           "healing_lifesteal": "healing", "anti_heal": "anti-heal",
           "gun_damage": "gun damage", "spirit_damage": "spirit damage"}

ITEM_NAMES = dict(pl.read_csv(ASSETS_DIR / "items.csv").select("item_id", "name").iter_rows())
ITEM_TAGS = {row["item_id"]: {tag for tag in TAGS if row[tag]}
             for row in pl.read_csv(ASSETS_DIR / "item_tags.csv").iter_rows(named=True)}


def stage_of(values):
    return min(int(values["game_minutes"] // 5), len(HIGH_HEALING) - 1)


def has(values, *tags):
    """Does the candidate item have any of these tags?"""
    return any(values[f"item_{tag}"] for tag in tags)


# ---------- Why Model 2 moved an item ----------
# Each function returns the sentence, or None if it isn't true here

def mostly_taking(kind):
    def reason(values):
        if values[f"recent_{kind}_share"] >= 0.5 and has(values, RESISTS[kind]):
            return f"You're mostly taking {kind} damage, and this protects you from it."
    return reason


def enemies_building(slot, kind):
    def reason(values):
        other = "spirit" if slot == "weapon" else "weapon"
        if values[f"enemy_souls_{slot}"] > values[f"enemy_souls_{other}"] and has(values, RESISTS[kind]):
            return f"They're building more {kind}, and this protects you from it."
    return reason


def enemy_healing(values):
    if values["enemy_healing_lifesteal"] >= MIN_ENEMY_ITEMS and has(values, "anti_heal"):
        return "They have healing, and this cuts it."


def enemy_control(values):
    if values["enemy_crowd_control"] >= MIN_ENEMY_ITEMS and has(values, "cleanse"):
        return "They have slows and stuns, and this helps you shake them off."


def enemy_resists(values):
    if (values["enemy_bullet_resist"] + values["enemy_spirit_resist"] >= MIN_ENEMY_ITEMS
            and has(values, "resist_shred")):
        return "They're buying resists, and this cuts through them."


def low_health(values):
    if values["health_share"] <= 0.5 and has(values, "health_shield", "healing_lifesteal"):
        return "You're low on health, and this keeps you alive."


def dying(values):
    defensive = ["health_shield", "bullet_resist", "spirit_resist", "healing_lifesteal"]
    if values["deaths"] >= 4 and has(values, *defensive):
        return "You keep dying, and this helps you survive."


def building(slot, word, *tags):
    def reason(values):
        other = "spirit" if slot == "weapon" else "weapon"
        souls = values[f"my_souls_{slot}"]
        if souls >= MIN_BUILD and souls > values[f"my_souls_{other}"] and has(values, *tags):
            return f"You're building {word}, and this adds to it."
    return reason


def missing(tag):
    def reason(values):
        if values[f"my_{tag}"] == 0 and has(values, tag):
            return f"You don't have any {MISSING[tag]} yet."
    return reason


def timing(values):
    if values["game_minutes"] < LANE_ENDS:
        return "It's strongest in lane, so get it now."
    if values["game_minutes"] >= LATE_STARTS:
        return "It's strong this late in the game."
    return "It's strong at this point in the game."


def team_lead(values):
    if values["net_worth_lead"] <= -BIG_LEAD:
        return "Your team is behind, and this helps you fight back."
    if values["net_worth_lead"] >= BIG_LEAD:
        return "Your team is ahead, and this helps you press the lead."


def recent(kind):
    return [f"recent_{kind}_taken", f"recent_{kind}_share"]


BUILD = "your_build"  # every input about your own items, added up

# (the inputs it is about, the sentence)
REASONS = [
    *((recent(kind), mostly_taking(kind)) for kind in DAMAGE_TYPES),
    (["enemy_souls_weapon"], enemies_building("weapon", "gun")),
    (["enemy_souls_spirit"], enemies_building("spirit", "spirit")),
    (["enemy_healing_lifesteal"], enemy_healing),
    (["enemy_crowd_control"], enemy_control),
    (["enemy_bullet_resist", "enemy_spirit_resist"], enemy_resists),
    (["health_share"], low_health),
    (["deaths"], dying),
    (BUILD, building("weapon", "gun", "gun_damage", "fire_rate_ammo")),
    (BUILD, building("spirit", "spirit", "spirit_damage", "cooldown_duration")),
    *(([f"my_{tag}"], missing(tag)) for tag in MISSING),
    (["game_minutes", "log_net_worth"], timing),
    (["net_worth_lead"], team_lead),
]


def combo_reasons(support, values):
    """One per owned item that shares a tag with the candidate."""
    tags = {tag for tag in TAGS if values[f"item_{tag}"]}
    for column, value in values.items():
        if column.startswith("items_") and value:
            owned = int(column.rpartition("_")[2])
            if tags & ITEM_TAGS[owned]:
                yield support[column], f"It goes well with your {ITEM_NAMES[owned]}."


def best_reason(support, values):
    """The true sentence that pushed the item up the most, as (how much,
    sentence), or None. support: {column: its share of the item's lead}."""
    build = sum(amount for column, amount in support.items()
                if column.startswith(("items_", "my_")))
    found = [(build if columns == BUILD else sum(support[column] for column in columns),
              sentence(values)) for columns, sentence in REASONS]
    found += combo_reasons(support, values)
    found = [(amount, text) for amount, text in found if text and amount >= MIN_SUPPORT]
    return max(found, default=None)


# ---------- Threats and tips (game knowledge) ----------

def find_threats(values):
    """What is unusual about this game, as {item tag that helps: sentence}."""
    stage = stage_of(values)
    healing, control = values["enemy_healing_lifesteal"], values["enemy_crowd_control"]
    threats = {}
    if sum(values[f"recent_{kind}_taken"] for kind in DAMAGE_TYPES) >= USUAL_DAMAGE[stage]:
        for kind in DAMAGE_TYPES:
            share = values[f"recent_{kind}_share"]
            if share >= HIGH_SHARE[kind]:
                threats[RESISTS[kind]] = (f"You're taking more {kind} damage than usual "
                                           f"({share:.0%} of it).")
    if healing >= MIN_ENEMY_ITEMS and healing > HIGH_HEALING[stage]:
        threats["anti_heal"] = f"They have a lot of healing ({healing:.0f} items)."
    if control >= MIN_ENEMY_ITEMS and control > HIGH_CONTROL[stage]:
        threats["cleanse"] = f"They have a lot of slows and stuns ({control:.0f} items)."
    return threats


TIPS = {"bullet_resist": "protects you from their gun damage",
        "spirit_resist": "protects you from their spirit damage",
        "melee_resist": "protects you from their melee",
        "anti_heal": "cuts their healing",
        "cleanse": "helps you shake off their slows and stuns"}


def counter_tip(threats, values):
    """What the item does about this game's threats, or ""."""
    helps = [TIPS[tag] for tag in threats if values[f"item_{tag}"]]
    return f"{' and '.join(helps)}." if helps else ""
