# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Model 2's inputs for a purchase (or a website situation + candidate item):

    item          the candidate item: its id, slot, tier, cost, active, 14 tags
    your_hero     your hero and your own numbers (souls, level, K/D/A, ...)
    your_build    the items you own (156 flags), their souls per slot and tags
    recent_fight  damage taken (by type) and dealt in the last 2 minutes, the
                  share of each damage type, health, alive
    game_state    minute, net worth and kill leads, objectives standing
    enemy_threat  enemy souls per slot and their damage-type tag counts
    enemy_counters enemy defensive / sustain tag counts (resists, healing, ...)
    enemy_heroes  the 6 enemy heroes
    ally_team     ally heroes, their souls per slot and tag counts

Every column belongs to one group: the baseline model uses every group except
"item", and explanations add up SHAP values per group.

Example:
    inputs = to_inputs(purchases, lookups)  # sparse, columns = column_names(lookups)
"""
from functools import cache

import numpy as np
import polars as pl
from scipy import sparse

from data_retrieval.common import ASSETS_DIR
from model1.features import FLAG_COLUMNS, NUMBER_COLUMNS, encode, raw_numbers

TAGS = ["gun_damage", "spirit_damage", "fire_rate_ammo", "bullet_resist", "spirit_resist",
        "melee_resist", "health_shield", "healing_lifesteal", "anti_heal", "crowd_control",
        "cleanse", "resist_shred", "mobility", "cooldown_duration"]
THREAT_TAGS = ["gun_damage", "spirit_damage", "fire_rate_ammo", "crowd_control", "resist_shred"]
SLOTS = ["weapon", "vitality", "spirit"]
DAMAGE_TYPES = ["gun", "spirit", "melee"]
RECENT_COLUMNS = ["recent_gun_taken", "recent_spirit_taken", "recent_melee_taken",
                  "recent_damage_dealt"]
SHARE_COLUMNS = [f"recent_{kind}_share" for kind in DAMAGE_TYPES]
GAME_STATE = ["game_minutes", "net_worth_lead", "kill_lead",
              "team_objectives_alive", "enemy_objectives_alive"]
RECENT_FIGHT_NUMBERS = ["health_share", "alive"]
GROUPS = ["item", "your_hero", "your_build", "recent_fight", "game_state",
          "enemy_threat", "enemy_counters", "enemy_heroes", "ally_team"]


@cache
def item_table(item_ids):
    """Per item (in lookups order): slot flags, tier, cost, active and tags."""
    tags = pl.read_csv(ASSETS_DIR / "item_tags.csv")
    rows = {row["item_id"]: row for row in tags.iter_rows(named=True)}
    table = np.zeros((len(item_ids), len(SLOTS) + 3 + len(TAGS)), np.float32)
    for i, item_id in enumerate(item_ids):
        row = rows[item_id]
        table[i] = ([row["slot"] == slot for slot in SLOTS]
                    + [row["tier"], row["cost"], row["is_active"]] + [row[tag] for tag in TAGS])
    return table


def summary_names(who):
    """Souls per slot and tag counts of a set of items, e.g. "enemy_spirit_resist"."""
    return [f"{who}_souls_{slot}" for slot in SLOTS] + [f"{who}_{tag}" for tag in TAGS]


def column_names(lookups):
    """Every input column's name, in order."""
    def flags(column, ids):
        return [f"{column}_{id_}" for id_ in lookups[ids]]
    return (["hero", "item"]
            + [f"item_{slot}" for slot in SLOTS] + ["item_tier", "item_cost", "item_active"]
            + [f"item_{tag}" for tag in TAGS]
            + flags("items", "item_ids") + flags("ally_hero_ids", "hero_ids")
            + flags("enemy_hero_ids", "hero_ids")
            + summary_names("my") + summary_names("ally") + summary_names("enemy")
            + list(NUMBER_COLUMNS) + RECENT_COLUMNS + SHARE_COLUMNS)


def column_group(name):
    """Which of GROUPS a column belongs to."""
    if name == "item" or name.startswith("item_") and not name.startswith("items_"):
        return "item"
    if name.startswith(("items_", "my_")):
        return "your_build"
    if name.startswith(("ally_hero_ids_", "ally_")):
        return "ally_team"
    if name.startswith("enemy_hero_ids_"):
        return "enemy_heroes"
    if name.startswith("enemy_") and name not in GAME_STATE:
        threat = name.startswith("enemy_souls_") or name[len("enemy_"):] in THREAT_TAGS
        return "enemy_threat" if threat else "enemy_counters"
    if name in GAME_STATE:
        return "game_state"
    if name in RECENT_COLUMNS + SHARE_COLUMNS + RECENT_FIGHT_NUMBERS:
        return "recent_fight"
    return "your_hero"


def summaries(counts, table):
    """Souls per slot and tag counts for each row's items (counts: rows x items)."""
    slots, cost, tags = table[:, :3], table[:, 4], table[:, 6:]
    souls_per_slot = counts @ (slots * cost[:, None])
    return np.hstack([souls_per_slot, counts @ tags])


def recent_shares(rows):
    """Share of the recent damage taken that was gun / spirit / melee (0 if none)."""
    taken = rows.select(RECENT_COLUMNS[:3]).to_numpy().astype(np.float32)
    total = taken.sum(axis=1, keepdims=True)
    return np.divide(taken, total, out=np.zeros_like(taken), where=total > 0)


def to_inputs(rows, lookups):
    """The sparse input matrix (columns: column_names) for rows that have the
    purchases columns, the 4 recent-damage columns and item_id (the candidate)."""
    arrays = encode(rows, lookups)
    flags = arrays["flags"].astype(np.float32)
    widths = [len(lookups[ids]) for _, ids in FLAG_COLUMNS]
    hero_flags, owned, ally_heroes, enemy_heroes, ally_items, enemy_items = np.split(
        flags, np.cumsum(widths)[:-1], axis=1)
    table = item_table(tuple(lookups["item_ids"]))
    item = arrays["label"].astype(np.int64)

    parts = [hero_flags.argmax(axis=1)[:, None], item[:, None], table[item],
             owned, ally_heroes, enemy_heroes,
             summaries(owned, table), summaries(ally_items, table), summaries(enemy_items, table),
             raw_numbers(rows), rows.select(RECENT_COLUMNS).to_numpy(), recent_shares(rows)]
    return sparse.hstack([sparse.csr_matrix(part.astype(np.float32)) for part in parts],
                         format="csr")
