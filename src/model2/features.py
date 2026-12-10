# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Turn a purchase into the 343 numbers Model 2 reads: the item, the player,
both teams and the last 2 minutes. Training and the website both use this.

Example:
    inputs = to_inputs(purchases, lookups)
"""
from functools import cache

import numpy as np
import polars as pl
from scipy import sparse

from data_retrieval.common import ASSETS_DIR
from model1.features import FLAG_COLUMNS, NUMBER_COLUMNS, encode, raw_numbers

SLOTS = ["weapon", "vitality", "spirit"]
TAGS = ["gun_damage", "spirit_damage", "fire_rate_ammo", "bullet_resist", "spirit_resist",
        "melee_resist", "health_shield", "healing_lifesteal", "anti_heal", "crowd_control",
        "cleanse", "resist_shred", "mobility", "cooldown_duration"]

# Damage in the 2 minutes before the purchase, and how much of it was each type
RECENT_COLUMNS = ["recent_gun_taken", "recent_spirit_taken", "recent_melee_taken",
                  "recent_damage_dealt"]
SHARE_COLUMNS = ["recent_gun_share", "recent_spirit_share", "recent_melee_share"]

# The item model only sees what a player would act on, sorted into these
# groups (plus your build and the enemy heroes, see column_group)
PLAYER_GROUPS = {
    "damage_taken": RECENT_COLUMNS[:3] + SHARE_COLUMNS,
    "enemy_builds": ["enemy_souls_weapon", "enemy_souls_spirit", "enemy_souls_vitality"],
    "enemy_healing": ["enemy_healing_lifesteal"],
    "enemy_control": ["enemy_crowd_control"],
    "enemy_resists": ["enemy_bullet_resist", "enemy_spirit_resist", "enemy_health_shield"],
    "enemy_anti_heal": ["enemy_anti_heal"],
    "survival": ["health_share", "deaths"],
    "game_state": ["game_minutes", "net_worth_lead", "log_net_worth"],
    "your_hero": ["hero"],
}


def column_names(lookups):
    """Every column's name, in order."""
    names = ["hero", "item"]
    names += [f"item_{name}" for name in SLOTS + ["tier", "cost", "active"] + TAGS]
    # the items you own
    names += [f"items_{item_id}" for item_id in lookups["item_ids"]]
    names += [f"ally_hero_ids_{hero_id}" for hero_id in lookups["hero_ids"]]
    names += [f"enemy_hero_ids_{hero_id}" for hero_id in lookups["hero_ids"]]
    for who in ["my", "ally", "enemy"]:
        names += [f"{who}_souls_{slot}" for slot in SLOTS] + \
            [f"{who}_{tag}" for tag in TAGS]
    return names + list(NUMBER_COLUMNS) + RECENT_COLUMNS + SHARE_COLUMNS


def column_group(name):
    """The group a column belongs to, or None if the item model doesn't use it."""
    if name == "item" or name.startswith("item_"):
        return "item"
    if name.startswith(("items_", "my_")):
        return "your_build"
    if name.startswith("enemy_hero_ids_"):
        return "enemy_heroes"
    for group, columns in PLAYER_GROUPS.items():
        if name in columns:
            return group
    return None


@cache
def item_table(item_ids):
    """One row per item: slot (3 flags), tier, cost, active and its 14 tags."""
    items = pl.read_csv(ASSETS_DIR / "item_tags.csv")
    rows = {row["item_id"]: row for row in items.iter_rows(named=True)}
    table = []
    for item_id in item_ids:
        row = rows[item_id]
        table.append([row["slot"] == slot for slot in SLOTS]
                     + [row["tier"], row["cost"], row["is_active"]]
                     + [row[tag] for tag in TAGS])
    return np.array(table, np.float32)


def summarize(counts, table):
    """Souls spent per slot and number of items per tag, for each row's items."""
    slots, cost, tags = table[:, :3], table[:, 4:5], table[:, 6:]
    return np.hstack([counts @ (slots * cost), counts @ tags])


def damage_shares(rows):
    """How much of the damage taken was gun / spirit / melee (0 if none)."""
    taken = rows.select(RECENT_COLUMNS[:3]).to_numpy().astype(np.float32)
    total = taken.sum(axis=1, keepdims=True)
    return np.divide(taken, total, out=np.zeros_like(taken), where=total > 0)


def to_inputs(rows, lookups):
    """The input matrix for rows with the purchases columns, the 4 recent
    damage columns and item_id (the item to score)."""
    arrays = encode(rows, lookups)
    widths = [len(lookups[ids]) for _, ids in FLAG_COLUMNS]
    hero, owned, ally_heroes, enemy_heroes, ally_items, enemy_items = np.split(
        arrays["flags"].astype(np.float32), np.cumsum(widths)[:-1], axis=1)
    item = arrays["label"].astype(np.int64)
    table = item_table(tuple(lookups["item_ids"]))

    parts = [hero.argmax(axis=1)[:, None], item[:, None], table[item],
             owned, ally_heroes, enemy_heroes,
             summarize(owned, table), summarize(ally_items, table), summarize(enemy_items, table),
             raw_numbers(rows), rows.select(RECENT_COLUMNS).to_numpy(), damage_shares(rows)]
    return sparse.hstack([sparse.csr_matrix(part.astype(np.float32)) for part in parts],
                         format="csr")
