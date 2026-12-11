# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Turn purchases into the arrays Model 1 reads. Training and the website
both use this:

    flags    your hero, your items, both teams' heroes and items
    numbers  game time, souls, kills, levels, team leads (scaled)
    label    the item that was bought (training only)
    blocked  items you can't buy: the ones you own and their components

Example:
    arrays = encode(purchases, lookups)
"""
import numpy as np
import polars as pl

# (column, the lookup its ids come from)
FLAG_COLUMNS = [
    ("hero_id", "hero_ids"),
    ("items", "item_ids"),
    ("ally_hero_ids", "hero_ids"),
    ("enemy_hero_ids", "hero_ids"),
    ("ally_items", "item_ids"),
    ("enemy_items", "item_ids"),
]

NUMBER_COLUMNS = {
    "game_minutes": pl.col("game_time") / 60,
    "log_souls": pl.col("souls").clip(0).log1p(),
    "log_net_worth": pl.col("net_worth").clip(0).log1p(),
    "level": pl.col("level"),
    "kills": pl.col("kills"),
    "deaths": pl.col("deaths"),
    "assists": pl.col("assists"),
    "last_hits": pl.col("last_hits"),
    "denies": pl.col("denies"),
    "health_share": pl.col("health") / pl.col("max_health").clip(1),
    "alive": pl.col("alive"),
    "ability_1": pl.col("ability_1"),
    "ability_2": pl.col("ability_2"),
    "ability_3": pl.col("ability_3"),
    "ability_4": pl.col("ability_4"),
    "net_worth_lead": pl.col("team_net_worth") - pl.col("enemy_net_worth"),
    "kill_lead": pl.col("team_kills") - pl.col("enemy_kills"),
    "team_objectives_alive": pl.col("team_objectives_alive"),
    "enemy_objectives_alive": pl.col("enemy_objectives_alive"),
}

# Everything needed to describe one game situation
SITUATION_SCHEMA = {
    "hero_id": pl.UInt32, "items": pl.List(pl.UInt32),
    "ally_hero_ids": pl.List(pl.UInt32), "enemy_hero_ids": pl.List(pl.UInt32),
    "ally_items": pl.List(pl.UInt32), "enemy_items": pl.List(pl.UInt32),
    "game_time": pl.Float32, "souls": pl.Int32, "net_worth": pl.Int32,
    "level": pl.Int32, "kills": pl.Int32, "deaths": pl.Int32, "assists": pl.Int32,
    "last_hits": pl.Int32, "denies": pl.Int32, "health": pl.Int32,
    "max_health": pl.Int32, "alive": pl.Boolean,
    "ability_1": pl.Int8, "ability_2": pl.Int8, "ability_3": pl.Int8, "ability_4": pl.Int8,
    "team_net_worth": pl.Int32, "enemy_net_worth": pl.Int32,
    "team_kills": pl.Int32, "enemy_kills": pl.Int32,
    "team_objectives_alive": pl.Int32, "enemy_objectives_alive": pl.Int32,
}


def situation_row(situation):
    """One game situation from the website (a dict) as a row for encode()."""
    return pl.DataFrame([{key: situation[key] for key in SITUATION_SCHEMA}],
                        schema=SITUATION_SCHEMA)


def all_components(item_id, built_from):
    """Everything an item is built from, including components of components
    (Boundless Spirit -> Improved Spirit -> Extra Spirit)."""
    found = set()
    for component in built_from.get(item_id, []):
        found |= {component} | all_components(component, built_from)
    return found


def make_lookups(purchases, components):
    """The order of the items and heroes in the arrays, and each item's
    components. Saved with the model."""
    item_ids = sorted(purchases["item_id"].unique().to_list())
    hero_ids = sorted(purchases["hero_id"].unique().to_list())
    index = {item_id: i for i, item_id in enumerate(item_ids)}

    built_from = {}
    for item_id, component_id in components.collect().iter_rows():
        built_from.setdefault(item_id, []).append(component_id)
    item_components = [sorted(index[c] for c in all_components(item_id, built_from) if c in index)
                       for item_id in item_ids]

    return {"item_ids": item_ids, "hero_ids": hero_ids, "item_components": item_components,
            "number_columns": list(NUMBER_COLUMNS)}


def raw_numbers(purchases):
    return purchases.select(**NUMBER_COLUMNS).cast(pl.Float32).to_numpy()


def add_scaling(lookups, numbers):
    """Save each number's average and spread. encode() uses them to bring all
    numbers to the same scale (mean 0, std 1)."""
    lookups["number_mean"] = numbers.mean(axis=0).tolist()
    lookups["number_std"] = np.maximum(numbers.std(axis=0), 1e-6).tolist()


def count_ids(purchases, column, ids):
    """How often each id appears in each row's column, as a rows x ids array."""
    counts = np.zeros((purchases.height, len(ids)), np.uint8)
    values = pl.col(column)
    if purchases.schema[column] == pl.UInt32:  # one id (hero_id), not a list
        values = pl.concat_list(column)
    index = {id_: i for i, id_ in enumerate(ids)}
    found = (purchases
             .select(row=pl.int_range(pl.len(), dtype=pl.UInt32), id=values)
             .explode("id").drop_nulls()
             .with_columns(pl.col("id").replace_strict(index, return_dtype=pl.UInt16))
             .group_by("row", "id").len())
    counts[found["row"].to_numpy(), found["id"].to_numpy()] = found["len"].to_numpy()
    return counts


def blocked_items(owned, item_components):
    """1 for every item the player owns or has already built into another."""
    blocked = (owned > 0).astype(np.uint8)
    for item, components in enumerate(item_components):
        if components:
            blocked[np.ix_(owned[:, item] > 0, components)] = 1
    return blocked


def encode(purchases, lookups):
    counts = {column: count_ids(purchases, column, lookups[ids]) for column, ids in FLAG_COLUMNS}
    mean = np.array(lookups["number_mean"], np.float32)
    std = np.array(lookups["number_std"], np.float32)
    arrays = {"flags": np.hstack(list(counts.values())),
              "numbers": (raw_numbers(purchases) - mean) / std,
              "blocked": blocked_items(counts["items"], lookups["item_components"])}

    # Only real purchases have these, not situations from the website
    if "item_id" in purchases.columns:
        index = {item_id: i for i, item_id in enumerate(lookups["item_ids"])}
        arrays["label"] = purchases["item_id"].replace_strict(index, return_dtype=pl.Int16).to_numpy()
    if "match_id" in purchases.columns:
        arrays["match_id"] = purchases["match_id"].to_numpy()
    return arrays
