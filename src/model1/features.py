# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Turn cleaned purchases into the model's arrays. Used for training and for
new matches, so both are encoded exactly the same way.

    flags    hero, own items, ally/enemy heroes (0/1) and how many
             allies/enemies own each item (uint8)
    numbers  game time, souls, stats, ability levels, team leads, scaled to
             mean 0 and std 1 (float32)
    label    index of the item bought
    blocked  items never recommended: owned items and their components
"""
import numpy as np
import polars as pl

# (column, lookup its ids come from), in column order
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


def all_components(item_id, built_from):
    """Everything an item is built from, including components of components
    (Boundless Spirit -> Improved Spirit -> Extra Spirit)."""
    found = set()
    for component in built_from.get(item_id, []):
        found |= {component} | all_components(component, built_from)
    return found


def make_lookups(purchases, components):
    """Fixed id -> index orders, saved with the model. The number scaling is
    added later by add_scaling, from the training rows only."""
    item_ids = sorted(purchases["item_id"].unique().to_list())
    hero_ids = sorted(purchases["hero_id"].unique().to_list())
    index = {item_id: i for i, item_id in enumerate(item_ids)}

    built_from = {}
    for item_id, component_id in components.collect().iter_rows():
        built_from.setdefault(item_id, []).append(component_id)
    item_components = [sorted(index[c] for c in all_components(item_id, built_from)
                              if c in index)
                       for item_id in item_ids]

    return {"item_ids": item_ids, "hero_ids": hero_ids,
            "item_components": item_components,
            "number_columns": list(NUMBER_COLUMNS)}


def raw_numbers(purchases):
    return purchases.select(**NUMBER_COLUMNS).cast(pl.Float32).to_numpy()


def add_scaling(lookups, numbers):
    lookups["number_mean"] = numbers.mean(axis=0).tolist()
    lookups["number_std"] = np.maximum(numbers.std(axis=0), 1e-6).tolist()


def fill_counts(out, purchases, column, ids):
    """out[row, index of id] = how often id appears in that row's column
    (a single id like hero_id, or a list like items)."""
    values = pl.col(column)
    if not isinstance(purchases.schema[column], pl.List):
        values = pl.concat_list(column)
    index = {id_: i for i, id_ in enumerate(ids)}
    counts = (purchases
              .select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("row"),
                      values.alias("id"))
              .explode("id")
              .drop_nulls()
              # replace_strict fails on an id we've never seen
              .with_columns(pl.col("id").replace_strict(index, return_dtype=pl.UInt16))
              .group_by("row", "id")
              .len())
    out[counts["row"].to_numpy(), counts["id"].to_numpy()] = counts["len"].to_numpy()


def blocked_items(owned, item_components, chunk_size=500_000):
    """Owned items plus everything they are built from (0/1)."""
    num_items = owned.shape[1]
    built_from = np.zeros((num_items, num_items), np.float32)
    for item, components in enumerate(item_components):
        built_from[item, components] = 1

    blocked = (owned > 0).astype(np.uint8)
    for start in range(0, len(owned), chunk_size):  # in chunks to save memory
        chunk = blocked[start:start + chunk_size]
        chunk |= chunk.astype(np.float32) @ built_from > 0
    return blocked


def encode(purchases, lookups):
    widths = [len(lookups[ids]) for _, ids in FLAG_COLUMNS]
    flags = np.zeros((purchases.height, sum(widths)), np.uint8)
    start = 0
    for (column, ids), width in zip(FLAG_COLUMNS, widths):
        fill_counts(flags[:, start:start + width], purchases, column, lookups[ids])
        start += width

    mean = np.array(lookups["number_mean"], np.float32)
    std = np.array(lookups["number_std"], np.float32)
    numbers = (raw_numbers(purchases) - mean) / std

    item_index = {item_id: i for i, item_id in enumerate(lookups["item_ids"])}
    label = purchases["item_id"].replace_strict(item_index, return_dtype=pl.Int16)

    owned = flags[:, widths[0]:widths[0] + widths[1]]
    return {"flags": flags,
            "numbers": numbers.astype(np.float32),
            "label": label.to_numpy(),
            "blocked": blocked_items(owned, lookups["item_components"]),
            "match_id": purchases["match_id"].to_numpy()}
