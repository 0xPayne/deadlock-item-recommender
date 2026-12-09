"""Clean the purchases table and turn it into numbers for the model.

Used for the training data and for any new matches we make predictions on,
so both are cleaned and encoded the same way.

Cleaning: three kinds of purchases are removed, so every row is a real
buying decision:

    1. Components bought only to build an upgrade right away. Buying an
       upgrade without its component shows up as "bought the component,
       then the upgrade" within a second. The real choice was the upgrade.
    2. Components given back when an upgrade is sold. Selling an upgrade
       returns its component, which is logged as a purchase.
    3. Undo purchases: an item sold again within a few seconds (a misclick).
       When an upgrade is bought, the component it uses up is also logged
       as an item_sold event, so those sales are not counted as undos.

Encoding (see encode()): each purchase becomes
    flags    0/1 or counts: hero, own items, ally/enemy heroes, ally/enemy
             items (uint8)
    numbers  game time, souls, stats, ability levels, team vs enemy,
             scaled to mean 0 and std 1 (float32)
    label    index of the item bought (0-155)
    blocked  items we never recommend: owned items and their components

Running this file only does the cleaning; build_records.py does the rest.

Example:
    uv run python src/model1/features.py
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
COMPONENTS_CSV = ROOT_DIR / "assets" / "components.csv"

COMPONENT_WINDOW_S = 1  # component <-> upgrade within this many seconds
UNDO_WINDOW_S = 5       # bought -> sold within this many seconds

PLAYER = ["match_id", "player_slot"]
PURCHASE = PLAYER + ["purchase_index"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Remove purchases that weren't real buying decisions.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "parquet" / "purchases.parquet")
    parser.add_argument("--events", type=Path,
                        default=DATA_DIR / "parquet" / "events.parquet")
    parser.add_argument("--out", type=Path,
                        default=DATA_DIR / "processed" / "purchases.parquet")
    return parser.parse_args()


def load_components():
    """item_id -> component_id: the cheaper items an item is built from."""
    return pl.scan_csv(COMPONENTS_CSV,
                       schema={"item_id": pl.UInt32, "component_id": pl.UInt32})


def within(time_a, time_b, seconds):
    return (pl.col(time_a) - pl.col(time_b)).abs() < seconds


def item_sales(events):
    """Every item_sold event, with an id so single sales can be dropped."""
    return (events
            .filter(pl.col("event_type") == "item_sold")
            .select(*PLAYER,
                    pl.col("ability_id").alias("item_id"),
                    pl.col("game_time").alias("sell_time"))
            .with_row_index("sale_id"))


def used_up_components(purchases, components):
    """Every time a component was used up: when an upgrade built from it
    was bought. One row per (player, component, upgrade_time)."""
    return (purchases
            .join(components, on="item_id")
            .select(*PLAYER,
                    pl.col("component_id").alias("item_id"),
                    pl.col("game_time").alias("upgrade_time")))


def find_built_components(purchases, used_up):
    """Component purchases that were turned into an upgrade straight away."""
    return (purchases
            .join(used_up, on=PLAYER + ["item_id"])
            .filter(pl.col("upgrade_time") >= pl.col("game_time"),
                    within("upgrade_time", "game_time", COMPONENT_WINDOW_S))
            .select(PURCHASE))


def find_returned_components(purchases, sales, components):
    """Component 'purchases' that are really the game giving the component
    back when its upgrade was sold."""
    sold_upgrades = (sales
                     .join(components, on="item_id")
                     .select(*PLAYER,
                             pl.col("component_id").alias("item_id"),
                             "sell_time"))
    return (purchases
            .join(sold_upgrades, on=PLAYER + ["item_id"])
            .filter(within("game_time", "sell_time", COMPONENT_WINDOW_S))
            .select(PURCHASE))


def find_undo_purchases(purchases, sales, used_up):
    """Purchases sold again within UNDO_WINDOW_S seconds."""
    # Sales that are really a component being used up by an upgrade
    used_up_sales = (sales
                     .join(used_up, on=PLAYER + ["item_id"])
                     .filter(within("sell_time", "upgrade_time",
                                    COMPONENT_WINDOW_S))
                     .select("sale_id"))
    real_sales = sales.join(used_up_sales, on="sale_id", how="anti")

    return (purchases
            .join(real_sales, on=PLAYER + ["item_id"])
            .filter(pl.col("sell_time") >= pl.col("game_time"),
                    within("sell_time", "game_time", UNDO_WINDOW_S))
            .select(PURCHASE))


def clean_purchases(purchases, events, components):
    """Return the cleaned purchases and, for each rule, the keys of the
    rows it removed. All are LazyFrames."""
    keys = purchases.select(*PURCHASE, "item_id", "game_time")
    sales = item_sales(events)
    used_up = used_up_components(keys, components)

    removed = {
        "components built right away": find_built_components(keys, used_up),
        "components given back": find_returned_components(keys, sales,
                                                           components),
        "undo purchases": find_undo_purchases(keys, sales, used_up),
    }
    removed = {rule: rows.unique() for rule, rows in removed.items()}
    all_removed = pl.concat(removed.values()).unique()
    cleaned = purchases.join(all_removed, on=PURCHASE, how="anti")
    return cleaned, removed


# ---------------------------------------------------------------- encoding

# (column, which lookup its ids use). Hero one-hot, then 0/1 for owned items
# and heroes, then how many allies / enemies own each item.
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


def all_components(item_id, components):
    """Every item that item_id is built from, including components of
    components (Boundless Spirit -> Improved Spirit -> Extra Spirit)."""
    found = set()
    for component in components.get(item_id, []):
        found |= {component} | all_components(component, components)
    return found


def make_lookups(purchases, components):
    """Fixed id -> index orders, saved with the model so new matches are
    encoded exactly like the training data. Scaling is added later
    (add_scaling) because it must come from the training rows only."""
    item_ids = sorted(purchases["item_id"].unique().to_list())
    hero_ids = sorted(purchases["hero_id"].unique().to_list())
    index = {item_id: i for i, item_id in enumerate(item_ids)}

    built_from = {}
    for item_id, component_id in components.collect().iter_rows():
        built_from.setdefault(item_id, []).append(component_id)
    # For each item index, the indexes of everything it is built from
    item_components = [sorted(index[c] for c in all_components(item_id, built_from)
                              if c in index)
                       for item_id in item_ids]

    return {"item_ids": item_ids, "hero_ids": hero_ids,
            "item_components": item_components,
            "number_columns": list(NUMBER_COLUMNS)}


def raw_numbers(purchases):
    """The number columns before scaling, as a float32 array."""
    return (purchases
            .select(**NUMBER_COLUMNS)
            .cast(pl.Float32)
            .to_numpy())


def add_scaling(lookups, numbers):
    """Save the mean and std of each number column (from training rows)."""
    lookups["number_mean"] = numbers.mean(axis=0).tolist()
    lookups["number_std"] = np.maximum(numbers.std(axis=0), 1e-6).tolist()


def fill_counts(out, purchases, column, ids):
    """out[row, index of id] = how many times id appears in that row's
    column. Works for a single id (hero_id) or a list of ids (items)."""
    values = pl.col(column)
    if not isinstance(purchases.schema[column], pl.List):
        values = pl.concat_list(column)
    counts = (purchases
              .select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("row"),
                      values.alias("id"))
              .explode("id")
              .drop_nulls()
              .with_columns(pl.col("id").replace_strict(
                  {id_: i for i, id_ in enumerate(ids)},
                  return_dtype=pl.UInt16))  # fails on an id we've never seen
              .group_by("row", "id")
              .len())
    out[counts["row"].to_numpy(), counts["id"].to_numpy()] = counts["len"].to_numpy()


def blocked_items(owned, item_components, chunk_size=500_000):
    """Owned items plus everything they are built from (0/1, uint8)."""
    num_items = owned.shape[1]
    built_from = np.zeros((num_items, num_items), np.float32)
    for item, components in enumerate(item_components):
        built_from[item, components] = 1

    blocked = (owned > 0).astype(np.uint8)
    for start in range(0, len(owned), chunk_size):
        chunk = blocked[start:start + chunk_size]
        chunk |= (chunk.astype(np.float32) @ built_from > 0)
    return blocked


def encode(purchases, lookups):
    """Turn a (cleaned) purchases DataFrame into the model's arrays."""
    widths = [len(lookups[ids]) for _, ids in FLAG_COLUMNS]
    flags = np.zeros((purchases.height, sum(widths)), np.uint8)
    start = 0
    for (column, ids), width in zip(FLAG_COLUMNS, widths):
        fill_counts(flags[:, start:start + width], purchases, column, lookups[ids])
        start += width

    numbers = raw_numbers(purchases)
    numbers = (numbers - np.array(lookups["number_mean"], np.float32)) \
        / np.array(lookups["number_std"], np.float32)

    item_index = {item_id: i for i, item_id in enumerate(lookups["item_ids"])}
    label = (purchases["item_id"]
             .replace_strict(item_index, return_dtype=pl.Int16)
             .to_numpy())

    owned = flags[:, widths[0]:widths[0] + widths[1]]
    blocked = blocked_items(owned, lookups["item_components"])

    return {"flags": flags, "numbers": numbers.astype(np.float32),
            "label": label, "blocked": blocked,
            "match_id": purchases["match_id"].to_numpy()}


def main():
    args = parse_args()
    purchases = pl.scan_parquet(args.purchases)
    events = pl.scan_parquet(args.events)

    cleaned, removed = clean_purchases(purchases, events, load_components())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".tmp")
    cleaned.sink_parquet(tmp_path)
    tmp_path.rename(args.out)

    total = purchases.select(pl.len()).collect().item()
    print(f"Purchases:                      {total:>10,}")
    for rule, rows in removed.items():
        count = rows.select(pl.len()).collect().item()
        print(f"  {rule:<29} {count:>10,} ({count / total:.1%})")
    kept = pl.scan_parquet(args.out).select(pl.len()).collect().item()
    print(f"  kept                          {kept:>10,} ({kept / total:.1%})")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
