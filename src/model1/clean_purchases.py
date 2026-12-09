# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Remove purchases that weren't real buying decisions:

    1. A component bought only to build its upgrade within a second
       (the real choice was the upgrade).
    2. A component given back when its upgrade is sold (logged as a purchase).
    3. An item sold again within a few seconds (a misclick).

The game also logs a component as "sold" when an upgrade uses it up, so
those sales don't count for rule 3.

Example:
    uv run python src/model1/clean_purchases.py
"""
import argparse
from pathlib import Path

import polars as pl

from data_retrieval.common import ASSETS_DIR, DATA_DIR

COMPONENT_WINDOW_S = 1  # component <-> upgrade within this many seconds
UNDO_WINDOW_S = 5       # bought -> sold within this many seconds

PLAYER = ["match_id", "player_slot"]
PURCHASE = PLAYER + ["purchase_index"]


def parse_args():
    parser = argparse.ArgumentParser(description="Clean the purchases table.")
    parser.add_argument("--purchases", type=Path,
                        default=DATA_DIR / "parquet" / "purchases.parquet")
    parser.add_argument("--events", type=Path,
                        default=DATA_DIR / "parquet" / "events.parquet")
    parser.add_argument("--out", type=Path,
                        default=DATA_DIR / "processed" / "purchases.parquet")
    return parser.parse_args()


def load_components():
    """item_id -> component_id, the cheaper items an item is built from."""
    return pl.scan_csv(ASSETS_DIR / "components.csv",
                       schema={"item_id": pl.UInt32, "component_id": pl.UInt32})


def within(time_a, time_b, seconds):
    return (pl.col(time_a) - pl.col(time_b)).abs() < seconds


def item_sales(events):
    return (events
            .filter(pl.col("event_type") == "item_sold")
            .select(*PLAYER, pl.col("ability_id").alias("item_id"),
                    pl.col("game_time").alias("sell_time"))
            .with_row_index("sale_id"))


def used_up_components(purchases, components):
    """When each component was used up: the moment its upgrade was bought."""
    return (purchases
            .join(components, on="item_id")
            .select(*PLAYER, pl.col("component_id").alias("item_id"),
                    pl.col("game_time").alias("upgrade_time")))


def built_components(purchases, used_up):
    return (purchases
            .join(used_up, on=PLAYER + ["item_id"])
            .filter(pl.col("upgrade_time") >= pl.col("game_time"),
                    within("upgrade_time", "game_time", COMPONENT_WINDOW_S))
            .select(PURCHASE))


def returned_components(purchases, sales, components):
    sold_upgrades = (sales
                     .join(components, on="item_id")
                     .select(*PLAYER, pl.col("component_id").alias("item_id"),
                             "sell_time"))
    return (purchases
            .join(sold_upgrades, on=PLAYER + ["item_id"])
            .filter(within("game_time", "sell_time", COMPONENT_WINDOW_S))
            .select(PURCHASE))


def undo_purchases(purchases, sales, used_up):
    used_up_sales = (sales
                     .join(used_up, on=PLAYER + ["item_id"])
                     .filter(within("sell_time", "upgrade_time", COMPONENT_WINDOW_S))
                     .select("sale_id"))
    real_sales = sales.join(used_up_sales, on="sale_id", how="anti")
    return (purchases
            .join(real_sales, on=PLAYER + ["item_id"])
            .filter(pl.col("sell_time") >= pl.col("game_time"),
                    within("sell_time", "game_time", UNDO_WINDOW_S))
            .select(PURCHASE))


def clean_purchases(purchases, events, components):
    """Return the cleaned purchases and the rows each rule removed (all lazy)."""
    keys = purchases.select(*PURCHASE, "item_id", "game_time")
    sales = item_sales(events)
    used_up = used_up_components(keys, components)
    removed = {
        "components built right away": built_components(keys, used_up),
        "components given back": returned_components(keys, sales, components),
        "undo purchases": undo_purchases(keys, sales, used_up),
    }
    removed = {rule: rows.unique() for rule, rows in removed.items()}
    all_removed = pl.concat(removed.values()).unique()
    # maintain_order keeps the original row order, so every run gives the same file
    cleaned = purchases.join(all_removed, on=PURCHASE, how="anti", maintain_order="left")
    return cleaned, removed


def count_rows(frame):
    return frame.select(pl.len()).collect().item()


def main():
    args = parse_args()
    purchases = pl.scan_parquet(args.purchases)
    cleaned, removed = clean_purchases(purchases, pl.scan_parquet(args.events),
                                       load_components())

    # Write to .tmp and rename, so a crash never leaves a half-written file
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".tmp")
    cleaned.sink_parquet(tmp_path)
    tmp_path.rename(args.out)

    total = count_rows(purchases)
    print(f"Purchases: {total:,}")
    for rule, rows in removed.items():
        print(f"  {rule:<28} {count_rows(rows):>9,}")
    print(f"  {'kept':<28} {count_rows(pl.scan_parquet(args.out)):>9,}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
