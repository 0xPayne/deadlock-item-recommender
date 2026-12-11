# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Remove purchases that weren't a real choice:

    1. A component bought within a second of its upgrade (the player really
       chose the upgrade).
    2. A component the player got back by selling its upgrade.
    3. An item sold again within 5 seconds (a misclick).

Saves data/processed/purchases.parquet.

Example:
    uv run python src/model1/clean_purchases.py
"""
import polars as pl

from data_retrieval.common import ASSETS_DIR, DATA_DIR

COMPONENT_WINDOW_S = 1
UNDO_WINDOW_S = 5

PLAYER_ITEM = ["match_id", "player_slot", "item_id"]
PURCHASE = ["match_id", "player_slot", "purchase_index"]


def load_components():
    """item_id -> component_id, the cheaper items an item is built from."""
    return pl.scan_csv(ASSETS_DIR / "components.csv",
                       schema={"item_id": pl.UInt32, "component_id": pl.UInt32})


def components_of(rows, components):
    """The same rows, but for the items' components."""
    return (rows.join(components, on="item_id")
            .drop("item_id").rename({"component_id": "item_id"}))


def find_fake_purchases(purchases, events):
    """The purchases each rule removes, as {rule: rows}."""
    bought = purchases.select(*PURCHASE, "item_id", "game_time")
    sold = (events.filter(pl.col("event_type") == "item_sold")
            .select("match_id", "player_slot", item_id="ability_id", sell_time="game_time")
            .with_row_index("sale"))
    components = load_components()
    upgraded = components_of(bought.drop("purchase_index"), components).rename(
        {"game_time": "upgrade_time"})
    sold_upgrades = components_of(sold, components)

    until_upgrade = pl.col("upgrade_time") - pl.col("game_time")
    until_sale = pl.col("sell_time") - pl.col("game_time")

    # The game also logs a component as sold when an upgrade uses it up
    used_up = (sold.join(upgraded, on=PLAYER_ITEM)
               .filter((pl.col("sell_time") - pl.col("upgrade_time")).abs() < COMPONENT_WINDOW_S))
    really_sold = sold.join(used_up, on="sale", how="anti")

    fake = {
        "components built right away":
            bought.join(upgraded, on=PLAYER_ITEM)
            .filter(until_upgrade >= 0, until_upgrade < COMPONENT_WINDOW_S),
        "components given back":
            bought.join(sold_upgrades, on=PLAYER_ITEM)
            .filter(until_sale.abs() < COMPONENT_WINDOW_S),
        "undo purchases":
            bought.join(really_sold, on=PLAYER_ITEM)
            .filter(until_sale >= 0, until_sale < UNDO_WINDOW_S)}
    return {rule: rows.select(PURCHASE).unique() for rule, rows in fake.items()}


def main():
    purchases = pl.scan_parquet(DATA_DIR / "parquet" / "purchases.parquet")
    events = pl.scan_parquet(DATA_DIR / "parquet" / "events.parquet")
    fake = find_fake_purchases(purchases, events)
    cleaned = purchases.join(pl.concat(fake.values()), on=PURCHASE, how="anti",
                             maintain_order="left")

    out = DATA_DIR / "processed" / "purchases.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned.sink_parquet(out)

    def count(rows):
        return rows.select(pl.len()).collect().item()

    print(f"Purchases: {count(purchases):,}")
    for rule, rows in fake.items():
        print(f"  {rule:<28} {count(rows):>9,}")
    print(f"  {'kept':<28} {count(pl.scan_parquet(out)):>9,}")


if __name__ == "__main__":
    main()
