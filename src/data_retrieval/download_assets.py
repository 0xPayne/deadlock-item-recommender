# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Save hero, item, ability, weapon and component lookups from the Deadlock
API to assets/, so ids in the Parquet files can be turned into names.

Example:
    uv run python src/data_retrieval/download_assets.py
"""
from data_retrieval.common import ASSETS_DIR, get_json, write_csv

HEROES_URL = "https://api.deadlock-api.com/v1/assets/heroes"
ITEMS_URL = "https://api.deadlock-api.com/v1/assets/items"


def is_playable(hero):
    """False for test heroes and heroes not in the game yet."""
    return bool(hero.get("player_selectable") and not hero.get("disabled"))


def of_type(items, item_type):
    """Shop items are "upgrade", hero abilities "ability", guns "weapon"."""
    return [item for item in items if item["type"] == item_type]


def hero_rows(heroes):
    rows = [{"hero_id": hero["id"],
             "name": hero["name"],
             "class_name": hero["class_name"],
             "hero_type": hero.get("hero_type"),
             "playable": is_playable(hero)}
            for hero in heroes]
    return sorted(rows, key=lambda row: row["hero_id"])


def item_rows(items):
    rows = [{"item_id": item["id"],
             "name": item["name"],
             "class_name": item["class_name"],
             "shopable": bool(item.get("shopable")),  # False = removed from the shop
             "slot": item["item_slot_type"],  # weapon, vitality or spirit
             "tier": item["item_tier"],
             "cost": item["cost"],
             "is_active": bool(item.get("is_active_item"))}
            for item in of_type(items, "upgrade")]
    return sorted(rows, key=lambda row: (row["slot"], row["tier"], row["name"]))


def component_rows(items):
    """One row per (item, component), e.g. Improved Spirit <- Extra Spirit."""
    shop_items = of_type(items, "upgrade")
    ids = {item["class_name"]: item["id"] for item in shop_items}
    rows = [{"item_id": item["id"], "component_id": ids[class_name]}
            for item in shop_items
            for class_name in item.get("component_items") or []]
    return sorted(rows, key=lambda row: (row["item_id"], row["component_id"]))


def ability_slots(heroes):
    """Ability class name -> (hero_id, slot 1-4 on that hero's ability bar)."""
    slots = {}
    for hero in heroes:
        if not is_playable(hero):  # unreleased heroes reuse others' abilities
            continue
        bar = hero.get("items") or {}
        for slot in range(1, 5):
            class_name = bar.get(f"signature{slot}")
            if class_name:
                slots[class_name] = (hero["id"], slot)
    return slots


def ability_rows(items, item_type, slots=None):
    """Hero abilities or guns. With slots, each ability also gets its hero and
    slot from the ability bar (matching ability_1-4 in purchases)."""
    rows = []
    for item in of_type(items, item_type):
        heroes = item.get("heroes") or []
        row = {"ability_id": item["id"],
               "name": item["name"],
               "class_name": item["class_name"],
               # Empty when every hero has it (e.g. Mantle)
               "hero_id": heroes[0] if len(heroes) == 1 else None}
        if slots is not None:
            row["hero_id"], row["slot"] = slots.get(item["class_name"],
                                                    (row["hero_id"], None))
        rows.append(row)
    # By hero then slot, with the shared ones (no hero) at the end
    return sorted(rows, key=lambda row: (row["hero_id"] is None,
                                         row["hero_id"] or 0,
                                         row.get("slot") or 9,
                                         row["name"] or ""))


def main():
    heroes = get_json(HEROES_URL)
    items = get_json(ITEMS_URL)
    files = {
        "heroes.csv": hero_rows(heroes),
        "items.csv": item_rows(items),
        "components.csv": component_rows(items),
        "abilities.csv": ability_rows(items, "ability", ability_slots(heroes)),
        "weapons.csv": ability_rows(items, "weapon"),
    }
    for name, rows in files.items():
        write_csv(ASSETS_DIR / name, rows)
        print(f"Saved {len(rows)} rows to assets/{name}")


if __name__ == "__main__":
    main()
