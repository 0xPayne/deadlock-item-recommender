"""Save hero, item, ability and weapon names from the Deadlock API to assets/,
so we can turn the ids in our Parquet files into names without calling the API.

    assets/heroes.csv      hero_id -> name
    assets/items.csv       item_id -> name, slot, tier, cost
                           (item_id in purchases, ability_id in damage/events)
    assets/abilities.csv   ability_id -> name, hero
                           (ability_id in damage and events)
    assets/weapons.csv     ability_id -> name, hero
                           (ability_id in damage)

Re-run after a big game patch to pick up new or changed items.

Example:
    uv run python src/data_retrieval/download_assets.py
"""
import csv
from pathlib import Path

import requests

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
HEROES_URL = "https://api.deadlock-api.com/v1/assets/heroes"
ITEMS_URL = "https://api.deadlock-api.com/v1/assets/items"


def download_json(url):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.json()


def hero_rows(heroes):
    rows = []
    for hero in heroes:
        rows.append({
            "hero_id": hero["id"],
            "name": hero["name"],
            "class_name": hero["class_name"],
            "hero_type": hero.get("hero_type"),
            # False for test heroes and heroes not in the game yet
            "playable": bool(hero.get("player_selectable")
                             and not hero.get("disabled")),
        })
    return sorted(rows, key=lambda row: row["hero_id"])


def item_rows(items):
    """Shop items ("upgrades" in the API)."""
    rows = []
    for item in items:
        if item["type"] != "upgrade":
            continue
        rows.append({
            "item_id": item["id"],
            "name": item["name"],
            "class_name": item["class_name"],
            "shopable": bool(item.get("shopable")),  # False = removed from the shop
            "slot": item["item_slot_type"],  # weapon, vitality or spirit
            "tier": item["item_tier"],
            "cost": item["cost"],
            "is_active": bool(item.get("is_active_item")),
        })
    return sorted(rows, key=lambda row: (row["slot"], row["tier"], row["name"]))


def ability_rows(items, item_type):
    """Hero abilities (item_type "ability") or guns (item_type "weapon")."""
    rows = []
    for item in items:
        if item["type"] != item_type:
            continue
        heroes = item.get("heroes") or []
        rows.append({
            "ability_id": item["id"],
            "name": item["name"],
            "class_name": item["class_name"],
            # The hero it belongs to (empty if every hero has it, e.g. Mantle)
            "hero_id": heroes[0] if len(heroes) == 1 else None,
        })
    # Sort by hero, with the shared ones (no hero) at the end
    return sorted(rows, key=lambda row: (row["hero_id"] is None,
                                         row["hero_id"] or 0, row["name"] or ""))


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {path}")


def main():
    ASSETS_DIR.mkdir(exist_ok=True)
    heroes = download_json(HEROES_URL)
    items = download_json(ITEMS_URL)

    write_csv(hero_rows(heroes), ASSETS_DIR / "heroes.csv")
    write_csv(item_rows(items), ASSETS_DIR / "items.csv")
    write_csv(ability_rows(items, "ability"), ASSETS_DIR / "abilities.csv")
    write_csv(ability_rows(items, "weapon"), ASSETS_DIR / "weapons.csv")


if __name__ == "__main__":
    main()
