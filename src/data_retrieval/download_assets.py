"""Save hero, item, ability and weapon names from the Deadlock API to assets/,
so we can turn the ids in our Parquet files into names without calling the API.

    assets/heroes.csv      hero_id -> name
    assets/items.csv       item_id -> name, slot, tier, cost
                           (item_id in purchases, ability_id in damage/events)
    assets/abilities.csv   ability_id -> name, hero, slot (1-4)
                           (ability_id in damage and events)
    assets/weapons.csv     ability_id -> name, hero
                           (ability_id in damage)
    assets/components.csv  item_id -> component_id, the cheaper items an
                           item is built from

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


def component_rows(items):
    """One row per (item, component) for shop items built from cheaper
    ones, e.g. Improved Spirit is built from Extra Spirit."""
    ids = {item["class_name"]: item["id"]
           for item in items if item["type"] == "upgrade"}
    rows = []
    for item in items:
        if item["type"] != "upgrade":
            continue
        for class_name in item.get("component_items") or []:
            rows.append({"item_id": item["id"], "component_id": ids[class_name]})
    return sorted(rows, key=lambda row: (row["item_id"], row["component_id"]))


def ability_slots(heroes):
    """ability class name -> (hero_id, slot), where slot 1-4 is the ability's
    place in the hero's ability bar. The API calls them signature1-4."""
    slots = {}
    for hero in heroes:
        # Unreleased heroes reuse other heroes' abilities, so skip them
        if not hero.get("player_selectable") or hero.get("disabled"):
            continue
        hero_items = hero.get("items") or {}
        for slot in range(1, 5):
            class_name = hero_items.get(f"signature{slot}")
            if class_name:
                slots[class_name] = (hero["id"], slot)
    return slots


def ability_rows(items, item_type, slots=None):
    """Hero abilities (item_type "ability") or guns (item_type "weapon").
    If slots is given, adds each ability's slot (1-4, matching ability_1 to
    ability_4 in purchases), empty for abilities that aren't on the bar."""
    rows = []
    for item in items:
        if item["type"] != item_type:
            continue
        heroes = item.get("heroes") or []
        # The hero it belongs to (empty if every hero has it, e.g. Mantle)
        hero_id = heroes[0] if len(heroes) == 1 else None
        row = {
            "ability_id": item["id"],
            "name": item["name"],
            "class_name": item["class_name"],
            "hero_id": hero_id,
        }
        if slots is not None:
            # An ability on a hero's bar belongs to that hero, even when
            # the API lists more than one hero for it
            bar_hero, slot = slots.get(item["class_name"], (hero_id, None))
            row["hero_id"] = bar_hero
            row["slot"] = slot
        rows.append(row)
    # Sort by hero then slot, with the shared ones (no hero) at the end
    return sorted(rows, key=lambda row: (row["hero_id"] is None,
                                         row["hero_id"] or 0,
                                         row.get("slot") or 9,
                                         row["name"] or ""))


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {path}")


def main():
    ASSETS_DIR.mkdir(exist_ok=True)
    heroes = download_json(HEROES_URL)
    items = download_json(ITEMS_URL)

    write_csv(hero_rows(heroes), ASSETS_DIR / "heroes.csv")
    write_csv(item_rows(items), ASSETS_DIR / "items.csv")
    write_csv(component_rows(items), ASSETS_DIR / "components.csv")
    write_csv(ability_rows(items, "ability", ability_slots(heroes)),
              ASSETS_DIR / "abilities.csv")
    write_csv(ability_rows(items, "weapon"), ASSETS_DIR / "weapons.csv")


if __name__ == "__main__":
    main()
