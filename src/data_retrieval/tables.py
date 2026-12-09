# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Save the parser's JSON output as four Parquet files per match:
<out_dir>/<table>/<match_id>.parquet for purchases, damage, events and
snapshots.

Every table also has match_id. game_time is seconds of in-game clock (pauses
not counted), player_slot is 0-11 and teams are 0 and 1.
"""
import json

import polars as pl

ID = pl.UInt32  # item, ability and hero ids
SLOT = pl.Int8  # player slot 0-11, or null
NUMBER = pl.Int32

SCHEMAS = {
    "purchases": {
        "game_time": pl.Float32,
        "player_slot": SLOT,
        "purchase_index": pl.Int16,
        "item_id": ID,
        "hero_id": ID,
        "team": pl.Int8,
        "won": pl.Boolean,
        "game_version": NUMBER,
        "alive": pl.Boolean,
        "souls": NUMBER,
        "net_worth": NUMBER,
        "level": NUMBER,
        "kills": NUMBER,
        "deaths": NUMBER,
        "assists": NUMBER,
        "last_hits": NUMBER,
        "denies": NUMBER,
        "health": NUMBER,
        "max_health": NUMBER,
        "items": pl.List(ID),
        # Upgrade level of each ability: 0 locked, 1 unlocked, 2-4 upgrades.
        # Same order as `slot` in assets/abilities.csv.
        "ability_1": pl.Int8,
        "ability_2": pl.Int8,
        "ability_3": pl.Int8,
        "ability_4": pl.Int8,
        "ally_hero_ids": pl.List(ID),
        "enemy_hero_ids": pl.List(ID),
        "ally_items": pl.List(ID),
        "enemy_items": pl.List(ID),
        "team_net_worth": NUMBER,
        "enemy_net_worth": NUMBER,
        "team_kills": NUMBER,
        "enemy_kills": NUMBER,
        "team_objectives_alive": NUMBER,
        "enemy_objectives_alive": NUMBER,
    },
    "damage": {
        "game_time": NUMBER,  # whole seconds
        "attacker_slot": SLOT,
        "attacker_type": pl.String,  # "hero" or e.g. "Trooper"
        "victim_slot": SLOT,
        "victim_type": pl.String,
        "damage_type": pl.String,  # gun, spirit, melee, pure or other
        "ability_id": ID,
        "damage": NUMBER,
        "damage_before_resist": NUMBER,
        "hits": NUMBER,
        "headshot_hits": NUMBER,
    },
    "events": {
        "game_time": pl.Float32,
        "event_type": pl.String,
        "team": pl.Int8,
        "player_slot": SLOT,
        "target_slot": SLOT,
        "assister_slots": pl.List(SLOT),
        "ability_id": ID,
        "souls": NUMBER,
        "objective": pl.String,
    },
    "snapshots": {
        "game_time": pl.Float32,
        "player_slot": SLOT,
        "team": pl.Int8,
        "hero_id": ID,
        "alive": pl.Boolean,
        "souls": NUMBER,
        "net_worth": NUMBER,
        "level": NUMBER,
        "kills": NUMBER,
        "deaths": NUMBER,
        "assists": NUMBER,
        "last_hits": NUMBER,
        "denies": NUMBER,
        "hero_damage": NUMBER,
        "objective_damage": NUMBER,
        "healing": NUMBER,
        "health": NUMBER,
        "max_health": NUMBER,
    },
}


def parquet_path(out_dir, table, match_id):
    return out_dir / table / f"{match_id}.parquet"


def tables_exist(out_dir, match_id):
    return all(parquet_path(out_dir, table, match_id).exists() for table in SCHEMAS)


def write_tables(json_path, out_dir, match_id):
    """Write each file as .tmp and rename them all at the end, so a crash
    never leaves a half-written match behind."""
    with open(json_path) as f:
        parsed = json.load(f)

    tmp_paths = {}
    for table, schema in SCHEMAS.items():
        df = pl.DataFrame(parsed[table], schema=schema)
        df = df.select(pl.lit(match_id, pl.UInt64).alias("match_id"), pl.all())
        path = parquet_path(out_dir, table, match_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_paths[table] = path.with_suffix(".tmp")
        df.write_parquet(tmp_paths[table])

    for table, tmp_path in tmp_paths.items():
        tmp_path.rename(parquet_path(out_dir, table, match_id))
