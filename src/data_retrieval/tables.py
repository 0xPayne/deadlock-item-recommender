"""Turn the parser's JSON output into four Parquet files per match:

    <out_dir>/purchases/<match_id>.parquet
    <out_dir>/damage/<match_id>.parquet
    <out_dir>/events/<match_id>.parquet
    <out_dir>/snapshots/<match_id>.parquet

The schemas below list every column and its type. See src/parser/ for how
each one is filled in.
"""
import json

import polars as pl

# Shared by every table: match_id, game_time (seconds of in-game clock,
# pauses not counted) and player_slot (0-11, same player in every table).
# Teams are 0 and 1, like Team0 / Team1 in match_ids.csv.

ID = pl.UInt32  # item / ability / hero ids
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
        "ability_1": pl.Int8,  # points in each ability: 0 locked, 1 unlocked,
        "ability_2": pl.Int8,  # 2-4 upgrades. Order matches `slot` in
        "ability_3": pl.Int8,  # assets/abilities.csv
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
        "game_time": NUMBER,  # whole second
        "attacker_slot": SLOT,
        "attacker_type": pl.String,  # "hero" or e.g. "Trooper"
        "victim_slot": SLOT,
        "victim_type": pl.String,
        "damage_type": pl.String,  # gun, spirit, melee, pure, other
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
    """True if all four Parquet files for this match are already saved."""
    return all(parquet_path(out_dir, table, match_id).exists()
               for table in SCHEMAS)


def write_tables(json_path, out_dir, match_id):
    """Write the four Parquet files. Each is written to a .tmp file first
    and renamed at the end, so a crash (or a sync program like Google Drive)
    never sees a half-written file."""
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
