# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Import our shard of the match ids into data/matches.db, which tracks each
match's status so processing can stop and pick up where it left off. A match
belongs to shard match_id % num_shards. Matches already in the database are
left alone, so running this again never loses progress.

Example:
    uv run python src/data_retrieval/import_matches.py \
        --file data/match_ids.csv --shard 0
"""
import argparse
import csv
import sqlite3
from pathlib import Path

from data_retrieval.common import DATA_DIR

# status: pending, in_progress, no_replay, failed (see error) or complete
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS matches (
    match_id    INTEGER PRIMARY KEY,
    start_time  TEXT    NOT NULL,
    status      TEXT    NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'in_progress', 'no_replay',
                                  'failed', 'complete')),
    attempts    INTEGER NOT NULL DEFAULT 0,
    error       TEXT
)
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Import our shard of match ids.")
    parser.add_argument("--file", type=Path, required=True,
                        help="CSV written by find_matches.py")
    parser.add_argument("--shard", type=int, required=True, help="e.g. 0 or 1")
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--db", type=Path, default=DATA_DIR / "matches.db")
    return parser.parse_args()


def read_shard(csv_path, shard, num_shards):
    """(match_id, start_time) for every match in our shard."""
    with open(csv_path, newline="") as f:
        return [(int(row["match_id"]), row["start_time"])
                for row in csv.DictReader(f)
                if int(row["match_id"]) % num_shards == shard]


def count_matches(connection):
    return connection.execute("SELECT COUNT(*) FROM matches").fetchone()[0]


def main():
    args = parse_args()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit(f"--shard must be between 0 and {args.num_shards - 1}")
    rows = read_shard(args.file, args.shard, args.num_shards)

    args.db.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(args.db)
    connection.execute(CREATE_TABLE)
    before = count_matches(connection)
    connection.executemany(
        "INSERT OR IGNORE INTO matches (match_id, start_time) VALUES (?, ?)", rows)
    connection.commit()
    added = count_matches(connection) - before

    print(f"{len(rows)} matches belong to shard {args.shard}, "
          f"{added} were new")
    for status, count in connection.execute(
            "SELECT status, COUNT(*) FROM matches GROUP BY status ORDER BY status"):
        print(f"  {status:<12} {count}")
    connection.close()


if __name__ == "__main__":
    main()
