"""Load share of the match ids from a CSV into a local SQLite database.

The database keeps track of where each match is at, so the parser can
stop and pick up where it left off. Each person imports a different shard:
a match belongs to shard (match_id % num_shards).

    1. Read the CSV written by find_matches.py.
    2. Keep only the rows that belong to our shard.
    3. Insert them into data/matches.db with status 'pending'. Matches that
       are already in the database are left alone, so running this again
       never loses progress.

Example:
    uv run python src/data_retrieval/import_matches.py \
        --file data/match_ids.csv --shard 0

Statuses:
    pending      not started yet
    in_progress  downloading / parsing it right now
    no_replay    the API has no replay for this match
    failed       something went wrong (see the error column); retried
                 until attempts reaches the limit
    complete     parsed and saved
"""
import argparse
import csv
import sqlite3
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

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
    parser = argparse.ArgumentParser(
        description="Import our shard of match ids into a SQLite database.")
    parser.add_argument("--file", type=Path, required=True,
                        help="CSV written by find_matches.py")
    parser.add_argument("--shard", type=int, required=True,
                        help="which shard is ours, e.g. 0 or 1")
    parser.add_argument("--num-shards", type=int, default=2,
                        help="how many people are splitting the matches")
    parser.add_argument("--db", type=Path, default=DATA_DIR / "matches.db")
    return parser.parse_args()


def read_shard(csv_path, shard, num_shards):
    """Return (match_id, start_time) pairs from the CSV that belong to our
    shard."""
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            match_id = int(row["match_id"])
            if match_id % num_shards == shard:
                rows.append((match_id, row["start_time"]))
    return rows


def open_database(db_path):
    """Open (or create) the database and make sure the table exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute(CREATE_TABLE)
    return connection


def count_matches(connection):
    return connection.execute("SELECT COUNT(*) FROM matches").fetchone()[0]


def insert_matches(connection, rows):
    """Insert new matches as 'pending'. Matches already in the database are
    skipped (INSERT OR IGNORE), so their status is kept. Returns how many
    were added."""
    before = count_matches(connection)
    connection.executemany(
        "INSERT OR IGNORE INTO matches (match_id, start_time) VALUES (?, ?)",
        rows)
    connection.commit()
    return count_matches(connection) - before


def print_status_counts(connection):
    """Print how many matches are in each status."""
    counts = connection.execute(
        "SELECT status, COUNT(*) FROM matches GROUP BY status ORDER BY status")
    for status, count in counts:
        print(f"  {status:<12} {count}")


def main():
    args = parse_args()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit(
            f"--shard must be between 0 and {args.num_shards - 1}")

    rows = read_shard(args.file, args.shard, args.num_shards)
    print(f"{len(rows)} matches in {args.file} belong to shard "
          f"{args.shard} of {args.num_shards}")

    connection = open_database(args.db)
    added = insert_matches(connection, rows)
    print(f"Added {added} new matches to {args.db} "
          f"({len(rows) - added} were already there)")

    print("Matches by status:")
    print_status_counts(connection)
    connection.close()


if __name__ == "__main__":
    main()
