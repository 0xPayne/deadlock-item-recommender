"""Download, parse and save every pending match in our local database.

For each match (earliest start_time first):
    1. Mark it in_progress in data/matches.db.
    2. Download the replay to data/replays/.
    3. Run the Node parser on it (src/parser/parse_replay.js).
    4. Save four Parquet files: purchases, damage, events, snapshots.
    5. Delete the replay and the parser's JSON.
    6. Mark it complete, no_replay or failed.

A few matches are processed at the same time (--workers). Failed matches are
retried until they reach --max-attempts.

Stopping: press Ctrl+C. It stops right away, and the matches that were
running go back to pending without counting as an attempt. Just run the
script again to continue. (If it's killed some other way, the same cleanup
happens the next time it starts.)

Example:
    uv run python src/data_retrieval/process_matches.py --limit 20
"""
import argparse
import os
import sqlite3
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from data_retrieval.replays import NoReplay, download_replay
from data_retrieval.tables import tables_exist, write_tables

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
PARSER_SCRIPT = ROOT_DIR / "src" / "parser" / "parse_replay.js"
PARSE_TIMEOUT_S = 600


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download and parse the pending matches in our database.")
    parser.add_argument("--db", type=Path, default=DATA_DIR / "matches.db")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "parquet",
                        help="where the Parquet files go (e.g. a shared "
                             "Google Drive folder)")
    parser.add_argument("--replay-dir", type=Path,
                        default=DATA_DIR / "replays",
                        help="where replays are kept while being parsed")
    # Downloads are limited by internet speed, so more workers don't
    # download faster. 2 lets one match parse while the next downloads.
    parser.add_argument("--workers", type=int, default=2,
                        help="matches to process at the same time")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many matches (for testing)")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="give up on a failed match after this many tries")
    return parser.parse_args()


# ---------------------------------------------------------------- database

def reset_interrupted(connection):
    """Matches left in_progress (the script was stopped while working on
    them) go back to pending, and that try doesn't count as an attempt."""
    connection.execute(
        """UPDATE matches SET status = 'pending', attempts = attempts - 1
           WHERE status = 'in_progress'""")
    connection.commit()


def claim_next_match(connection, max_attempts):
    """Mark the earliest match that still needs work as in_progress and
    return its id, or None if there's nothing left. Pending matches go
    first; failed ones are only retried once no pending matches are left."""
    row = connection.execute(
        """SELECT match_id FROM matches
           WHERE status = 'pending'
              OR (status = 'failed' AND attempts < ?)
           ORDER BY status = 'failed', start_time LIMIT 1""",
        (max_attempts,)).fetchone()
    if row is None:
        return None

    match_id = row[0]
    connection.execute(
        """UPDATE matches SET status = 'in_progress', attempts = attempts + 1
           WHERE match_id = ?""",
        (match_id,))
    connection.commit()
    return match_id


def save_result(connection, match_id, status, error):
    connection.execute(
        "UPDATE matches SET status = ?, error = ? WHERE match_id = ?",
        (status, error, match_id))
    connection.commit()


def count_by_status(connection):
    return dict(connection.execute(
        "SELECT status, COUNT(*) FROM matches GROUP BY status"))


# ---------------------------------------------------------------- one match

def run_parser(replay_path, json_path):
    result = subprocess.run(
        ["node", str(PARSER_SCRIPT), str(replay_path), str(json_path)],
        capture_output=True, text=True, timeout=PARSE_TIMEOUT_S)
    if result.returncode != 0:
        last_lines = result.stderr.strip().splitlines()[-3:]
        raise RuntimeError("parser failed: " + " | ".join(last_lines))


def remove_leftover_files(replay_dir):
    """Delete replays and parser output left behind by a run that was
    stopped partway through a match."""
    for pattern in ("*.dem", "*.compressed", "*.json"):
        for path in replay_dir.glob(pattern):
            path.unlink(missing_ok=True)


def process_match(match_id, out_dir, replay_dir):
    """Do all the work for one match. Returns (status, error message).
    Runs in a worker thread, so it never touches the database."""
    if tables_exist(out_dir, match_id):
        return "complete", None  # already done (e.g. by an earlier run)

    replay_path = replay_dir / f"{match_id}.dem"
    json_path = replay_dir / f"{match_id}.json"
    try:
        download_replay(match_id, replay_path)
        run_parser(replay_path, json_path)
        write_tables(json_path, out_dir, match_id)
        return "complete", None
    except NoReplay as error:
        return "no_replay", str(error)
    except Exception as error:
        return "failed", f"{type(error).__name__}: {error}"
    finally:
        replay_path.unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)


# ---------------------------------------------------------------- main loop

def process_all(connection, pool, args):
    """Hand matches to the workers until we hit --limit or run out."""
    started = 0
    running = {}  # future -> match_id

    while True:
        # Keep every worker busy.
        while len(running) < args.workers and (
                args.limit is None or started < args.limit):
            match_id = claim_next_match(connection, args.max_attempts)
            if match_id is None:
                break
            future = pool.submit(process_match, match_id, args.out_dir,
                                 args.replay_dir)
            running[future] = match_id
            started += 1

        if not running:
            return

        # Wait for at least one match to finish, then record it.
        finished, _ = wait(running, return_when=FIRST_COMPLETED)
        for future in finished:
            match_id = running.pop(future)
            status, error = future.result()
            save_result(connection, match_id, status, error)
            print(f"{match_id}: {status}" + (f" ({error})" if error else ""))


def stop_now(connection, replay_dir):
    """Ctrl+C: put the running matches back to pending, delete their
    half-downloaded replays and exit right away."""
    reset_interrupted(connection)
    remove_leftover_files(replay_dir)
    print(f"\nStopped. Running matches were reset to pending: "
          f"{count_by_status(connection)}", flush=True)
    # A normal exit would wait for the worker threads to finish their
    # downloads. os._exit skips that and quits immediately.
    os._exit(130)


def main():
    args = parse_args()
    args.replay_dir.mkdir(parents=True, exist_ok=True)
    remove_leftover_files(args.replay_dir)
    connection = sqlite3.connect(args.db)
    reset_interrupted(connection)
    print(f"Starting: {count_by_status(connection)}")

    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        process_all(connection, pool, args)
    except KeyboardInterrupt:
        stop_now(connection, args.replay_dir)
    pool.shutdown()

    print(f"Done: {count_by_status(connection)}")
    connection.close()


if __name__ == "__main__":
    main()
