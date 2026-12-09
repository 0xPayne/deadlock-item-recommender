# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Download, parse and save every pending match in data/matches.db, oldest
first. Failed matches are retried after all pending ones.

Ctrl+C stops right away: running matches go back to pending without counting
as an attempt. Run it again to continue where it left off.

Example:
    uv run python src/data_retrieval/process_matches.py --workers 6
"""
import argparse
import os
import sqlite3
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from data_retrieval.common import DATA_DIR, ROOT_DIR
from data_retrieval.replays import NoReplay, download_replay
from data_retrieval.tables import tables_exist, write_tables

PARSER_SCRIPT = ROOT_DIR / "src" / "parser" / "parse_replay.js"
PARSE_TIMEOUT_S = 600


def parse_args():
    parser = argparse.ArgumentParser(description="Process the pending matches.")
    parser.add_argument("--db", type=Path, default=DATA_DIR / "matches.db")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "parquet",
                        help="where the Parquet files go")
    parser.add_argument("--replay-dir", type=Path, default=DATA_DIR / "replays",
                        help="where replays are kept while being parsed")
    parser.add_argument("--workers", type=int, default=2,
                        help="matches to process at the same time")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many matches")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="give up on a failed match after this many tries")
    return parser.parse_args()


# ---------------------------------------------------------------- database

def reset_interrupted(connection):
    """Matches left in_progress go back to pending; that try doesn't count."""
    connection.execute("""UPDATE matches SET status = 'pending', attempts = attempts - 1
                          WHERE status = 'in_progress'""")
    connection.commit()


def claim_next_match(connection, max_attempts):
    """Mark the next match to work on as in_progress and return its id (None
    when nothing is left). Pending matches come before failed ones."""
    row = connection.execute(
        """SELECT match_id FROM matches
           WHERE status = 'pending' OR (status = 'failed' AND attempts < ?)
           ORDER BY status = 'failed', start_time LIMIT 1""",
        (max_attempts,)).fetchone()
    if row is None:
        return None
    connection.execute("""UPDATE matches SET status = 'in_progress',
                          attempts = attempts + 1 WHERE match_id = ?""", row)
    connection.commit()
    return row[0]


def save_result(connection, match_id, status, error):
    connection.execute("UPDATE matches SET status = ?, error = ? WHERE match_id = ?",
                       (status, error, match_id))
    connection.commit()


def count_by_status(connection):
    return dict(connection.execute(
        "SELECT status, COUNT(*) FROM matches GROUP BY status"))


# ---------------------------------------------------------------- one match

def run_parser(replay_path, json_path):
    command = ["node", str(PARSER_SCRIPT), str(replay_path), str(json_path)]
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=PARSE_TIMEOUT_S)
    if result.returncode != 0:
        last_lines = result.stderr.strip().splitlines()[-3:]
        raise RuntimeError("parser failed: " + " | ".join(last_lines))


def remove_leftover_files(replay_dir):
    """Delete replays and parser output left by a run that was stopped."""
    for pattern in ("*.dem", "*.compressed", "*.json"):
        for path in replay_dir.glob(pattern):
            path.unlink(missing_ok=True)


def process_match(match_id, out_dir, replay_dir):
    """Download, parse and save one match. Returns (status, error). Runs in a
    worker thread, so it never touches the database."""
    if tables_exist(out_dir, match_id):
        return "complete", None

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

def reached_limit(started, limit):
    return limit is not None and started >= limit


def process_all(connection, pool, args):
    """Keep every worker busy until --limit is hit or no matches are left."""
    started = 0
    running = {}  # future -> match_id
    while True:
        while len(running) < args.workers and not reached_limit(started, args.limit):
            match_id = claim_next_match(connection, args.max_attempts)
            if match_id is None:
                break
            future = pool.submit(process_match, match_id, args.out_dir, args.replay_dir)
            running[future] = match_id
            started += 1

        if not running:
            return
        finished, _ = wait(running, return_when=FIRST_COMPLETED)
        for future in finished:
            match_id = running.pop(future)
            status, error = future.result()
            save_result(connection, match_id, status, error)
            print(f"{match_id}: {status}" + (f" ({error})" if error else ""))


def stop_now(connection, replay_dir):
    """Ctrl+C: reset the running matches, delete their files and quit."""
    reset_interrupted(connection)
    remove_leftover_files(replay_dir)
    print(f"\nStopped: {count_by_status(connection)}", flush=True)
    # os._exit quits without waiting for the worker threads' downloads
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
