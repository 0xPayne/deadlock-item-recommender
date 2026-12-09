# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Find matches that have a replay and save their ids to a CSV. About the
same number of matches is taken from every hour, so they are spread evenly
over the date range.

Example:
    uv run python src/data_retrieval/find_matches.py \
        --start 2026-11-06 --end 2026-11-25 --max-matches 10000 --min-badge 91
"""
import argparse
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data_retrieval.common import DATA_DIR, get_json, write_csv

API_URL = "https://api.deadlock-api.com/v1/matches/metadata"
PAGE_SIZE = 10000
CSV_COLUMNS = ["match_id", "start_time", "average_badge",
               "duration_s", "winning_team", "match_mode"]


def parse_args():
    parser = argparse.ArgumentParser(description="Find match ids with a replay.")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD (UTC)")
    parser.add_argument("--end", required=True, help="stop before this day (UTC)")
    parser.add_argument("--max-matches", type=int, required=True)
    # Badge = tier x 10 + subtier, see https://api.deadlock-api.com/v1/assets/ranks
    parser.add_argument("--min-badge", type=int, default=0,
                        help="lowest average rank, e.g. 91 = Phantom 1")
    parser.add_argument("--window-hours", type=int, default=1)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "match_ids.csv")
    return parser.parse_args()


def to_utc_date(text):
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def make_windows(start, end, hours):
    """Split start..end into (window_start, window_end) pairs."""
    windows = []
    while start < end:
        window_end = min(start + timedelta(hours=hours), end)
        windows.append((start, window_end))
        start = window_end
    return windows


def spread_out(windows, max_matches):
    """With fewer matches wanted than windows, keep evenly spaced windows."""
    if max_matches >= len(windows):
        return windows
    step = len(windows) / max_matches
    return [windows[int(i * step)] for i in range(max_matches)]


def fetch_page(window_start, window_end, min_badge, min_match_id):
    return get_json(API_URL, {
        "game_mode": "normal",
        "min_unix_timestamp": int(window_start.timestamp()),
        "max_unix_timestamp": int(window_end.timestamp()),
        "min_average_badge": min_badge,
        "min_duration_s": 900,  # skip early surrenders and remakes
        "min_match_id": min_match_id,
        "extra_match_columns": "demo_processed",
        "order_by": "match_id",
        "order_direction": "asc",
        "limit": PAGE_SIZE,
    })


def collect_from_window(window_start, window_end, min_badge, quota, matches):
    """Add up to quota new matches with a replay to matches. Returns how many."""
    found = 0
    min_match_id = None
    while found < quota:
        rows = fetch_page(window_start, window_end, min_badge, min_match_id)
        for row in rows:
            if row["demo_processed"] == 1 and row["match_id"] not in matches:
                matches[row["match_id"]] = row
                found += 1
                if found == quota:
                    break
        if len(rows) < PAGE_SIZE:  # last page of this window
            break
        min_match_id = rows[-1]["match_id"] + 1
    return found


def main():
    args = parse_args()
    if args.max_matches < 1:
        raise SystemExit("--max-matches must be at least 1")
    windows = make_windows(to_utc_date(args.start), to_utc_date(args.end),
                           args.window_hours)
    if not windows:
        raise SystemExit("--end must be a later day than --start")
    windows = spread_out(windows, args.max_matches)

    matches = {}
    for i, (window_start, window_end) in enumerate(windows):
        # Split what's still needed evenly over the windows that are left
        quota = math.ceil((args.max_matches - len(matches)) / (len(windows) - i))
        if quota == 0:
            break
        found = collect_from_window(window_start, window_end, args.min_badge,
                                    quota, matches)
        print(f"{window_start:%Y-%m-%d %H:%M}  +{found}  (total {len(matches)})")

    write_csv(args.out, list(matches.values()), CSV_COLUMNS, line_ending="\r\n")
    print(f"Wrote {len(matches)} matches to {args.out}")


if __name__ == "__main__":
    main()
