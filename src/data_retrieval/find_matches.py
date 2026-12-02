"""Find Deadlock match ids that have a processed replay, write them to a CSV.

How it works:
    1. Split the date range into small time windows (1 hour by default).
    2. Ask the API for matches in each window and keep the ones with a
       processed demo, taking about the same number from every window so the
       matches are spread over the whole date range.
    3. Write everything to a CSV file.

Example:
    uv run python src/data_retrieval/find_matches.py \
        --start 2026-11-06 --end 2026-11-25 --max-matches 10000 --min-badge 91

Rank -> Tier conversions: https://api.deadlock-api.com/v1/assets/ranks
Badge = (Tier x 10) + Subtier, where subtier is > 0 and < 7.
"""
import argparse
import csv
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

API_URL = "https://api.deadlock-api.com/v1/matches/metadata"
PAGE_SIZE = 10000
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CSV_COLUMNS = ["match_id", "start_time", "average_badge",
               "duration_s", "winning_team", "match_mode"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find match ids with a processed demo.")
    parser.add_argument("--start", required=True,
                        help="first day, YYYY-MM-DD (UTC)")
    parser.add_argument("--end", required=True,
                        help="stop before this day, YYYY-MM-DD (UTC)")
    parser.add_argument("--max-matches", type=int, required=True)
    parser.add_argument("--min-badge", type=int, default=0,
                        help="rank floor, e.g. 91 = Phantom 1. "
                             "Badge = Tier x 10 + subtier.")
    parser.add_argument("--window-hours", type=int, default=1)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "match_ids.csv")
    return parser.parse_args()


def to_utc_date(text):
    """Turn '2026-11-06' into midnight UTC on that day."""
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def make_windows(start, end, hours):
    """Split start..end into (window_start, window_end) pairs."""
    windows = []
    current = start
    while current < end:
        window_end = min(current + timedelta(hours=hours), end)
        windows.append((current, window_end))
        current = window_end
    return windows


def spread_out(windows, max_matches):
    """If we want fewer matches than there are windows, keep only evenly
    spaced windows (one per match) so the matches still cover the whole
    range."""
    if max_matches >= len(windows):
        return windows
    step = len(windows) / max_matches
    return [windows[int(i * step)] for i in range(max_matches)]


def fetch_page(window_start, window_end, min_badge, min_match_id, retries=5):
    """Make one API request and return the list of matches it gives back.
    Retries when the API is busy (429) or has a server error (5xx).
    """
    params = {
        "game_mode": "normal",
        "min_unix_timestamp": int(window_start.timestamp()),
        "max_unix_timestamp": int(window_end.timestamp()),
        "min_average_badge": min_badge,
        "min_duration_s": 900,              # skip early surrenders / remakes
        "min_match_id": min_match_id,
        "extra_match_columns": "demo_processed",
        "order_by": "match_id",
        "order_direction": "asc",
        "limit": PAGE_SIZE,
    }

    for attempt in range(retries):
        try:
            response = requests.get(API_URL, params=params, timeout=60)
        except requests.RequestException as error:
            wait = 2 ** attempt
            print(f"  network error ({type(error).__name__}), "
                  f"retrying in {wait}s")
            time.sleep(wait)
            continue

        if response.status_code == 200:
            return response.json()

        status = response.status_code
        api_busy_or_broken = status == 429 or status >= 500
        if api_busy_or_broken:
            # Wait as long as the API asks, or 1s, 2s, 4s, ... if it
            # doesn't say.
            wait = int(response.headers.get("Retry-After", 2 ** attempt))
            print(f"  got {response.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue

        response.raise_for_status()

    raise RuntimeError(f"API still failing after {retries} tries")


def collect_from_window(window_start, window_end, min_badge, quota, matches):
    """Add up to `quota` new matches with a processed demo from one window
    into `matches`. Returns how many were added."""
    found = 0
    min_match_id = None

    while found < quota:
        rows = fetch_page(window_start, window_end, min_badge, min_match_id)

        for row in rows:
            has_demo = row["demo_processed"] == 1
            is_new = row["match_id"] not in matches
            if has_demo and is_new:
                matches[row["match_id"]] = row
                found += 1
                if found == quota:
                    break

        # A page with fewer rows than the limit means the window has no
        # more matches.
        if len(rows) < PAGE_SIZE:
            break
        # Otherwise ask for the next page, starting after the last match
        # we saw.
        min_match_id = rows[-1]["match_id"] + 1

    return found


def write_csv(path, matches):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(matches.values())


def main():
    args = parse_args()
    if args.max_matches < 1:
        raise SystemExit("--max-matches must be at least 1")

    windows = make_windows(to_utc_date(args.start), to_utc_date(args.end),
                           args.window_hours)
    if not windows:
        raise SystemExit("--end must be a later day than --start")
    windows = spread_out(windows, args.max_matches)

    print(f"{len(windows)} windows, about "
          f"{math.ceil(args.max_matches / len(windows))} matches each")

    matches = {}

    for i, (window_start, window_end) in enumerate(windows):
        still_needed = args.max_matches - len(matches)
        windows_left = len(windows) - i
        quota = math.ceil(still_needed / windows_left)
        if quota == 0:
            break

        found = collect_from_window(window_start, window_end,
                                    args.min_badge, quota, matches)
        print(f"{window_start:%Y-%m-%d %H:%M}  +{found}  "
              f"(total {len(matches)})")

    write_csv(args.out, matches)
    print(f"Wrote {len(matches)} matches to {args.out}")


if __name__ == "__main__":
    main()
