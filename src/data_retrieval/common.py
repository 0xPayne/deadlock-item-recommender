# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Helpers shared by the data retrieval scripts."""
import csv
import time
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = ROOT_DIR / "assets"


def get_with_retries(url, params=None, stream=False, retries=5):
    """GET a URL, waiting and trying again on network errors, 429 (too many
    requests) and 5xx (server errors)."""
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, stream=stream, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(int(response.headers.get("Retry-After", 2 ** attempt)))
            continue
        return response
    raise RuntimeError(f"{url} still failing after {retries} tries")


def get_json(url, params=None):
    response = get_with_retries(url, params)
    response.raise_for_status()
    return response.json()


def write_csv(path, rows, columns=None, line_ending="\n"):
    """Write a list of dicts to a CSV. Keys not in columns are left out."""
    columns = columns or list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore",
                                lineterminator=line_ending)
        writer.writeheader()
        writer.writerows(rows)
