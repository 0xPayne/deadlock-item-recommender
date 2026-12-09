# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Download a match's replay from Valve's servers and decompress it."""
import bz2
import shutil
import time

import requests
import zstandard

from data_retrieval.common import get_with_retries

SALTS_URL = "https://api.deadlock-api.com/v1/matches/{match_id}/salts"
ZSTD_START = b"\x28\xb5\x2f\xfd"  # first bytes of every zstd file
BZIP2_START = b"BZh"              # first bytes of every bzip2 file

# Give up (and retry the match later) if a download is still averaging under
# MIN_SPEED_MB_S after SLOW_CHECK_AFTER_S seconds.
MIN_SPEED_MB_S = 5
SLOW_CHECK_AFTER_S = 30


class NoReplay(Exception):
    """The match has no replay we can download."""


class SlowDownload(Exception):
    """The replay server is too slow, so we skipped it for now."""


def get_demo_url(match_id):
    response = get_with_retries(SALTS_URL.format(match_id=match_id))
    if response.status_code == 404:
        raise NoReplay("no salts for this match")
    response.raise_for_status()
    demo_url = response.json().get("demo_url")
    if demo_url is None:
        raise NoReplay("API has no demo_url")
    return demo_url


def download_file(url, path):
    """Download in 1 MB chunks, giving up if the server is too slow."""
    response = get_with_retries(url, stream=True)
    if response.status_code == 404:
        raise NoReplay("replay is gone from Valve's servers")
    response.raise_for_status()

    start_time = time.time()
    downloaded = 0
    with open(path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            elapsed = time.time() - start_time
            speed_mb_s = downloaded / 1_000_000 / elapsed
            if elapsed > SLOW_CHECK_AFTER_S and speed_mb_s < MIN_SPEED_MB_S:
                response.close()
                raise SlowDownload(f"server too slow ({speed_mb_s:.1f} MB/s)")


def download_with_retries(url, path, retries=3):
    """Valve's servers sometimes drop the connection partway, so start over
    a few times before giving up."""
    for attempt in range(1, retries + 1):
        try:
            return download_file(url, path)
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(5)


def decompress(compressed_path, path):
    """Replays are named .bz2 but are usually zstd, so check the first bytes."""
    with open(compressed_path, "rb") as source, open(path, "wb") as target:
        first_bytes = source.read(4)
        source.seek(0)
        if first_bytes.startswith(ZSTD_START):
            zstandard.ZstdDecompressor().copy_stream(source, target)
        elif first_bytes.startswith(BZIP2_START):
            shutil.copyfileobj(bz2.BZ2File(source), target)
        else:
            raise ValueError(f"unknown compression, first bytes {first_bytes!r}")


def download_replay(match_id, path):
    """Download match_id's replay to path (a .dem file)."""
    compressed_path = path.with_suffix(".compressed")
    try:
        download_with_retries(get_demo_url(match_id), compressed_path)
        decompress(compressed_path, path)
    finally:
        compressed_path.unlink(missing_ok=True)
