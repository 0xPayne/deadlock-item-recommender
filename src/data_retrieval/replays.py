"""Download and decompress Deadlock replays.

    1. Ask the API for the match's "salts". The response includes demo_url,
       the address of the replay on Valve's servers (or null if there's no
       replay).
    2. Download it. It's named .dem.bz2 but is usually zstd compressed, so we
       check the first bytes of the file to see which format it really is.
    3. Decompress it to <match_id>.dem.
"""
import bz2
import shutil
import time

import requests
import zstandard

SALTS_URL = "https://api.deadlock-api.com/v1/matches/{match_id}/salts"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"  # every zstd file starts with these bytes
BZIP2_MAGIC = b"BZh"  # every bzip2 file starts with these bytes


class NoReplay(Exception):
    """The match has no replay we can download."""


def get_with_retries(url, retries=5, **kwargs):
    """GET a URL, retrying on network errors, 429 (busy) and 5xx errors."""
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=60, **kwargs)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(int(response.headers.get("Retry-After", 2 ** attempt)))
            continue
        return response
    raise RuntimeError(f"{url} still failing after {retries} tries")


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
    """Download in 1 MB chunks so the file never has to fit in memory."""
    response = get_with_retries(url, stream=True)
    if response.status_code == 404:
        raise NoReplay("replay is gone from Valve's servers")
    response.raise_for_status()
    with open(path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)


def decompress(compressed_path, path):
    with open(compressed_path, "rb") as f:
        first_bytes = f.read(4)

    with open(compressed_path, "rb") as source, open(path, "wb") as target:
        if first_bytes.startswith(ZSTD_MAGIC):
            zstandard.ZstdDecompressor().copy_stream(source, target)
        elif first_bytes.startswith(BZIP2_MAGIC):
            shutil.copyfileobj(bz2.BZ2File(source), target)
        else:
            raise ValueError(f"unknown compression, first bytes {first_bytes!r}")


def download_with_retries(url, path, retries=3):
    """Valve's servers sometimes drop the connection partway through a
    download, so start the download over a few times before giving up."""
    for attempt in range(1, retries + 1):
        try:
            download_file(url, path)
            return
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(5)


def download_replay(match_id, path):
    """Download match_id's replay to `path` (a .dem file).
    Raises NoReplay if there isn't one."""
    compressed_path = path.with_suffix(".compressed")
    try:
        download_with_retries(get_demo_url(match_id), compressed_path)
        decompress(compressed_path, path)
    finally:
        compressed_path.unlink(missing_ok=True)
