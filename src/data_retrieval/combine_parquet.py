"""Combine the per-match Parquet files into one file per table.

Step 1, each person combines their own shard:

    data/parquet/purchases/*.parquet  ->  data/parquet/purchases_shard0.parquet
    (same for damage, events and snapshots)

Step 2, one person puts every shard's files in data/parquet/ and merges them:

    data/parquet/purchases_shard*.parquet  ->  data/parquet/purchases.parquet

The per-match files are never changed or deleted. Rows are only stacked,
since a match is only ever in one shard.

Examples:
    uv run python src/data_retrieval/combine_parquet.py --shard 0
    uv run python src/data_retrieval/combine_parquet.py --merge
"""
import argparse
from pathlib import Path

import polars as pl

from data_retrieval.tables import SCHEMAS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine Parquet files into one file per table.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int,
                      help="combine our per-match files into "
                           "<table>_shard<N>.parquet")
    mode.add_argument("--merge", action="store_true",
                      help="merge every <table>_shard*.parquet into "
                           "<table>.parquet")
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--parquet-dir", type=Path,
                        default=DATA_DIR / "parquet")
    return parser.parse_args()


def write_combined(input_glob, out_path):
    """Stream every file matching input_glob into out_path. Streaming keeps
    memory low even for the 300M-row damage table. Writes to a .tmp file
    first, so a crash never leaves a half-written file behind."""
    tmp_path = out_path.with_suffix(".tmp")
    pl.scan_parquet(input_glob).sink_parquet(tmp_path)
    tmp_path.rename(out_path)


def print_summary(path):
    counts = pl.scan_parquet(path).select(
        rows=pl.len(), matches=pl.col("match_id").n_unique()).collect()
    print(f"  {path.name}: {counts['matches'][0]:,} matches, "
          f"{counts['rows'][0]:,} rows")


def check_shard(parquet_dir, shard, num_shards):
    """Stop if any match in our files belongs to a different shard (e.g. the
    wrong --shard was passed)."""
    wrong = (pl.scan_parquet(parquet_dir / "purchases" / "*.parquet")
             .filter(pl.col("match_id") % num_shards != shard)
             .select(pl.col("match_id").n_unique())
             .collect().item())
    if wrong:
        raise SystemExit(f"{wrong} matches don't belong to shard {shard}. "
                         "Is --shard right?")


def combine_shard(parquet_dir, shard, num_shards):
    if not any((parquet_dir / "purchases").glob("*.parquet")):
        raise SystemExit(f"No match files in {parquet_dir / 'purchases'}")
    check_shard(parquet_dir, shard, num_shards)
    for table in SCHEMAS:
        out_path = parquet_dir / f"{table}_shard{shard}.parquet"
        print(f"Combining {table} ...")
        write_combined(parquet_dir / table / "*.parquet", out_path)
        print_summary(out_path)


def merge_shards(parquet_dir, num_shards):
    for table in SCHEMAS:
        shard_paths = [parquet_dir / f"{table}_shard{shard}.parquet"
                       for shard in range(num_shards)]
        missing = [path.name for path in shard_paths if not path.exists()]
        if missing:
            raise SystemExit(f"Missing {', '.join(missing)} in {parquet_dir}")

        out_path = parquet_dir / f"{table}.parquet"
        print(f"Merging {table} ...")
        write_combined(shard_paths, out_path)
        print_summary(out_path)


def main():
    args = parse_args()
    if args.merge:
        merge_shards(args.parquet_dir, args.num_shards)
    else:
        combine_shard(args.parquet_dir, args.shard, args.num_shards)


if __name__ == "__main__":
    main()
