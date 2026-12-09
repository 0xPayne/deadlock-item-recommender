# CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

"""Combine the per-match Parquet files into one file per table. The
per-match files are never changed.

    --shard N   data/parquet/<table>/*.parquet     -> <table>_shardN.parquet
    --merge     data/parquet/<table>_shard*.parquet -> <table>.parquet

Examples:
    uv run python src/data_retrieval/combine_parquet.py --shard 0
    uv run python src/data_retrieval/combine_parquet.py --merge
"""
import argparse
from pathlib import Path

import polars as pl

from data_retrieval.common import DATA_DIR
from data_retrieval.tables import SCHEMAS


def parse_args():
    parser = argparse.ArgumentParser(description="Combine Parquet files per table.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int, help="combine our per-match files")
    mode.add_argument("--merge", action="store_true", help="merge every shard's files")
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--parquet-dir", type=Path, default=DATA_DIR / "parquet")
    return parser.parse_args()


def write_combined(inputs, out_path):
    """Stream the inputs into out_path (so memory stays low), via a .tmp file
    so a crash never leaves a half-written file."""
    tmp_path = out_path.with_suffix(".tmp")
    pl.scan_parquet(inputs).sink_parquet(tmp_path)
    tmp_path.rename(out_path)
    counts = pl.scan_parquet(out_path).select(
        rows=pl.len(), matches=pl.col("match_id").n_unique()).collect()
    print(f"  {out_path.name}: {counts['matches'][0]:,} matches, "
          f"{counts['rows'][0]:,} rows")


def combine_shard(parquet_dir, shard, num_shards):
    match_files = parquet_dir / "purchases" / "*.parquet"
    if not any((parquet_dir / "purchases").glob("*.parquet")):
        raise SystemExit(f"No match files in {parquet_dir / 'purchases'}")
    wrong_shard = (pl.scan_parquet(match_files)
                   .filter(pl.col("match_id") % num_shards != shard)
                   .select(pl.col("match_id").n_unique())
                   .collect().item())
    if wrong_shard:
        raise SystemExit(f"{wrong_shard} matches don't belong to shard {shard}. "
                         "Is --shard right?")

    for table in SCHEMAS:
        write_combined(parquet_dir / table / "*.parquet",
                       parquet_dir / f"{table}_shard{shard}.parquet")


def merge_shards(parquet_dir, num_shards):
    for table in SCHEMAS:
        shard_paths = [parquet_dir / f"{table}_shard{shard}.parquet"
                       for shard in range(num_shards)]
        missing = [path.name for path in shard_paths if not path.exists()]
        if missing:
            raise SystemExit(f"Missing {', '.join(missing)} in {parquet_dir}")
        write_combined(shard_paths, parquet_dir / f"{table}.parquet")


def main():
    args = parse_args()
    if args.merge:
        merge_shards(args.parquet_dir, args.num_shards)
    else:
        combine_shard(args.parquet_dir, args.shard, args.num_shards)


if __name__ == "__main__":
    main()
