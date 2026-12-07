from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import polars as pl


def iter_series_batches(
    parquet_path: Path,
    batch_col: str = "store_id",
    series_subset: list[str] | None = None,
) -> Iterator[tuple[str, pl.DataFrame]]:
    """Yield (group_key, DataFrame) lazily filtered from a long parquet file."""
    lf = pl.scan_parquet(parquet_path)
    if series_subset is not None:
        lf = lf.filter(pl.col("series_id").cast(pl.String).is_in(series_subset))

    keys = (
        lf.select(pl.col(batch_col).cast(pl.String))
        .unique()
        .sort(batch_col)
        .collect()
        .to_series()
        .to_list()
    )
    for key in keys:
        df = lf.filter(pl.col(batch_col).cast(pl.String) == key).collect()
        yield key, df


def iter_id_chunks(ids: list[str], chunk_size: int) -> Iterator[list[str]]:
    for i in range(0, len(ids), chunk_size):
        yield ids[i : i + chunk_size]
