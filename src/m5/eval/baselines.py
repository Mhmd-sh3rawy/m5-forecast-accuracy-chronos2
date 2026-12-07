from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl

BASELINE_METHODS: tuple[str, ...] = ("last_value", "mean28", "weekly_pattern")


def _future_frame(long_parquet: Path, fut_start_date: date, fut_end_date: date) -> pl.DataFrame:
    series = (
        pl.scan_parquet(long_parquet)
        .select(pl.col("series_id").cast(pl.String))
        .unique()
        .sort("series_id")
        .collect()
    )
    dates = pl.DataFrame(
        {
            "timestamp": [
                fut_start_date + timedelta(days=i)
                for i in range((fut_end_date - fut_start_date).days + 1)
            ]
        }
    )
    return series.join(dates, how="cross").sort(["series_id", "timestamp"])


def make_baseline_predictions(
    long_parquet: Path,
    ctx_end_date: date,
    fut_start_date: date,
    fut_end_date: date,
    method: str,
) -> pl.DataFrame:
    """Build a label-free naive baseline for a forecast window.

    Methods
    -------
    last_value
        Repeat the last observed value for every forecast day.
    mean28
        Repeat the mean of the last 28 observed days.
    weekly_pattern
        Repeat the last seven observed days by weekday (seasonal naive).
    """
    if method not in BASELINE_METHODS:
        raise ValueError(f"Unknown baseline '{method}'; expected one of {BASELINE_METHODS}.")

    fut = _future_frame(long_parquet, fut_start_date, fut_end_date)
    lf = pl.scan_parquet(long_parquet)

    if method == "last_value":
        hist = (
            lf.filter(pl.col("timestamp") <= ctx_end_date)
            .select(pl.col("series_id").cast(pl.String), "timestamp", "target")
            .group_by("series_id")
            .agg(pl.col("target").sort_by("timestamp").last().alias("y_hat"))
            .collect()
        )
        return fut.join(hist, on="series_id", how="left").with_columns(pl.col("y_hat").fill_null(0.0))

    if method == "mean28":
        hist_start = ctx_end_date - timedelta(days=27)
        hist = (
            lf.filter(
                (pl.col("timestamp") >= hist_start) & (pl.col("timestamp") <= ctx_end_date)
            )
            .select(pl.col("series_id").cast(pl.String), "target")
            .group_by("series_id")
            .agg(pl.col("target").mean().alias("y_hat"))
            .collect()
        )
        return fut.join(hist, on="series_id", how="left").with_columns(pl.col("y_hat").fill_null(0.0))

    # weekly_pattern: the last 7 observed days are mapped onto future dates by weekday.
    week_start = ctx_end_date - timedelta(days=6)
    last_week = (
        lf.filter((pl.col("timestamp") >= week_start) & (pl.col("timestamp") <= ctx_end_date))
        .select(
            pl.col("series_id").cast(pl.String),
            ((pl.col("timestamp") - pl.lit(week_start)).dt.total_days()).alias("dow"),
            pl.col("target").alias("y_hat"),
        )
        .collect()
    )
    fut = fut.with_columns(((pl.col("timestamp") - pl.lit(week_start)).dt.total_days() % 7).alias("dow"))
    return (
        fut.join(last_week, on=["series_id", "dow"], how="left")
        .select("series_id", "timestamp", pl.col("y_hat").fill_null(0.0))
        .sort(["series_id", "timestamp"])
    )
