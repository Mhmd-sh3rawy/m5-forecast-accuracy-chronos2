from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl

from m5.utils.logging import get_logger

log = get_logger(__name__)

FORECAST_DAYS = 28


def _id_template(
    series_ids: list[str],
    sample_submission: Path | None,
    id_suffix: str | None,
) -> pl.DataFrame:
    if sample_submission is not None:
        if not sample_submission.exists():
            raise FileNotFoundError(f"Missing sample submission: {sample_submission}")
        sample = pl.read_csv(sample_submission, infer_schema_length=0)
        if "id" not in sample.columns:
            raise ValueError(f"{sample_submission} has no 'id' column.")
        suffixes = [id_suffix] if id_suffix else ["_validation", "_evaluation"]
        pattern = "(" + "|".join(suffixes) + ")$"
        ids = sample.filter(pl.col("id").str.contains(pattern)).select("id").with_columns(
            pl.col("id").str.replace(r"_(validation|evaluation)$", "").alias("series_id")
        )
        missing = sorted(set(series_ids) - set(ids["series_id"].to_list()))
        if missing:
            raise ValueError(f"{len(missing)} prediction series are absent from the template, e.g. {missing[:3]}")
        return ids

    if not id_suffix:
        raise ValueError("Either sample_submission or id_suffix is required to build submission ids.")
    return (
        pl.DataFrame({"series_id": sorted(series_ids)})
        .with_columns((pl.col("series_id") + id_suffix).alias("id"))
        .select("series_id", "id")
    )


def write_submission(
    predictions: pl.DataFrame,
    out_csv: Path,
    sample_submission: Path | None = None,
    id_suffix: str | None = None,
) -> Path:
    """Write M5 wide submission format (id, F1..F28) from long predictions."""
    required = {"series_id", "timestamp", "y_hat"}
    missing_cols = required - set(predictions.columns)
    if missing_cols:
        raise ValueError(f"Predictions missing columns: {sorted(missing_cols)}")

    preds = predictions.select(
        pl.col("series_id").cast(pl.String),
        pl.col("timestamp").cast(pl.Date),
        pl.col("y_hat").cast(pl.Float64),
    ).with_columns(pl.col("y_hat").clip(0.0, None).round(3))

    if preds.filter(pl.col("y_hat").is_null() | pl.col("y_hat").is_nan()).height:
        raise ValueError("Predictions contain null/NaN y_hat values.")
    dupes = preds.group_by("series_id", "timestamp").len().filter(pl.col("len") > 1)
    if dupes.height:
        raise ValueError(f"Duplicate (series_id, timestamp) rows: {dupes.height}")

    dates = preds["timestamp"].unique().sort().to_list()
    if len(dates) != FORECAST_DAYS:
        raise ValueError(f"Expected {FORECAST_DAYS} forecast dates, found {len(dates)}.")
    expected = [dates[0] + timedelta(days=i) for i in range(FORECAST_DAYS)]
    if dates != expected:
        raise ValueError(f"Forecast dates are not contiguous: {dates[0]}..{dates[-1]}")

    counts = preds.group_by("series_id").len()
    bad = counts.filter(pl.col("len") != FORECAST_DAYS)
    if bad.height:
        raise ValueError(f"{bad.height} series do not have {FORECAST_DAYS} rows.")

    template = _id_template(preds["series_id"].unique().to_list(), sample_submission, id_suffix)
    wide = preds.pivot(on="timestamp", index="series_id", values="y_hat", aggregate_function="first")
    date_cols = sorted(
        [c for c in wide.columns if c != "series_id"],
        key=lambda value: date.fromisoformat(str(value)),
    )
    if len(date_cols) != FORECAST_DAYS:
        raise ValueError(f"Pivot produced {len(date_cols)} date columns.")
    rename = {c: f"F{i}" for i, c in enumerate(date_cols, start=1)}
    wide = wide.rename(rename)
    f_cols = [f"F{i}" for i in range(1, FORECAST_DAYS + 1)]

    out = template.join(wide, on="series_id", how="left")
    missing_rows = out.filter(pl.any_horizontal([pl.col(c).is_null() for c in f_cols]))
    if missing_rows.height:
        raise ValueError(f"{missing_rows.height} submission rows are missing forecasts.")
    out = out.select(["id"] + f_cols)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(out_csv)
    log.info("Wrote submission %s (%d rows x %d forecast days)", out_csv, out.height, FORECAST_DAYS)
    return out_csv
