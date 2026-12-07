from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from m5.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_CLIP: tuple[float, float] = (0.5, 2.0)


def _forecast_bounds(predictions: pl.DataFrame) -> tuple[date, date]:
    bounds = predictions.select(
        pl.col("timestamp").min().alias("start"), pl.col("timestamp").max().alias("end")
    ).row(0)
    start, end = bounds
    if start is None or end is None:
        raise ValueError("Predictions frame is empty.")
    return start, end


def fit_persistence_calibration(
    long_parquet: Path,
    predictions: pl.DataFrame,
    scope: str = "global",
    history_days: int = 28,
    shrink: float = 25.0,
    clip: tuple[float, float] = DEFAULT_CLIP,
) -> dict[str, Any]:
    """Fit a label-free level correction from the last observed window.

    The assumption is forecast normalization: the next ``history_days`` days have,
    per series, the same total as the preceding ``history_days`` days. The model's
    own 28-day forecast total is compared with that recent observed total. This
    corrects the foundation model's strong regression to the global mean and needs
    no future labels.

    ``scope='global'`` applies one factor to every series. ``scope='series'`` uses a
    per-series factor with additive shrinkage (``shrink`` units) toward 1.0.
    """
    if scope not in ("global", "series"):
        raise ValueError(f"Unsupported scope '{scope}'; expected 'global' or 'series'.")

    fut_start, fut_end = _forecast_bounds(predictions)
    hist_end = fut_start - timedelta(days=1)
    hist_start = hist_end - timedelta(days=history_days - 1)

    preds = predictions.select(
        pl.col("series_id").cast(pl.String), "timestamp", pl.col("y_hat").cast(pl.Float64)
    )
    observed = (
        pl.scan_parquet(long_parquet)
        .filter((pl.col("timestamp") >= hist_start) & (pl.col("timestamp") <= hist_end))
        .select(pl.col("series_id").cast(pl.String), pl.col("target").cast(pl.Float64))
        .group_by("series_id")
        .agg(pl.col("target").sum().alias("observed_total"))
        .collect()
    )
    forecast = (
        preds.filter((pl.col("timestamp") >= fut_start) & (pl.col("timestamp") <= fut_end))
        .group_by("series_id")
        .agg(pl.col("y_hat").sum().alias("forecast_total"))
    )
    per_series = forecast.join(observed, on="series_id", how="left").with_columns(
        pl.col("observed_total").fill_null(0.0)
    )

    observed_sum = float(per_series["observed_total"].sum())
    forecast_sum = float(per_series["forecast_total"].sum())
    if forecast_sum <= 0:
        raise ValueError("Forecast total is non-positive; cannot fit calibration.")
    global_factor = observed_sum / forecast_sum

    cal: dict[str, Any] = {
        "method": "persistence",
        "scope": scope,
        "global_factor": round(global_factor, 8),
        "shrink": float(shrink),
        "clip": [float(clip[0]), float(clip[1])],
        "history_days": int(history_days),
        "history_start": hist_start.isoformat(),
        "history_end": hist_end.isoformat(),
        "forecast_start": fut_start.isoformat(),
        "forecast_end": fut_end.isoformat(),
        "n_series": int(per_series.height),
        "observed_total": observed_sum,
        "forecast_total": forecast_sum,
    }

    if scope == "series":
        factors = per_series.with_columns(
            pl.when(pl.col("forecast_total") > 0)
            .then((pl.col("observed_total") + shrink) / (pl.col("forecast_total") + shrink))
            .otherwise(1.0)
            .clip(clip[0], clip[1])
            .alias("factor")
        )
        cal["series_factors"] = {
            str(row["series_id"]): round(float(row["factor"]), 8)
            for row in factors.select("series_id", "factor").iter_rows(named=True)
        }

    log.info(
        "Fitted %s persistence calibration: factor=%.4f over %d series (%s..%s vs %s..%s)",
        scope,
        global_factor,
        per_series.height,
        hist_start,
        hist_end,
        fut_start,
        fut_end,
    )
    return cal


def _forecast_value_cols(predictions: pl.DataFrame) -> list[str]:
    return ["y_hat"] + [c for c in predictions.columns if c.startswith("q_")]


def load_actuals(long_parquet: Path, start: date, end: date) -> pl.DataFrame:
    """Load observed targets for a window as (series_id, timestamp, target)."""
    return (
        pl.scan_parquet(long_parquet)
        .filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
        .select(
            pl.col("series_id").cast(pl.String),
            pl.col("timestamp").cast(pl.Date),
            pl.col("target").cast(pl.Float64),
        )
        .collect()
        .drop_nulls("target")
    )


def fit_labeled_calibration(
    predictions: pl.DataFrame,
    actuals: pl.DataFrame,
    scope: str = "global",
    weekday: bool = False,
    horizon: bool = False,
    shrink: float = 25.0,
    clip: tuple[float, float] = DEFAULT_CLIP,
) -> dict[str, Any]:
    """Fit a calibration on a labelled window (e.g. the validation split).

    Components are multiplicative and each is normalised so its
    prediction-mass-weighted mean is 1 over the fit window, which keeps the global
    level correction intact:

    * ``global_factor`` — overall actual / forecast ratio.
    * ``weekday_factors`` — per day-of-week residual (optional).
    * ``horizon_factors`` — per forecast-horizon residual (optional).
    * ``series_factors`` — shrunk per-series ratio, clipped (``scope='series'``).
    """
    if scope not in ("global", "series"):
        raise ValueError(f"Unsupported scope '{scope}'; expected 'global' or 'series'.")

    preds = predictions.select(
        pl.col("series_id").cast(pl.String),
        pl.col("timestamp").cast(pl.Date),
        pl.col("y_hat").cast(pl.Float64),
    )
    acts = actuals.select(
        pl.col("series_id").cast(pl.String),
        pl.col("timestamp").cast(pl.Date),
        pl.col("target").cast(pl.Float64),
    )
    fit = preds.join(acts, on=["series_id", "timestamp"], how="inner").drop_nulls(["target", "y_hat"])
    if fit.height == 0:
        raise ValueError("No overlapping (series, date) rows between predictions and actuals.")

    forecast_start = fit["timestamp"].min()
    forecast_end = fit["timestamp"].max()
    observed_total = float(fit["target"].sum())
    forecast_total = float(fit["y_hat"].sum())
    if forecast_total <= 0:
        raise ValueError("Forecast total is non-positive; cannot fit calibration.")
    global_factor = observed_total / forecast_total

    cal: dict[str, Any] = {
        "method": "labeled",
        "scope": scope,
        "global_factor": round(global_factor, 8),
        "shrink": float(shrink),
        "clip": [float(clip[0]), float(clip[1])],
        "forecast_start": forecast_start.isoformat(),
        "forecast_end": forecast_end.isoformat(),
        "n_series": int(fit["series_id"].n_unique()),
        "n_rows": int(fit.height),
        "observed_total": observed_total,
        "forecast_total": forecast_total,
        "weekday": bool(weekday),
        "horizon": bool(horizon),
    }

    if weekday:
        g = (
            fit.with_columns(pl.col("timestamp").dt.weekday().cast(pl.Int64).alias("dow"))
            .group_by("dow")
            .agg(pl.col("target").sum().alias("y"), pl.col("y_hat").sum().alias("f"))
            .with_columns((pl.col("y") / pl.col("f")).alias("ratio"))
        )
        mass = float(g["f"].sum())
        mean_w = float((g["f"] * g["ratio"]).sum()) / mass if mass > 0 else 1.0
        g = g.with_columns((pl.col("ratio") / mean_w).alias("factor"))
        cal["weekday_factors"] = {
            str(int(row["dow"])): round(float(row["factor"]), 8)
            for row in g.select("dow", "factor").iter_rows(named=True)
        }

    if horizon:
        g = (
            fit.with_columns(
                ((pl.col("timestamp") - pl.lit(forecast_start).cast(pl.Date)).dt.total_days() + 1)
                .cast(pl.Int64)
                .alias("h")
            )
            .group_by("h")
            .agg(pl.col("target").sum().alias("y"), pl.col("y_hat").sum().alias("f"))
            .with_columns((pl.col("y") / pl.col("f")).alias("ratio"))
        )
        mass = float(g["f"].sum())
        mean_w = float((g["f"] * g["ratio"]).sum()) / mass if mass > 0 else 1.0
        g = g.with_columns((pl.col("ratio") / mean_w).alias("factor"))
        cal["horizon_factors"] = {
            str(int(row["h"])): round(float(row["factor"]), 8)
            for row in g.select("h", "factor").iter_rows(named=True)
        }

    if scope == "series":
        per = fit.group_by("series_id").agg(
            pl.col("target").sum().alias("observed_total"),
            pl.col("y_hat").sum().alias("forecast_total"),
        )
        per = per.with_columns(
            pl.when(pl.col("forecast_total") > 0)
            .then((pl.col("observed_total") + shrink) / (pl.col("forecast_total") + shrink))
            .otherwise(1.0)
            .clip(clip[0], clip[1])
            .alias("factor")
        )
        mass = float(per["forecast_total"].sum())
        mean_w = float((per["forecast_total"] * per["factor"]).sum()) / mass if mass > 0 else 1.0
        per = per.with_columns((pl.col("factor") / mean_w).alias("factor"))
        cal["series_factors"] = {
            str(row["series_id"]): round(float(row["factor"]), 8)
            for row in per.select("series_id", "factor").iter_rows(named=True)
        }

    log.info(
        "Fitted labeled calibration (%s): global=%.4f weekday=%s horizon=%s over %d rows (%s..%s)",
        scope,
        global_factor,
        weekday,
        horizon,
        fit.height,
        forecast_start,
        forecast_end,
    )
    return cal


def apply_calibration(predictions: pl.DataFrame, cal: dict[str, Any]) -> pl.DataFrame:
    """Apply a calibration dict to ``y_hat`` and every ``q_*`` column, clipped at 0."""
    method = cal.get("method")
    if method not in ("persistence", "labeled"):
        raise ValueError(f"Unsupported calibration method: {method!r}")

    scope = cal["scope"]
    lo, hi = cal.get("clip", DEFAULT_CLIP)
    value_cols = _forecast_value_cols(predictions)

    if method == "labeled":
        out = predictions.with_columns(pl.col("series_id").cast(pl.String))
        factor_expr = pl.lit(float(cal["global_factor"]))

        weekday_factors = cal.get("weekday_factors")
        if weekday_factors:
            mapping = pl.DataFrame(
                {
                    "dow": pl.Series([int(k) for k in weekday_factors], dtype=pl.Int64),
                    "wf": pl.Series([float(v) for v in weekday_factors.values()], dtype=pl.Float64),
                }
            )
            out = out.with_columns(pl.col("timestamp").cast(pl.Date).dt.weekday().cast(pl.Int64).alias("_dow"))
            out = out.join(mapping, left_on="_dow", right_on="dow", how="left").with_columns(
                pl.col("wf").fill_null(1.0)
            )
            factor_expr = factor_expr * pl.col("wf")

        horizon_factors = cal.get("horizon_factors")
        if horizon_factors:
            start = date.fromisoformat(cal["forecast_start"])
            mapping = pl.DataFrame(
                {
                    "h": pl.Series([int(k) for k in horizon_factors], dtype=pl.Int64),
                    "hf": pl.Series([float(v) for v in horizon_factors.values()], dtype=pl.Float64),
                }
            )
            out = out.with_columns(
                ((pl.col("timestamp").cast(pl.Date) - pl.lit(start).cast(pl.Date)).dt.total_days() + 1)
                .cast(pl.Int64)
                .alias("_h")
            )
            out = out.join(mapping, left_on="_h", right_on="h", how="left").with_columns(
                pl.col("hf").fill_null(1.0)
            )
            factor_expr = factor_expr * pl.col("hf")

        series_factors = cal.get("series_factors")
        if series_factors:
            mapping = pl.DataFrame(
                {
                    "series_id": pl.Series(list(series_factors.keys()), dtype=pl.String),
                    "sf": pl.Series([float(v) for v in series_factors.values()], dtype=pl.Float64),
                }
            )
            out = out.join(mapping, on="series_id", how="left").with_columns(pl.col("sf").fill_null(1.0))
            factor_expr = factor_expr * pl.col("sf")

        out = out.with_columns([(pl.col(c) * factor_expr).clip(0.0, None).alias(c) for c in value_cols])
        drop_cols = [c for c in ("wf", "hf", "sf", "_dow", "_h", "dow", "h") if c in out.columns]
        return out.drop(drop_cols)

    if scope == "global":
        factor = float(cal["global_factor"])
        out = predictions.with_columns([(pl.col(c) * factor).clip(0.0, None).alias(c) for c in value_cols])
    elif scope == "series":
        raw = cal.get("series_factors", {})
        factors = pl.DataFrame(
            {"series_id": list(raw.keys()), "factor": [float(v) for v in raw.values()]},
            schema={"series_id": pl.String, "factor": pl.Float64},
        )
        out = (
            predictions.with_columns(pl.col("series_id").cast(pl.String))
            .join(factors, on="series_id", how="left")
            .with_columns(pl.col("factor").fill_null(1.0).clip(lo, hi))
            .with_columns([(pl.col(c) * pl.col("factor")).clip(0.0, None).alias(c) for c in value_cols])
            .drop("factor")
        )
    else:
        raise ValueError(f"Unsupported scope: {scope!r}")

    return out


def save_calibration(cal: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    return path


def load_calibration(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def calibration_summary(cal: dict[str, Any]) -> str:
    """One-line human-readable summary for logs/reports."""
    base = (
        f"{cal['method']}/{cal['scope']} factor={cal['global_factor']:.4f} "
        f"shrink={cal.get('shrink')} clip={cal.get('clip')}"
    )
    if cal["scope"] == "series":
        base += f" n_series={len(cal.get('series_factors', {}))}"
    if cal.get("weekday"):
        base += " weekday"
    if cal.get("horizon"):
        base += " horizon"
    return base
