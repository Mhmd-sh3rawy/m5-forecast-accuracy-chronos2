from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from m5.data.splits import resolve_d_to_date
from m5.eval.metrics import compute_segment_metrics, compute_wape_and_bias
from m5.eval.wrmsse import META_COLS, compute_level_wrmsse
from m5.utils.logging import get_logger

log = get_logger(__name__)


def _plot_per_level(per_level: pl.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(per_level["level"].to_list(), per_level["wrmsse"].to_list(), color="#2563eb")
    ax.set_ylabel("WRMSSE")
    ax.set_title("WRMSSE by Hierarchy Level")
    ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_horizon_error(eval_df: pl.DataFrame, out_path: Path) -> None:
    by_day = (
        eval_df.with_columns(
            (pl.col("timestamp").rank("dense").over("series_id")).alias("horizon_day"),
            (pl.col("target") - pl.col("y_hat")).abs().alias("abs_err"),
        )
        .group_by("horizon_day")
        .agg((pl.col("abs_err").sum() / pl.col("target").abs().sum()).alias("wape"))
        .sort("horizon_day")
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(by_day["horizon_day"].to_list(), by_day["wape"].to_list(), marker="o", linewidth=1.8)
    ax.set_xlabel("Forecast Horizon Day")
    ax.set_ylabel("WAPE")
    ax.set_title("Error by Forecast Horizon Day")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sample_series(eval_df: pl.DataFrame, n_series: int, out_path: Path) -> None:
    top_ids = (
        eval_df.group_by("series_id")
        .agg(pl.col("target").sum().alias("tot"))
        .sort("tot", descending=True)
        .head(n_series)["series_id"]
        .to_list()
    )
    n = len(top_ids)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.4 * max(n, 1)), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, sid in zip(axes, top_ids):
        sub = eval_df.filter(pl.col("series_id") == sid).sort("timestamp")
        ts = sub["timestamp"].to_list()
        ax.plot(ts, sub["target"].to_list(), label="Actual", color="#111827")
        ax.plot(ts, sub["y_hat"].to_list(), label="Forecast", color="#2563eb", linestyle="--")
        if "q_0.1" in sub.columns and "q_0.9" in sub.columns:
            ax.fill_between(ts, sub["q_0.1"].to_list(), sub["q_0.9"].to_list(), color="#93c5fd", alpha=0.35)
        ax.set_title(str(sid), fontsize=9)
        ax.legend(loc="upper right", fontsize=8)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _upsert_csv(path: Path, new: pl.DataFrame, keys: list[str]) -> None:
    """Merge a metrics row set into an existing CSV, replacing rows with the same keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = new.columns
    if path.exists() and path.stat().st_size > 0:
        old = pl.read_csv(path, try_parse_dates=True)
        for col in cols:
            if col not in old.columns:
                old = old.with_columns(pl.lit(None).alias(col))
        old = old.select(cols)
        old = old.join(new.select(keys).unique(), on=keys, how="anti")
        out = pl.concat([old, new], how="vertical_relaxed").sort(keys)
    else:
        out = new
    out.write_csv(path)


def evaluate_predictions(
    long_parquet: Path,
    calendar_parquet: Path,
    pred_parquet: Path,
    metrics_dir: Path,
    plots_dir: Path,
    model_name: str,
    split: str = "test",
    train_cutoff_d: int = 1885,
    val_end_d: int = 1913,
    test_end_d: int = 1941,
    intermittent_threshold: float = 0.5,
    sample_plot_series: int = 6,
    overwrite: bool = True,
) -> Path:
    """Evaluate predictions on a split and upsert results.csv / per_level.csv / per_segment.csv.

    ``overwrite=False`` skips evaluation only when the (model, split) row already exists.
    Plots are written under ``plots_dir / model_name`` so multiple models can coexist.
    """
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_csv = metrics_dir / "results.csv"
    if not overwrite and results_csv.exists():
        existing = pl.read_csv(results_csv)
        if existing.filter((pl.col("model") == model_name) & (pl.col("split") == split)).height:
            log.info("Evaluation for %s/%s already exists; skipping.", model_name, split)
            return results_csv

    ctx_end_d = train_cutoff_d if split == "val" else val_end_d
    fut_end_d = val_end_d if split == "val" else test_end_d
    ctx_end_date: date = resolve_d_to_date(calendar_parquet, ctx_end_d)
    fut_end_date: date = resolve_d_to_date(calendar_parquet, fut_end_d)

    long_lf = pl.scan_parquet(long_parquet)
    preds = pl.read_parquet(pred_parquet).with_columns(
        pl.col("series_id").cast(pl.String),
        pl.col("timestamp").cast(pl.Date),
    )

    actuals = (
        long_lf.filter((pl.col("timestamp") > ctx_end_date) & (pl.col("timestamp") <= fut_end_date))
        .select([pl.col(c).cast(pl.String) for c in META_COLS] + ["timestamp", "target"])
        .collect()
    )

    eval_df = actuals.join(preds, on=["series_id", "timestamp"], how="inner")
    if eval_df.height != actuals.height:
        raise ValueError(f"Prediction row mismatch: joined {eval_df.height} vs actuals {actuals.height}")

    hist_lf = long_lf.filter(pl.col("timestamp") <= ctx_end_date).with_columns(
        [pl.col(c).cast(pl.String) for c in META_COLS]
    )
    overall_wrmsse, per_level = compute_level_wrmsse(hist_lf, eval_df, ctx_end_date)
    wape, bias = compute_wape_and_bias(eval_df)

    hist_zero_frac = (
        hist_lf.group_by("series_id")
        .agg((pl.col("target") == 0).mean().alias("zero_frac"))
        .collect()
    )
    per_segment = compute_segment_metrics(eval_df, hist_zero_frac, intermittent_threshold)

    results = pl.DataFrame(
        [{"model": model_name, "split": split, "wrmsse": overall_wrmsse, "wape": wape, "bias": bias}]
    )
    per_level = per_level.with_columns(pl.lit(model_name).alias("model"))
    per_segment = per_segment.with_columns(pl.lit(model_name).alias("model"))

    _upsert_csv(results_csv, results, keys=["model", "split"])
    _upsert_csv(metrics_dir / "per_level.csv", per_level, keys=["level", "model"])
    _upsert_csv(metrics_dir / "per_segment.csv", per_segment, keys=["segment_type", "segment", "model"])

    model_plots = plots_dir / model_name
    model_plots.mkdir(parents=True, exist_ok=True)
    _plot_per_level(per_level, model_plots / "wrmsse_per_level.png")
    _plot_horizon_error(eval_df, model_plots / "error_by_horizon.png")
    _plot_sample_series(eval_df, sample_plot_series, model_plots / "sample_series.png")

    log.info("Evaluated %s (%s): WRMSSE=%.4f WAPE=%.4f Bias=%.4f", model_name, split, overall_wrmsse, wape, bias)
    return results_csv
