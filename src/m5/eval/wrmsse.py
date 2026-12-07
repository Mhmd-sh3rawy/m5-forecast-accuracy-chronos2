from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

LEVELS: dict[str, list[str]] = {
    "total": [],
    "state": ["state_id"],
    "store": ["store_id"],
    "cat": ["cat_id"],
    "dept": ["dept_id"],
    "state_cat": ["state_id", "cat_id"],
    "state_dept": ["state_id", "dept_id"],
    "store_cat": ["store_id", "cat_id"],
    "store_dept": ["store_id", "dept_id"],
    "item": ["item_id"],
    "item_state": ["item_id", "state_id"],
    "series": ["series_id"],
}

META_COLS = ["series_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def _compute_scales_from_history(hist: pl.DataFrame, group_cols: list[str]) -> pl.DataFrame:
    """Compute RMSSE denominator = mean((y[t] - y[t-1])^2) from first nonzero sale onward."""
    if group_cols:
        df = hist.group_by(group_cols + ["timestamp"]).agg(pl.col("target").sum().alias("y")).sort(group_cols + ["timestamp"])
        over_cols = group_cols
        df = df.with_columns(
            (pl.col("y") > 0).cum_max().over(over_cols).alias("_nz"),
            (pl.col("y") - pl.col("y").shift(1).over(over_cols)).pow(2).alias("_sq_diff"),
        ).with_columns(
            pl.col("_nz").shift(1, fill_value=False).over(over_cols).alias("_active")
        )
        scales = (
            df.filter(pl.col("_active"))
            .group_by(group_cols)
            .agg(pl.col("_sq_diff").mean().alias("scale"))
        )
    else:
        df = hist.group_by("timestamp").agg(pl.col("target").sum().alias("y")).sort("timestamp")
        df = df.with_columns(
            (pl.col("y") > 0).cum_max().alias("_nz"),
            (pl.col("y") - pl.col("y").shift(1)).pow(2).alias("_sq_diff"),
        ).with_columns(pl.col("_nz").shift(1, fill_value=False).alias("_active"))
        scales = df.filter(pl.col("_active")).select(pl.col("_sq_diff").mean().alias("scale"))
    return scales


def compute_level_wrmsse(
    hist_lf: pl.LazyFrame,
    eval_df: pl.DataFrame,
    ctx_end_date: date,
) -> tuple[float, pl.DataFrame]:
    """Compute official M5 WRMSSE across all 12 hierarchy levels.

    eval_df must have columns: META_COLS + ['timestamp', 'target', 'y_hat'].
    hist_lf must scan training history up to ctx_end_date with META_COLS + ['timestamp', 'target', 'sell_price'].
    """
    weight_start = ctx_end_date - timedelta(days=27)
    base_weights = (
        hist_lf.filter((pl.col("timestamp") >= weight_start) & (pl.col("timestamp") <= ctx_end_date))
        .with_columns((pl.col("target") * pl.col("sell_price")).alias("dollar_sales"))
        .group_by(META_COLS)
        .agg(pl.col("dollar_sales").sum())
        .collect()
    )

    hist_base = hist_lf.filter(pl.col("timestamp") <= ctx_end_date).select(META_COLS + ["timestamp", "target"])

    # Pre-split items into chunks so large levels (item, item_state, series) stay low-memory.
    all_items = base_weights.select(pl.col("item_id").cast(pl.String)).unique().sort("item_id").to_series().to_list()
    item_chunks = [all_items[i : i + 500] for i in range(0, len(all_items), 500)] or [[]]

    rows: list[dict[str, object]] = []
    for level_name, group_cols in LEVELS.items():
        if level_name in ("item", "item_state", "series"):
            scale_parts = []
            for chunk in item_chunks:
                sub = hist_base.filter(pl.col("item_id").cast(pl.String).is_in(chunk)).collect()
                if sub.height > 0:
                    scale_parts.append(_compute_scales_from_history(sub, group_cols))
            scales_df = pl.concat(scale_parts, how="vertical") if scale_parts else pl.DataFrame()
        else:
            agg_hist = (
                hist_base.group_by(group_cols + ["timestamp"]).agg(pl.col("target").sum())
                if group_cols
                else hist_base.group_by("timestamp").agg(pl.col("target").sum())
            ).collect()
            scales_df = _compute_scales_from_history(agg_hist, group_cols)

        if group_cols:
            w_df = base_weights.group_by(group_cols).agg(pl.col("dollar_sales").sum())
            total_sales = w_df.select(pl.col("dollar_sales").sum()).item()
            if total_sales and total_sales > 0:
                w_df = w_df.with_columns((pl.col("dollar_sales") / total_sales).alias("weight"))
            else:
                w_df = w_df.with_columns((1.0 / pl.len()).alias("weight"))

            err_df = (
                eval_df.group_by(group_cols + ["timestamp"])
                .agg(
                    pl.col("target").sum().alias("y_true"),
                    pl.col("y_hat").sum().alias("y_pred"),
                )
                .with_columns((pl.col("y_true") - pl.col("y_pred")).pow(2).alias("sq_err"))
                .group_by(group_cols)
                .agg(pl.col("sq_err").mean().alias("mse"))
            )
            joined = w_df.join(err_df, on=group_cols, how="inner").join(scales_df, on=group_cols, how="left")
            joined = joined.with_columns(
                pl.when(pl.col("scale").is_not_null() & (pl.col("scale") > 0))
                .then((pl.col("mse") / pl.col("scale")).sqrt())
                .otherwise(0.0)
                .alias("rmsse")
            )
            level_wrmsse = float((joined["weight"] * joined["rmsse"]).sum())
            n_series = joined.height
        else:
            err_df = (
                eval_df.group_by("timestamp")
                .agg(
                    pl.col("target").sum().alias("y_true"),
                    pl.col("y_hat").sum().alias("y_pred"),
                )
                .with_columns((pl.col("y_true") - pl.col("y_pred")).pow(2).alias("sq_err"))
                .select(pl.col("sq_err").mean().alias("mse"))
            )
            mse = float(err_df.item(0, 0))
            scale = float(scales_df.item(0, 0)) if scales_df.height > 0 else 0.0
            level_wrmsse = float(np.sqrt(mse / scale)) if scale > 0 else 0.0
            n_series = 1

        rows.append({"level": level_name, "n_series": n_series, "wrmsse": level_wrmsse})

    per_level_df = pl.DataFrame(rows)
    overall_wrmsse = float(per_level_df["wrmsse"].mean())
    return overall_wrmsse, per_level_df
