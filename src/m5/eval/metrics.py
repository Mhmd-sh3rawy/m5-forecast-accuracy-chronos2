from __future__ import annotations

import polars as pl


def compute_wape_and_bias(df: pl.DataFrame) -> tuple[float, float]:
    """Compute WAPE = sum(|y - y_hat|) / sum(|y|) and Bias = mean(y_hat - y) / mean(y)."""
    stats = df.select(
        (pl.col("target") - pl.col("y_hat")).abs().sum().alias("abs_err"),
        pl.col("target").abs().sum().alias("abs_actual"),
        (pl.col("y_hat") - pl.col("target")).mean().alias("mean_err"),
        pl.col("target").mean().alias("mean_actual"),
    )
    abs_actual = float(stats.item(0, "abs_actual") or 0.0)
    mean_actual = float(stats.item(0, "mean_actual") or 0.0)
    wape = float(stats.item(0, "abs_err") or 0.0) / abs_actual if abs_actual > 0 else 0.0
    bias = float(stats.item(0, "mean_err") or 0.0) / mean_actual if mean_actual > 0 else 0.0
    return wape, bias


def compute_segment_metrics(
    eval_df: pl.DataFrame,
    hist_zero_frac: pl.DataFrame,
    intermittent_threshold: float = 0.5,
) -> pl.DataFrame:
    """Compute WAPE and bias across demand intermittency, category, and store segments."""
    df = eval_df.join(hist_zero_frac, on="series_id", how="left").with_columns(
        pl.when(pl.col("zero_frac") > intermittent_threshold)
        .then(pl.lit("intermittent"))
        .otherwise(pl.lit("smooth"))
        .alias("demand_type")
    )

    rows: list[dict[str, object]] = []
    for seg_type, col in [("demand_type", "demand_type"), ("category", "cat_id"), ("store", "store_id")]:
        for key, part in df.partition_by(col, as_dict=True).items():
            seg_val = str(key[0] if isinstance(key, tuple) else key)
            wape, bias = compute_wape_and_bias(part)
            rows.append(
                {
                    "segment_type": seg_type,
                    "segment": seg_val,
                    "n_rows": part.height,
                    "wape": wape,
                    "bias": bias,
                }
            )
    return pl.DataFrame(rows).sort(["segment_type", "segment"])
