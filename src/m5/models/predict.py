from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import polars as pl
import torch

from m5.config import DataConfig, FinetuneConfig
from m5.data.splits import resolve_d_to_date
from m5.models.chronos_io import to_chronos_df
from m5.utils.batching import iter_series_batches
from m5.utils.logging import get_logger

log = get_logger(__name__)


def _split_bounds(split: str, data_cfg: DataConfig) -> tuple[int, int]:
    if split == "val":
        return data_cfg.train_cutoff_d, data_cfg.val_end_d
    if split == "test":
        return data_cfg.val_end_d, data_cfg.test_end_d
    if split == "future":
        return data_cfg.test_end_d, data_cfg.future_end_d
    raise ValueError(f"Unsupported split '{split}'; expected 'val', 'test' or 'future'.")


def predict_split(
    long_parquet: Path,
    calendar_parquet: Path,
    checkpoint_dir: Path | str,
    predictions_dir: Path,
    data_cfg: DataConfig,
    ft_cfg: FinetuneConfig,
    split: str = "test",
    model_name: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Run batched Chronos-2 inference on all series for a split, mean-of-quantiles, clipped >= 0."""
    from chronos import Chronos2Pipeline

    ctx_end_d, fut_end_d = _split_bounds(split, data_cfg)
    out_name = model_name or ft_cfg.model_name
    predictions_dir.mkdir(parents=True, exist_ok=True)
    out_path = predictions_dir / f"{out_name}__{split}.parquet"
    if out_path.exists() and not overwrite:
        log.info("Predictions %s already exist; skipping.", out_path)
        return out_path

    ctx_end_date = resolve_d_to_date(calendar_parquet, ctx_end_d)
    fut_end_date = resolve_d_to_date(calendar_parquet, fut_end_d)

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    device_map = "cuda" if use_cuda else "cpu"
    log.info("Loading %s for %s predictions (device=%s).", checkpoint_dir, split, device_map)
    pipeline = Chronos2Pipeline.from_pretrained(str(checkpoint_dir), dtype=dtype, device_map=device_map)

    q_levels = list(ft_cfg.quantile_levels)
    q_cols = [f"q_{q:.1f}" for q in q_levels]
    parts_dir = predictions_dir / f"_parts_{out_name}__{split}"
    if parts_dir.exists() and overwrite:
        shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    for store_key, store_df in iter_series_batches(long_parquet, batch_col=data_cfg.batch_by):
        part_file = parts_dir / f"{store_key}.parquet"
        if part_file.exists():
            log.info("Batch %s already predicted; skipping.", store_key)
            continue

        ctx_pl = (
            store_df.filter(pl.col("timestamp") <= ctx_end_date)
            .select(["series_id", "timestamp", "target"] + data_cfg.covariates)
            .sort(["series_id", "timestamp"])
        )
        fut_pl = (
            store_df.filter((pl.col("timestamp") > ctx_end_date) & (pl.col("timestamp") <= fut_end_date))
            .select(["series_id", "timestamp"] + data_cfg.covariates)
            .sort(["series_id", "timestamp"])
        )

        ctx_pd = to_chronos_df(ctx_pl)
        fut_pd = to_chronos_df(fut_pl)

        pred_pd = pipeline.predict_df(
            ctx_pd,
            future_df=fut_pd,
            id_column="series_id",
            timestamp_column="timestamp",
            target="target",
            prediction_length=ft_cfg.prediction_length,
            quantile_levels=q_levels,
            batch_size=ft_cfg.predict_batch_size,
            context_length=ft_cfg.context_length,
            freq="D",
        )

        rename_map: dict[object, str] = {}
        for q, q_name in zip(q_levels, q_cols):
            for cand in (str(q), q, f"{q:.1f}"):
                if cand in pred_pd.columns:
                    rename_map[cand] = q_name
                    break
        pred_pd = pred_pd.rename(columns=rename_map)

        missing_q = [c for c in q_cols if c not in pred_pd.columns]
        if missing_q:
            raise KeyError(f"Expected quantile columns {missing_q} not found: {list(pred_pd.columns)}")

        for c in q_cols:
            pred_pd[c] = pred_pd[c].clip(lower=0.0).astype("float32")
        pred_pd["y_hat"] = pred_pd[q_cols].mean(axis=1).clip(lower=0.0).astype("float32")
        pred_pd["series_id"] = pred_pd["series_id"].astype(str)
        pred_pd["timestamp"] = pd.to_datetime(pred_pd["timestamp"]).dt.date

        keep_cols = ["series_id", "timestamp", "y_hat"] + q_cols
        pl.from_pandas(pred_pd[keep_cols]).write_parquet(part_file)
        log.info("Predicted batch %s (%d rows)", store_key, len(pred_pd))

    part_files = sorted(parts_dir.glob("*.parquet"))
    if not part_files:
        raise RuntimeError(f"No prediction parts found in {parts_dir}.")
    pl.concat([pl.read_parquet(p) for p in part_files], how="vertical").sort(
        ["series_id", "timestamp"]
    ).write_parquet(out_path)
    log.info("Saved full predictions to %s", out_path)
    return out_path
