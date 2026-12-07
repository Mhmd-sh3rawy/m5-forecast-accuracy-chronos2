from __future__ import annotations

from datetime import date, timedelta
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m5.data.splits import assert_no_leakage, get_split_frames


def test_splits_no_leakage(tmp_path: Path) -> None:
    start = date(2020, 1, 1)
    cal_rows = [{"d": f"d_{i}", "d_num": i, "timestamp": start + timedelta(days=i - 1)} for i in range(1, 20)]
    cal_path = tmp_path / "calendar.parquet"
    pl.DataFrame(cal_rows).write_parquet(cal_path)

    long_rows = []
    for i in range(1, 20):
        long_rows.append(
            {
                "series_id": "S1",
                "timestamp": start + timedelta(days=i - 1),
                "target": float(i),
                "sell_price": 1.5,
            }
        )
    long_path = tmp_path / "long.parquet"
    pl.DataFrame(long_rows).write_parquet(long_path)

    ctx, fut, act = get_split_frames(
        long_parquet=long_path,
        calendar_parquet=cal_path,
        split="val",
        train_cutoff_d=10,
        val_end_d=14,
        test_end_d=18,
        covariates=["sell_price"],
    )
    assert ctx.select(pl.col("timestamp").max()).item() < fut.select(pl.col("timestamp").min()).item()
    assert fut.height == 4
    assert act.height == 4

    with pytest.raises(AssertionError):
        assert_no_leakage(ctx, ctx.select(["series_id", "timestamp", "sell_price"]))
