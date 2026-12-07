from __future__ import annotations

from datetime import date, timedelta
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m5.eval.baselines import make_baseline_predictions


def _long(tmp_path: Path) -> tuple[Path, date, date]:
    start = date(2020, 1, 1)
    rows = []
    for sid, offset in [("S1", 0.0), ("S2", 10.0)]:
        for d in range(30):
            rows.append(
                {
                    "series_id": sid,
                    "timestamp": start + timedelta(days=d),
                    # weekday pattern relative to the last week (2020-01-24)
                    "target": float((d % 7) + offset),
                }
            )
    path = tmp_path / "long.parquet"
    pl.DataFrame(rows).write_parquet(path)
    return path, start + timedelta(days=29), start + timedelta(days=57)


def test_baseline_shapes(tmp_path: Path) -> None:
    path, ctx_end, fut_end = _long(tmp_path)
    fut_start = ctx_end + timedelta(days=1)
    for method in ("last_value", "mean28", "weekly_pattern"):
        preds = make_baseline_predictions(path, ctx_end, fut_start, fut_end, method)
        assert preds.columns == ["series_id", "timestamp", "y_hat"]
        assert preds.height == 2 * 28
        assert preds.filter(pl.col("y_hat").is_null()).height == 0
        assert preds["y_hat"].min() >= 0


def test_last_value_repeats_last_observation(tmp_path: Path) -> None:
    path, ctx_end, fut_end = _long(tmp_path)
    preds = make_baseline_predictions(path, ctx_end, ctx_end + timedelta(days=1), fut_end, "last_value")
    s1 = preds.filter(pl.col("series_id") == "S1")
    # day index 29 -> 29 % 7 = 1
    assert s1["y_hat"].unique().to_list() == pytest.approx([1.0])


def test_weekly_pattern_maps_weekdays(tmp_path: Path) -> None:
    path, ctx_end, fut_end = _long(tmp_path)
    preds = make_baseline_predictions(path, ctx_end, ctx_end + timedelta(days=1), fut_end, "weekly_pattern")
    s1 = preds.filter(pl.col("series_id") == "S1").sort("timestamp")
    # The last observed week starts 2020-01-24 (day 23 -> 23 % 7 = 2).
    # Future day 0 is 2020-01-31, which maps to the same weekday as 2020-01-24 -> 2.0.
    assert s1["y_hat"].to_list()[:7] == pytest.approx([2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 1.0])
    assert s1["y_hat"].to_list()[7:14] == pytest.approx([2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 1.0])
