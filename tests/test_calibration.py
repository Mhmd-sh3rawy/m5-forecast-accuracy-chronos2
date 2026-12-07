from __future__ import annotations

from datetime import date, timedelta
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m5.models.calibrate import (
    apply_calibration,
    fit_labeled_calibration,
    fit_persistence_calibration,
)


def _fixture(tmp_path: Path) -> tuple[Path, pl.DataFrame]:
    start = date(2020, 1, 1)
    hist_rows = []
    for series, level in [("S1", 2.0), ("S2", 4.0)]:
        for d in range(28):
            hist_rows.append({"series_id": series, "timestamp": start + timedelta(days=d), "target": level})
    long_path = tmp_path / "long.parquet"
    pl.DataFrame(hist_rows).write_parquet(long_path)

    fut_start = start + timedelta(days=28)
    fut_rows = []
    for series, level in [("S1", 1.0), ("S2", 2.0)]:
        for d in range(28):
            fut_rows.append(
                {
                    "series_id": series,
                    "timestamp": fut_start + timedelta(days=d),
                    "y_hat": level,
                    "q_0.5": level,
                }
            )
    return long_path, pl.DataFrame(fut_rows)


def test_global_persistence_recovers_level(tmp_path: Path) -> None:
    long_path, preds = _fixture(tmp_path)
    cal = fit_persistence_calibration(long_path, preds, scope="global")
    assert cal["global_factor"] == pytest.approx(2.0, rel=1e-9)

    out = apply_calibration(preds, cal)
    assert out["y_hat"].sum() == pytest.approx(168.0, rel=1e-9)
    assert out["q_0.5"].sum() == pytest.approx(168.0, rel=1e-9)
    assert out.filter(pl.col("series_id") == "S1")["y_hat"].to_list() == pytest.approx([2.0] * 28)


def test_series_scope_with_shrinkage_and_clip(tmp_path: Path) -> None:
    long_path, preds = _fixture(tmp_path)
    cal = fit_persistence_calibration(long_path, preds, scope="series", shrink=10.0, clip=(0.8, 1.5))
    factors = cal["series_factors"]
    # (56 + 10) / (28 + 10) = 1.7368 -> clipped at 1.5
    assert factors["S1"] == pytest.approx(1.5, rel=1e-6)
    assert factors["S2"] == pytest.approx(1.5, rel=1e-6)

    out = apply_calibration(preds, cal)
    assert out["y_hat"].min() >= 0.0
    assert out.filter(pl.col("series_id") == "S1")["y_hat"].to_list() == pytest.approx([1.5] * 28)


def test_series_scope_no_shrink_is_exact(tmp_path: Path) -> None:
    long_path, preds = _fixture(tmp_path)
    cal = fit_persistence_calibration(long_path, preds, scope="series", shrink=0.0, clip=(0.1, 10.0))
    out = apply_calibration(preds, cal)
    sums = out.group_by("series_id").agg(pl.col("y_hat").sum()).sort("series_id")
    assert sums["y_hat"].to_list() == pytest.approx([56.0, 112.0])


def _labeled_fixture(start: date = date(2024, 1, 1), days: int = 28):
    rows = []
    for d in range(days):
        ts = start + timedelta(days=d)
        dow = ts.isoweekday()
        actual = 3.0 if dow >= 6 else 1.5
        for sid in ("S1", "S2"):
            rows.append({"series_id": sid, "timestamp": ts, "y_hat": 1.0, "q_0.5": 1.0, "target": actual})
    df = pl.DataFrame(rows)
    preds = df.select("series_id", "timestamp", "y_hat", "q_0.5")
    actuals = df.select("series_id", "timestamp", "target")
    return preds, actuals


def test_labeled_weekday_reproduces_actuals() -> None:
    preds, actuals = _labeled_fixture()
    cal = fit_labeled_calibration(preds, actuals, weekday=True)
    out = apply_calibration(preds, cal)
    joined = out.join(actuals, on=["series_id", "timestamp"])
    assert joined["timestamp"].len() == 56
    max_err = joined.select((pl.col("y_hat") - pl.col("target")).abs().max()).item()
    assert max_err == pytest.approx(0.0, abs=1e-6)


def test_labeled_horizon_reproduces_ramp() -> None:
    start = date(2024, 1, 1)
    rows = []
    for d in range(28):
        ts = start + timedelta(days=d)
        actual = float(d + 1)
        for sid in ("S1", "S2"):
            rows.append({"series_id": sid, "timestamp": ts, "y_hat": 1.0, "target": actual})
    df = pl.DataFrame(rows)
    preds = df.select("series_id", "timestamp", "y_hat")
    actuals = df.select("series_id", "timestamp", "target")
    cal = fit_labeled_calibration(preds, actuals, horizon=True)
    out = apply_calibration(preds, cal)
    joined = out.join(actuals, on=["series_id", "timestamp"])
    max_err = joined.select((pl.col("y_hat") - pl.col("target")).abs().max()).item()
    assert max_err == pytest.approx(0.0, abs=1e-6)


def test_labeled_series_weights_are_normalised() -> None:
    start = date(2024, 1, 1)
    rows = []
    for sid, pred, actual in [("S1", 1.0, 2.0), ("S2", 1.0, 0.5)]:
        for d in range(28):
            rows.append(
                {"series_id": sid, "timestamp": start + timedelta(days=d), "y_hat": pred, "target": actual}
            )
    df = pl.DataFrame(rows)
    preds = df.select("series_id", "timestamp", "y_hat")
    actuals = df.select("series_id", "timestamp", "target")
    cal = fit_labeled_calibration(preds, actuals, scope="series", shrink=0.0, clip=(0.1, 10.0))
    factors = cal["series_factors"]
    # prediction mass is equal per series, so the weighted mean of factors must be 1
    assert sum(factors.values()) / len(factors) == pytest.approx(1.0, rel=1e-6)
    out = apply_calibration(preds, cal)
    total = out["y_hat"].sum()
    assert total == pytest.approx(actuals["target"].sum(), rel=1e-6)
