from __future__ import annotations

from datetime import date, timedelta
import math
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m5.eval.wrmsse import compute_level_wrmsse


def test_wrmsse_synthetic() -> None:
    # 2 series in 1 store, 1 item each; 30 training days + 28 forecast days.
    start = date(2020, 1, 1)
    hist_rows = []
    eval_rows = []

    # Series A: [0, 2, 4, 2, 4, ...] -> diffs after first nonzero (day 1, val=2): (4-2)^2=4, (2-4)^2=4 -> scale = 4.0
    # Series B: [1, 1, 1, ...] -> scale = 0 -> handled safely as 0.0
    for d in range(30):
        ts = start + timedelta(days=d)
        y_a = 0.0 if d == 0 else (2.0 if d % 2 == 1 else 4.0)
        hist_rows.append(
            {
                "series_id": "ITEM_1_CA_1",
                "item_id": "ITEM_1",
                "dept_id": "DEPT_1",
                "cat_id": "CAT_1",
                "store_id": "CA_1",
                "state_id": "CA",
                "timestamp": ts,
                "target": y_a,
                "sell_price": 2.0,
            }
        )
        hist_rows.append(
            {
                "series_id": "ITEM_2_CA_1",
                "item_id": "ITEM_2",
                "dept_id": "DEPT_1",
                "cat_id": "CAT_1",
                "store_id": "CA_1",
                "state_id": "CA",
                "timestamp": ts,
                "target": 1.0,
                "sell_price": 1.0,
            }
        )

    ctx_end = start + timedelta(days=29)
    for d in range(30, 58):
        ts = start + timedelta(days=d)
        # Series A: error = 2.0 everywhere -> mse = 4.0 -> rmsse = sqrt(4/4) = 1.0
        eval_rows.append(
            {
                "series_id": "ITEM_1_CA_1",
                "item_id": "ITEM_1",
                "dept_id": "DEPT_1",
                "cat_id": "CAT_1",
                "store_id": "CA_1",
                "state_id": "CA",
                "timestamp": ts,
                "target": 2.0,
                "y_hat": 0.0,
            }
        )
        # Series B: exact prediction -> rmsse = 0.0
        eval_rows.append(
            {
                "series_id": "ITEM_2_CA_1",
                "item_id": "ITEM_2",
                "dept_id": "DEPT_1",
                "cat_id": "CAT_1",
                "store_id": "CA_1",
                "state_id": "CA",
                "timestamp": ts,
                "target": 1.0,
                "y_hat": 1.0,
            }
        )

    hist_df = pl.DataFrame(hist_rows)
    eval_df = pl.DataFrame(eval_rows)

    overall, per_level = compute_level_wrmsse(hist_df.lazy(), eval_df, ctx_end)
    assert per_level.height == 12

    # At bottom/item levels: series A has w_A = (28_days_dollar_A) / (28_days_dollar_A + 28_days_dollar_B)
    # Last 28 days (d=2..29): A has 14*2 + 14*4 = 84 units * $2 = $168; B has 28*1 * $1 = $28 -> w_A = 168 / 196 = 6/7
    series_wrmsse = per_level.filter(pl.col("level") == "series").item(0, "wrmsse")
    assert series_wrmsse == pytest.approx(6.0 / 7.0, rel=1e-4)

    # At aggregated levels (total/state/store/cat/dept): aggregate series = A + B = [1, 3, 5, 3, 5, ...] -> scale = 4.0, error = 2.0 -> rmsse = 1.0
    total_wrmsse = per_level.filter(pl.col("level") == "total").item(0, "wrmsse")
    assert total_wrmsse == pytest.approx(1.0, rel=1e-4)
    assert math.isfinite(overall)
