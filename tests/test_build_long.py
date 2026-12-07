from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m5.data.build_long import build_long_table
from m5.data.ingest import ingest_raw


def test_build_long_checks(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    interim = tmp_path / "interim"
    processed = tmp_path / "processed"
    raw.mkdir()

    # 6 days total: d_1..d_4 history, d_5..d_6 future.
    cal = pl.DataFrame(
        {
            "date": [f"2020-01-0{i}" for i in range(1, 7)],
            "wm_yr_wk": [1, 1, 2, 2, 3, 3],
            "weekday": ["Wed", "Thu", "Fri", "Sat", "Sun", "Mon"],
            "wday": [1, 2, 3, 4, 5, 6],
            "month": [1] * 6,
            "year": [2020] * 6,
            "d": [f"d_{i}" for i in range(1, 7)],
            "event_name_1": [None, "Holiday", None, None, None, None],
            "event_type_1": [None, "National", None, None, None, None],
            "event_name_2": [None] * 6,
            "event_type_2": [None] * 6,
            "snap_CA": [1, 0, 1, 0, 1, 0],
            "snap_TX": [0, 1, 0, 1, 0, 1],
            "snap_WI": [0, 0, 1, 1, 0, 0],
        }
    )
    cal.write_csv(raw / "calendar.csv")

    sales = pl.DataFrame(
        {
            "id": ["ITEM_1_CA_1_evaluation", "ITEM_2_TX_1_evaluation"],
            "item_id": ["ITEM_1", "ITEM_2"],
            "dept_id": ["DEPT_1", "DEPT_1"],
            "cat_id": ["CAT_1", "CAT_1"],
            "store_id": ["CA_1", "TX_1"],
            "state_id": ["CA", "TX"],
            "d_1": [0, 5],
            "d_2": [0, 6],
            "d_3": [3, 7],
            "d_4": [4, 8],
        }
    )
    sales.write_csv(raw / "sales_train_evaluation.csv")

    # ITEM_1 starts selling on wk=2 (d_3..d_4), ITEM_2 starts on wk=1 (d_1..d_4), wk=3 missing for ITEM_2 to test ffill.
    prices = pl.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1", "TX_1"],
            "item_id": ["ITEM_1", "ITEM_1", "ITEM_2", "ITEM_2"],
            "wm_yr_wk": [2, 3, 1, 2],
            "sell_price": [2.0, 2.5, 4.0, 4.0],
        }
    )
    prices.write_csv(raw / "sell_prices.csv")

    ingest_raw(raw, interim)
    long_path = build_long_table(interim, processed, train_cutoff_d=3, future_end_d=6, use_price_ratio=True, chunk_series=1)
    df = pl.read_parquet(long_path)

    # ITEM_1 trimmed d_1, d_2 -> keeps d_3..d_6 (4 rows); ITEM_2 keeps d_1..d_6 (6 rows) => 10 rows total.
    assert df.height == 10

    covs = ["sell_price", "snap", "event_name_1", "event_type_1", "wday", "month", "price_ratio"]
    for c in covs:
        assert df.filter(pl.col(c).is_null()).height == 0

    # SNAP check: CA_1 on d_3 (2020-01-03) -> snap_CA=1; TX_1 on d_1 (2020-01-01) -> snap_TX=0, d_2 -> 1.
    ca_d3 = df.filter((pl.col("series_id") == "ITEM_1_CA_1") & (pl.col("timestamp").dt.day() == 3)).item(0, "snap")
    tx_d2 = df.filter((pl.col("series_id") == "ITEM_2_TX_1") & (pl.col("timestamp").dt.day() == 2)).item(0, "snap")
    assert ca_d3 == 1
    assert tx_d2 == 1
