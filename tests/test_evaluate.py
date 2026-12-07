from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m5.eval.evaluate import _upsert_csv


def test_upsert_replaces_same_key(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    first = pl.DataFrame(
        [
            {"model": "a", "split": "test", "wrmsse": 1.0, "wape": 0.5, "bias": 0.0},
            {"model": "b", "split": "test", "wrmsse": 2.0, "wape": 0.6, "bias": 0.1},
        ]
    )
    _upsert_csv(path, first, keys=["model", "split"])

    second = pl.DataFrame(
        [{"model": "a", "split": "test", "wrmsse": 0.8, "wape": 0.4, "bias": -0.1}]
    )
    _upsert_csv(path, second, keys=["model", "split"])

    out = pl.read_csv(path).sort("model")
    assert out.height == 2
    assert out.filter(pl.col("model") == "a")["wrmsse"].to_list() == [0.8]
    assert out.filter(pl.col("model") == "b")["wrmsse"].to_list() == [2.0]


def test_upsert_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "metrics.csv"
    df = pl.DataFrame([{"model": "a", "split": "test", "wrmsse": 1.0}])
    _upsert_csv(path, df, keys=["model", "split"])
    assert path.exists()
    assert pl.read_csv(path).height == 1
