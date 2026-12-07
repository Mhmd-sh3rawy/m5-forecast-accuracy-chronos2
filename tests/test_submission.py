from __future__ import annotations

from datetime import date, timedelta
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m5.eval.submission import write_submission


def _preds(series: list[str], start: date = date(2020, 1, 1)) -> pl.DataFrame:
    rows = []
    for sid in series:
        for d in range(28):
            rows.append({"series_id": sid, "timestamp": start + timedelta(days=d), "y_hat": float(d + 1)})
    return pl.DataFrame(rows)


def test_submission_with_template(tmp_path: Path) -> None:
    template = tmp_path / "sample_submission.csv"
    ids = ["S1_validation", "S2_validation", "S1_evaluation", "S2_evaluation"]
    cols = {"id": ids, **{f"F{i}": [0] * len(ids) for i in range(1, 29)}}
    pl.DataFrame(cols).write_csv(template)

    out = tmp_path / "submission.csv"
    write_submission(_preds(["S1", "S2"]), out, sample_submission=template, id_suffix="_validation")

    result = pl.read_csv(out)
    assert result.height == 2
    assert result.columns == ["id"] + [f"F{i}" for i in range(1, 29)]
    assert result["id"].to_list() == ["S1_validation", "S2_validation"]
    assert result.row(0, named=True)["F1"] == pytest.approx(1.0)
    assert result.row(0, named=True)["F28"] == pytest.approx(28.0)


def test_submission_derives_evaluation_ids(tmp_path: Path) -> None:
    out = tmp_path / "submission.csv"
    write_submission(_preds(["S1"]), out, id_suffix="_evaluation")
    result = pl.read_csv(out)
    assert result["id"].to_list() == ["S1_evaluation"]


def test_submission_rejects_wrong_horizon(tmp_path: Path) -> None:
    preds = _preds(["S1"]).head(27)
    with pytest.raises(ValueError, match="28 forecast dates"):
        write_submission(preds, tmp_path / "submission.csv", id_suffix="_evaluation")
