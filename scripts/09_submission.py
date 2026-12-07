from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import polars as pl

from m5.config import DataConfig, FinetuneConfig, load_yaml
from m5.eval.submission import write_submission
from m5.models.calibrate import (
    apply_calibration,
    calibration_summary,
    fit_persistence_calibration,
    save_calibration,
)
from m5.paths import Paths
from m5.utils.logging import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an M5 wide submission CSV from future predictions.")
    parser.add_argument("--split", default="future", choices=["test", "future"])
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--sample-submission", default=None, help="Optional template with M5 ids; defaults to data/csv/sample_submission.csv when present.")
    parser.add_argument("--id-suffix", default=None, help="Defaults to _validation for test and _evaluation for future.")
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--scope", default="series", choices=["global", "series"])
    parser.add_argument("--shrink", type=float, default=0.0)
    args = parser.parse_args()

    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    ft_cfg = load_yaml(ROOT / "configs" / "finetune.yaml", FinetuneConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()

    model_name = args.model_name or ft_cfg.model_name
    in_path = Path(args.predictions) if args.predictions else paths.predictions_dir / f"{model_name}__{args.split}.parquet"
    if not in_path.exists():
        raise FileNotFoundError(
            f"Missing {in_path}. Run inference for split '{args.split}' first "
            "(scripts/04_predict_finetuned.py --split future)."
        )

    predictions = pl.read_parquet(in_path)
    if not args.no_calibrate:
        cal = fit_persistence_calibration(
            long_parquet=paths.processed_dir / "long.parquet",
            predictions=predictions,
            scope=args.scope,
            shrink=args.shrink,
        )
        predictions = apply_calibration(predictions, cal)
        save_calibration(cal, paths.metrics_dir / f"{model_name}_submission_calibration.json")
        log.info("Applied submission calibration: %s", calibration_summary(cal))

    out_csv = Path(args.out) if args.out else paths.deliverables_dir / f"submission_{args.split}.csv"
    id_suffix = args.id_suffix or ("_validation" if args.split == "test" else "_evaluation")
    sample = Path(args.sample_submission) if args.sample_submission else paths.raw_dir / "sample_submission.csv"
    if not sample.exists():
        sample = None
    write_submission(
        predictions=predictions,
        out_csv=out_csv,
        sample_submission=sample,
        id_suffix=id_suffix,
    )


if __name__ == "__main__":
    main()
