from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import polars as pl

from m5.config import DataConfig, FinetuneConfig, load_yaml
from m5.eval.evaluate import evaluate_predictions
from m5.models.calibrate import (
    apply_calibration,
    calibration_summary,
    fit_labeled_calibration,
    fit_persistence_calibration,
    load_actuals,
    save_calibration,
)
from m5.paths import Paths
from m5.utils.logging import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate Chronos-2 forecasts (label-free persistence or validation-fitted)."
    )
    parser.add_argument("--split", default="test", choices=["test", "future"])
    parser.add_argument("--predictions", default=None, help="Input prediction parquet; defaults to the model_name/split artifact.")
    parser.add_argument("--method", default="persistence", choices=["persistence", "labeled"])
    parser.add_argument("--fit-split", default="val", choices=["val", "test"])
    parser.add_argument("--fit-predictions", default=None, help="Predictions used to fit the labeled calibration.")
    parser.add_argument("--scope", default="global", choices=["global", "series"])
    parser.add_argument("--weekday", action="store_true", help="Add day-of-week factors (labeled only).")
    parser.add_argument("--horizon", action="store_true", help="Add forecast-horizon factors (labeled only).")
    parser.add_argument("--shrink", type=float, default=25.0, help="Additive shrinkage for per-series factors.")
    parser.add_argument("--clip-lo", type=float, default=0.5)
    parser.add_argument("--clip-hi", type=float, default=2.0)
    parser.add_argument("--out-name", default=None)
    parser.add_argument("--no-evaluate", action="store_true")
    args = parser.parse_args()

    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    ft_cfg = load_yaml(ROOT / "configs" / "finetune.yaml", FinetuneConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()

    in_path = (
        Path(args.predictions)
        if args.predictions
        else paths.predictions_dir / f"{ft_cfg.model_name}__{args.split}.parquet"
    )
    if not in_path.exists():
        raise FileNotFoundError(f"Missing predictions: {in_path}")

    suffix = {
        ("persistence", "global"): "cal_g",
        ("persistence", "series"): "cal_s",
    }.get((args.method, args.scope), f"cal_{args.method[0]}{args.scope[0]}")
    if args.weekday:
        suffix += "w"
    if args.horizon:
        suffix += "h"
    out_name = args.out_name or f"{ft_cfg.model_name}_{suffix}"

    predictions = pl.read_parquet(in_path)
    before = float(predictions["y_hat"].sum())

    if args.method == "persistence":
        cal = fit_persistence_calibration(
            long_parquet=paths.processed_dir / "long.parquet",
            predictions=predictions,
            scope=args.scope,
            shrink=args.shrink,
            clip=(args.clip_lo, args.clip_hi),
        )
    else:
        fit_path = (
            Path(args.fit_predictions)
            if args.fit_predictions
            else paths.predictions_dir / f"{ft_cfg.model_name}__{args.fit_split}.parquet"
        )
        if not fit_path.exists():
            raise FileNotFoundError(
                f"Missing fit predictions: {fit_path}. Run scripts/04_predict_finetuned.py "
                f"--split {args.fit_split} first."
            )
        fit_preds = pl.read_parquet(fit_path)
        start = fit_preds["timestamp"].min()
        end = fit_preds["timestamp"].max()
        actuals = load_actuals(paths.processed_dir / "long.parquet", start, end)
        cal = fit_labeled_calibration(
            predictions=fit_preds,
            actuals=actuals,
            scope=args.scope,
            weekday=args.weekday,
            horizon=args.horizon,
            shrink=args.shrink,
            clip=(args.clip_lo, args.clip_hi),
        )

    calibrated = apply_calibration(predictions, cal)
    after = float(calibrated["y_hat"].sum())

    out_path = paths.predictions_dir / f"{out_name}__{args.split}.parquet"
    calibrated.write_parquet(out_path)
    cal_path = save_calibration(cal, paths.metrics_dir / f"{out_name}__calibration.json")
    log.info("Wrote %s and %s", out_path, cal_path)
    log.info("Calibration: %s", calibration_summary(cal))
    log.info("Prediction total: %.2f -> %.2f (x%.4f)", before, after, after / before if before else 0.0)

    if not args.no_evaluate:
        evaluate_predictions(
            long_parquet=paths.processed_dir / "long.parquet",
            calendar_parquet=paths.interim_dir / "calendar.parquet",
            pred_parquet=out_path,
            metrics_dir=paths.metrics_dir,
            plots_dir=paths.plots_dir,
            model_name=out_name,
            split=args.split,
            train_cutoff_d=data_cfg.train_cutoff_d,
            val_end_d=data_cfg.val_end_d,
            test_end_d=data_cfg.test_end_d,
            overwrite=True,
        )


if __name__ == "__main__":
    main()
