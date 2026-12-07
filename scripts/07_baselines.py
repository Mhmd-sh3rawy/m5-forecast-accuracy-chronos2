from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, load_yaml
from m5.data.splits import resolve_d_to_date
from m5.eval.baselines import BASELINE_METHODS, make_baseline_predictions
from m5.eval.evaluate import evaluate_predictions
from m5.paths import Paths
from m5.utils.logging import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and evaluate label-free naive baselines on the test window.")
    parser.add_argument("--methods", nargs="+", default=list(BASELINE_METHODS), choices=list(BASELINE_METHODS))
    parser.add_argument("--overwrite", action="store_true", help="Re-evaluate even if metrics already exist.")
    args = parser.parse_args()

    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()

    long_parquet = paths.processed_dir / "long.parquet"
    calendar_parquet = paths.interim_dir / "calendar.parquet"
    ctx_end_date = resolve_d_to_date(calendar_parquet, data_cfg.val_end_d)
    fut_start_date = ctx_end_date + timedelta(days=1)
    fut_end_date = resolve_d_to_date(calendar_parquet, data_cfg.test_end_d)

    metrics_dir = paths.metrics_dir / "baselines"
    plots_dir = metrics_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    for method in args.methods:
        log.info("Building baseline '%s' for %s..%s", method, fut_start_date, fut_end_date)
        preds = make_baseline_predictions(
            long_parquet=long_parquet,
            ctx_end_date=ctx_end_date,
            fut_start_date=fut_start_date,
            fut_end_date=fut_end_date,
            method=method,
        )
        pred_path = paths.predictions_dir / f"baseline_{method}__test.parquet"
        preds.write_parquet(pred_path)
        evaluate_predictions(
            long_parquet=long_parquet,
            calendar_parquet=calendar_parquet,
            pred_parquet=pred_path,
            metrics_dir=metrics_dir,
            plots_dir=plots_dir,
            model_name=f"baseline_{method}",
            split="test",
            train_cutoff_d=data_cfg.train_cutoff_d,
            val_end_d=data_cfg.val_end_d,
            test_end_d=data_cfg.test_end_d,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
