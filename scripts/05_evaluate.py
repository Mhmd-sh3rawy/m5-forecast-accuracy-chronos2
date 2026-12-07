from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, EvalConfig, load_yaml
from m5.eval.evaluate import evaluate_predictions
from m5.paths import Paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved predictions.")
    parser.add_argument("--model-name", default=None, help="Override configs/eval.yaml model_name.")
    parser.add_argument("--split", default=None, choices=["val", "test"])
    parser.add_argument("--no-overwrite", action="store_true", help="Skip when the model/split row already exists.")
    args = parser.parse_args()

    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    eval_cfg = load_yaml(ROOT / "configs" / "eval.yaml", EvalConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()
    model_name = args.model_name or eval_cfg.model_name
    split = args.split or eval_cfg.split
    pred_path = paths.predictions_dir / f"{model_name}__{split}.parquet"
    evaluate_predictions(
        long_parquet=paths.processed_dir / "long.parquet",
        calendar_parquet=paths.interim_dir / "calendar.parquet",
        pred_parquet=pred_path,
        metrics_dir=paths.metrics_dir,
        plots_dir=paths.plots_dir,
        model_name=model_name,
        split=split,
        train_cutoff_d=data_cfg.train_cutoff_d,
        val_end_d=data_cfg.val_end_d,
        test_end_d=data_cfg.test_end_d,
        intermittent_threshold=eval_cfg.intermittent_zero_threshold,
        sample_plot_series=eval_cfg.sample_plot_series,
        overwrite=not args.no_overwrite,
    )


if __name__ == "__main__":
    main()
