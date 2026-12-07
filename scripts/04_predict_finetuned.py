from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, FinetuneConfig, load_yaml
from m5.models.predict import predict_split
from m5.paths import Paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batched inference with Chronos-2 (fine-tuned or zero-shot).")
    parser.add_argument("--split", default="test", choices=["val", "test", "future"])
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint directory or HF model id. Defaults to artifacts/checkpoints/best.",
    )
    parser.add_argument("--model-name", default=None, help="Artifact name; defaults to configs/finetune.yaml model_name.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute predictions even if the output exists.")
    args = parser.parse_args()

    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    ft_cfg = load_yaml(ROOT / "configs" / "finetune.yaml", FinetuneConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()
    checkpoint = Path(args.checkpoint) if args.checkpoint else paths.checkpoints_dir / "best"
    predict_split(
        long_parquet=paths.processed_dir / "long.parquet",
        calendar_parquet=paths.interim_dir / "calendar.parquet",
        checkpoint_dir=checkpoint,
        predictions_dir=paths.predictions_dir,
        data_cfg=data_cfg,
        ft_cfg=ft_cfg,
        split=args.split,
        model_name=args.model_name,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
