from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, FinetuneConfig, load_yaml
from m5.models.finetune import run_finetune
from m5.paths import Paths


def main() -> None:
    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    ft_cfg = load_yaml(ROOT / "configs" / "finetune.yaml", FinetuneConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()
    run_finetune(
        long_parquet=paths.processed_dir / "long.parquet",
        calendar_parquet=paths.interim_dir / "calendar.parquet",
        checkpoints_dir=paths.checkpoints_dir,
        metrics_dir=paths.metrics_dir,
        data_cfg=data_cfg,
        ft_cfg=ft_cfg,
    )


if __name__ == "__main__":
    main()
