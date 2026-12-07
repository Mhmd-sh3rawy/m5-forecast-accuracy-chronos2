from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, load_yaml
from m5.data.build_long import build_long_table
from m5.paths import Paths


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    paths = Paths.from_root(ROOT, raw_subdir=cfg.raw_dir)
    paths.ensure_dirs()
    build_long_table(
        interim_dir=paths.interim_dir,
        processed_dir=paths.processed_dir,
        train_cutoff_d=cfg.train_cutoff_d,
        future_end_d=cfg.future_end_d,
        use_price_ratio=cfg.use_price_ratio,
        chunk_series=cfg.chunk_series,
    )


if __name__ == "__main__":
    main()
