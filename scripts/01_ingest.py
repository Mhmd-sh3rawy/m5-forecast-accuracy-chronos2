from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, load_yaml
from m5.data.ingest import ingest_raw
from m5.paths import Paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest M5 CSVs to interim parquet.")
    parser.add_argument("--sample-series", type=int, default=None)
    parser.add_argument("--max-days", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    paths = Paths.from_root(ROOT, raw_subdir=cfg.raw_dir)
    paths.ensure_dirs()
    ingest_raw(paths.raw_dir, paths.interim_dir, sample_series=args.sample_series, max_days=args.max_days)


if __name__ == "__main__":
    main()
