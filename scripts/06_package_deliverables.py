from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, load_yaml
from m5.paths import Paths
from m5.utils.logging import get_logger

log = get_logger(__name__)


def _copy_tree(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def main() -> None:
    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()

    out = paths.deliverables_dir
    pred_out = out / "predictions"
    pred_out.mkdir(parents=True, exist_ok=True)

    for pred_file in sorted(paths.predictions_dir.glob("*.parquet")):
        shutil.copy2(pred_file, pred_out / pred_file.name)
        log.info("Copied prediction %s", pred_file.name)

    _copy_tree(paths.metrics_dir, out / "metrics")
    _copy_tree(paths.checkpoints_dir / "best", out / "model")

    zip_path = out / "m5_results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder_name in ("predictions", "metrics", "model", "logs"):
            folder = out / folder_name
            if folder.exists():
                for file in folder.rglob("*"):
                    if file.is_file():
                        zf.write(file, file.relative_to(out))
        for top_file in out.glob("*"):
            if top_file.is_file() and top_file.suffix in (".md", ".csv", ".json"):
                zf.write(top_file, top_file.name)

    log.info("Packaged deliverables into %s", zip_path)


if __name__ == "__main__":
    main()
