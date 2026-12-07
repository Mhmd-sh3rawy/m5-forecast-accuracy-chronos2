from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    """Project directory layout rooted at M5_ROOT."""

    root: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    configs_dir: Path
    artifacts_dir: Path
    checkpoints_dir: Path
    predictions_dir: Path
    metrics_dir: Path
    plots_dir: Path
    deliverables_dir: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None, raw_subdir: str = "data/csv") -> Paths:
        base = Path(root or os.environ.get("M5_ROOT") or Path(__file__).resolve().parents[2]).resolve()
        data = base / "data"
        artifacts = base / "artifacts"
        metrics = artifacts / "metrics"
        return cls(
            root=base,
            raw_dir=base / raw_subdir,
            interim_dir=data / "interim",
            processed_dir=data / "processed",
            configs_dir=base / "configs",
            artifacts_dir=artifacts,
            checkpoints_dir=artifacts / "checkpoints",
            predictions_dir=artifacts / "predictions",
            metrics_dir=metrics,
            plots_dir=metrics / "plots",
            deliverables_dir=base / "deliverables",
        )

    def ensure_dirs(self) -> None:
        for d in (
            self.interim_dir,
            self.processed_dir,
            self.checkpoints_dir,
            self.predictions_dir,
            self.metrics_dir,
            self.plots_dir,
            self.deliverables_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
