from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import yaml

T = TypeVar("T")


@dataclass(frozen=True)
class DataConfig:
    seed: int
    raw_dir: str
    train_cutoff_d: int
    val_end_d: int
    test_end_d: int
    future_end_d: int
    prediction_length: int
    use_price_ratio: bool
    covariates: list[str]
    batch_by: str
    chunk_series: int


@dataclass(frozen=True)
class FinetuneConfig:
    seed: int
    model_id: str
    model_name: str
    mode: str
    learning_rate: float
    num_steps: int
    context_length: int
    prediction_length: int
    train_batch_size: int
    predict_batch_size: int
    sample_size: int
    ckpt_interval: int
    max_minutes_per_run: int
    quantile_levels: list[float]
    lora_r: int
    lora_alpha: int
    lora_dropout: float


@dataclass(frozen=True)
class EvalConfig:
    model_name: str
    split: str
    intermittent_zero_threshold: float
    sample_plot_series: int


def load_yaml(path: Path, cls: type[T]) -> T:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return cls(**raw)
