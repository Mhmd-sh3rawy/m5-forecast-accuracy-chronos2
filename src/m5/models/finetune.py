from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import polars as pl
import torch

from m5.config import DataConfig, FinetuneConfig
from m5.data.sampling import sample_stratified_series
from m5.data.splits import get_split_frames
from m5.models.chronos_io import df_to_prepared_inputs
from m5.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_LORA_TARGETS = [
    "self_attention.q",
    "self_attention.v",
    "self_attention.k",
    "self_attention.o",
    "output_patch_embedding.output_layer",
]


def _append_log(log_csv: Path, row: dict[str, object]) -> None:
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_csv.exists()
    with log_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss", "elapsed_s"])
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_finetune(
    long_parquet: Path,
    calendar_parquet: Path,
    checkpoints_dir: Path,
    metrics_dir: Path,
    data_cfg: DataConfig,
    ft_cfg: FinetuneConfig,
) -> Path:
    """Fine-tune Chronos-2 with LoRA/full mode on a stratified sample, with chunked resume."""
    from chronos import Chronos2Pipeline
    from transformers import TrainerCallback

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    done_marker = checkpoints_dir / "DONE"
    best_dir = checkpoints_dir / "best"
    latest_dir = checkpoints_dir / "latest"
    state_file = checkpoints_dir / "ckpt_state.json"

    if done_marker.exists() and best_dir.exists():
        log.info("Fine-tuning already complete (%s); skipping.", best_dir)
        return best_dir

    torch.manual_seed(ft_cfg.seed)
    state = (
        json.loads(state_file.read_text(encoding="utf-8"))
        if state_file.exists()
        else {"steps_done": 0, "best_val_loss": float("inf")}
    )

    sample_ids = sample_stratified_series(long_parquet, ft_cfg.sample_size, seed=ft_cfg.seed)
    log.info("Sampled %d stratified series for fine-tuning.", len(sample_ids))

    ctx_df, fut_df, actuals_df = get_split_frames(
        long_parquet=long_parquet,
        calendar_parquet=calendar_parquet,
        split="val",
        train_cutoff_d=data_cfg.train_cutoff_d,
        val_end_d=data_cfg.val_end_d,
        test_end_d=data_cfg.test_end_d,
        covariates=data_cfg.covariates,
        series_ids=sample_ids,
    )

    fut_with_target = fut_df.join(actuals_df, on=["series_id", "timestamp"], how="inner").select(ctx_df.columns)
    val_full = pl.concat([ctx_df, fut_with_target], how="vertical").sort(["series_id", "timestamp"])

    train_inputs = df_to_prepared_inputs(ctx_df, data_cfg.covariates, ft_cfg.prediction_length)
    val_inputs = df_to_prepared_inputs(val_full, data_cfg.covariates, ft_cfg.prediction_length)
    log.info("Prepared %d train series and %d val series.", len(train_inputs), len(val_inputs))

    use_cuda = torch.cuda.is_available()
    device_map = "cuda" if use_cuda else "cpu"
    load_source = str(latest_dir) if latest_dir.exists() else ft_cfg.model_id
    log.info("Loading Chronos2Pipeline from %s (device=%s)", load_source, device_map)
    pipeline = Chronos2Pipeline.from_pretrained(load_source, dtype=torch.float32, device_map=device_map)

    log_csv = metrics_dir / "finetune_log.csv"
    run_start = time.time()
    max_seconds = ft_cfg.max_minutes_per_run * 60

    class CsvLogCallback(TrainerCallback):
        def __init__(self, step_offset: int) -> None:
            self.step_offset = step_offset
            self.last_train_loss: object = ""

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            if "loss" in logs:
                self.last_train_loss = round(float(logs["loss"]), 6)
            if "eval_loss" in logs:
                _append_log(
                    log_csv,
                    {
                        "step": self.step_offset + int(state.global_step),
                        "train_loss": self.last_train_loss,
                        "val_loss": round(float(logs["eval_loss"]), 6),
                        "elapsed_s": round(time.time() - run_start, 2),
                    },
                )

    while state["steps_done"] < ft_cfg.num_steps:
        elapsed = time.time() - run_start
        if elapsed >= max_seconds and state["steps_done"] > 0:
            log.info("Reached max_minutes_per_run (%.1f min); pausing cleanly for resume.", elapsed / 60)
            break

        chunk_steps = min(ft_cfg.ckpt_interval, ft_cfg.num_steps - state["steps_done"])
        cb = CsvLogCallback(step_offset=int(state["steps_done"]))
        trainer_dir = checkpoints_dir / f"trainer_step_{state['steps_done'] + chunk_steps}"

        lora_cfg = (
            {
                "r": ft_cfg.lora_r,
                "lora_alpha": ft_cfg.lora_alpha,
                "lora_dropout": ft_cfg.lora_dropout,
                "target_modules": DEFAULT_LORA_TARGETS,
            }
            if ft_cfg.mode == "lora"
            else None
        )

        pipeline = pipeline.fit(
            inputs=train_inputs,
            prediction_length=ft_cfg.prediction_length,
            validation_inputs=val_inputs,
            finetune_mode=ft_cfg.mode,
            lora_config=lora_cfg,
            context_length=ft_cfg.context_length,
            learning_rate=ft_cfg.learning_rate,
            num_steps=chunk_steps,
            batch_size=ft_cfg.train_batch_size,
            output_dir=trainer_dir,
            callbacks=[cb],
            fp16=use_cuda,
            logging_steps=50,
            eval_steps=chunk_steps,
            save_steps=chunk_steps,
            save_total_limit=1,
        )

        # Save lightweight checkpoint and clean up temporary HF trainer output dir.
        pipeline.save_pretrained(latest_dir)
        shutil.rmtree(trainer_dir, ignore_errors=True)
        state["steps_done"] += chunk_steps

        # Check last logged val_loss to update best checkpoint.
        val_losses = []
        if log_csv.exists():
            with log_csv.open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["val_loss"]:
                        val_losses.append(float(r["val_loss"]))
        cur_val = val_losses[-1] if val_losses else float("inf")
        if cur_val <= state["best_val_loss"] or not best_dir.exists():
            state["best_val_loss"] = cur_val
            pipeline.save_pretrained(best_dir)
            log.info("Updated best checkpoint at step %d (val_loss=%.6f)", state["steps_done"], cur_val)

        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        log.info("Checkpoint saved at step %d/%d", state["steps_done"], ft_cfg.num_steps)

        # Reload merged model onto GPU for next chunk if continuing.
        if state["steps_done"] < ft_cfg.num_steps:
            pipeline = Chronos2Pipeline.from_pretrained(str(latest_dir), dtype=torch.float32, device_map=device_map)

    if state["steps_done"] >= ft_cfg.num_steps:
        done_marker.write_text("done\n", encoding="utf-8")
        log.info("Fine-tuning finished all %d steps.", ft_cfg.num_steps)

    return best_dir
