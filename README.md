# M5 Chronos-2 Fine-Tuning

Fine-tuning **`amazon/chronos-2`** with LoRA on the [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
dataset, plus a complete evaluation harness (official 12-level WRMSSE), naive
baselines, a label-free calibration stage, and M5 submission export.

The project is written as a small, testable package (`src/m5`) with one script per
pipeline stage, so every step can be re-run independently and every number in this
README can be reproduced.

---

## Results (test window `d_1914`–`d_1941`, 2016-04-25 → 2016-05-22)

All models are evaluated on the same 853,720 rows (30,490 series × 28 days) with the
official M5 WRMSSE: dollar-sales weights from the last 28 training days, RMSSE scales
from full history, and the unweighted mean over the 12 hierarchy levels.

| Model | WRMSSE ↓ | WAPE ↓ | Bias |
|---|---|---|---|
| Last value | 1.464 | 0.952 | +13.2% |
| Mean of last 28 days | 1.082 | 0.739 | −3.9% |
| **Repeat last week (seasonal naive)** | **0.870** | 0.862 | −7.4% |
| Chronos-2 LoRA (raw, mean of q0.1–q0.9) | 1.136 | **0.692** | −15.5% |
| Chronos-2 LoRA + global persistence calibration | 0.771 | 0.709 | −3.9% |
| **Chronos-2 LoRA + per-series persistence calibration** | **0.758** | 0.720 | −4.7% |
| Chronos-2 LoRA + oracle global scale *(upper bound, not a valid forecast)* | 0.748 | 0.719 | 0.0% |

WRMSSE by level for the raw, global and per-series calibrated forecasts:

| Level | Raw | Global | Per-series |
|---|---|---|---|
| total | 1.306 | **0.642** | 0.675 |
| state | 1.227 | 0.647 | 0.678 |
| store | 1.206 | 0.731 | 0.713 |
| cat | 1.305 | 0.706 | 0.697 |
| dept | 1.317 | 0.826 | 0.774 |
| state_cat | 1.214 | 0.708 | 0.706 |
| state_dept | 1.210 | 0.813 | 0.770 |
| store_cat | 1.151 | 0.767 | 0.733 |
| store_dept | 1.123 | 0.847 | 0.791 |
| item | 0.880 | 0.863 | 0.851 |
| item_state | 0.854 | 0.856 | 0.851 |
| series | 0.840 | 0.851 | 0.852 |
| **overall** | **1.136** | **0.771** | **0.758** |

### What this means

- The LoRA model has the **best WAPE of every method tested (0.692)** — its
  per-row shape is the most accurate — but it is **systematically under-forecast**:
  the exported point forecast is the mean of quantiles 0.1–0.9 (mean 1.219/series-day
  vs an actual 1.443), a lower-tail statistic on M5's zero-inflated, right-skewed
  sales.
- WRMSSE is dominated by aggregate levels, so that bias alone costs ~0.36 WRMSSE.
  A **label-free** level correction fitted on the last 28 observed days
  (forecast total 1.041M vs observed 1.184M) recovers most of it and moves the model
  from *worse than a weekly naive* to *clearly better than every baseline*.
- A **global** factor fixes the aggregate levels best (total 1.306 → 0.642) but slightly
  hurts per-series accuracy. A **per-series** factor (exact 28-day persistence, clipped
  to [0.5, 2]) reallocates across series and wins overall (0.758): it keeps almost all
  of the aggregate gain while bringing `item`/`series` levels below their raw values.
- The remaining gap to the 0.748 oracle is the residual −4% level bias, which comes
  from May's +4% seasonal lift that no label-free method can see. Fitting corrections
  on the labelled validation window (weekday / horizon / per-series) is the next step.

Bias is volume-dependent: the lowest volume decile is over-forecast (+42%) while the
top decile (51% of dollar sales) is under-forecast (−13%). The model regresses every
series toward a global mean, which is exactly what the per-series calibration targets.

---

## Pipeline

```
data/csv/*.csv
   │ 01_ingest.py        → data/interim/{calendar,sales,sell_prices}.parquet
   │ 02_build_long.py    → data/processed/long.parquet   (d_1 … d_1969, future targets null)
   │ 03_finetune.py      → artifacts/checkpoints/{best,latest}   (LoRA adapter)
   │ 04_predict_finetuned.py --split {val,test,future}
   │                     → artifacts/predictions/<model>__<split>.parquet
   │ 05_evaluate.py      → artifacts/metrics/{results,per_level,per_segment}.csv + plots
   │ 07_baselines.py     → naive baselines + evaluation
   │ 08_calibrate.py     → calibrated predictions + calibration.json + evaluation
   │ 09_submission.py    → deliverables/submission_<split>.csv (id, F1…F28)
   │ 06_package_deliverables.py → deliverables/m5_results.zip
```

### Dataset split

| Stage | Days | Meaning |
|---|---|---|
| Train / context | `d_1`–`d_1885` | 2011-01-29 → 2016-03-27 |
| Validation | `d_1886`–`d_1913` | 2016-03-28 → 2016-04-24 (28 days) |
| Test (public LB) | `d_1914`–`d_1941` | 2016-04-25 → 2016-05-22 (labelled) |
| Future | `d_1942`–`d_1969` | 2016-05-23 → 2016-06-19 (no labels; submission only) |

Scales use the first nonzero sale onward, per the official M5 rules. Weights use the
final 28 training days of dollar sales (`target × sell_price`).

---

## Setup

```bash
python -m pip install -r requirements.txt
uv tool install google-colab-cli   # only needed for the remote GPU stage
```

Data: download the M5 CSVs into `data/csv/` (`calendar.csv`, `sales_train_evaluation.csv`,
`sell_prices.csv`, optional `sample_submission.csv`). Set `M5_ROOT` to relocate the
project root; defaults to the repository directory.

## Run order

Local, CPU only:

```bash
python scripts/01_ingest.py
python scripts/02_build_long.py
python -m pytest -q
python scripts/07_baselines.py
python scripts/05_evaluate.py
python scripts/08_calibrate.py --scope series --shrink 0
python scripts/09_submission.py --split test      # 30,490 x F1..F28 validation ids
```

GPU (Colab T4; works on any CUDA machine with `chronos-forecasting>=3.0`):

```bash
python scripts/remote_run.py --stage all --keep-session
```

`remote_run.py` provisions a T4, installs pinned packages, uploads code + interim
data, runs the requested stage(s), downloads predictions, and stops the session only
when asked. Stages: `inspect`, `finetune`, `val`, `predict`, `zeroshot`, `future`, `all`.

Re-evaluating is idempotent: metrics are upserted per `(model, split)` and plots are
written per model, so baselines, zero-shot, fine-tuned and calibrated runs coexist in
`artifacts/metrics/`.

---

## Fine-tuning configuration

| Setting | Value |
|---|---|
| Base model | `amazon/chronos-2` |
| Adapter | LoRA, r=16, α=32, dropout=0.05 (attention q/k/v/o + output patch) |
| Training series | 3,000, stratified by `(store_id, cat_id)`, seed 42 |
| Context / horizon | 512 / 28 days |
| Batch size | 64 (train), 256 (predict) |
| Learning rate | 1e-4 |
| Steps | 1,000 on a T4 (383 s) |
| Validation loss | 0.758131 @ step 200 → 0.759077 @ step 1000 (**plateaued**) |
| Covariates | `sell_price`, `snap`, `event_name_1`, `event_type_1`, `wday`, `month`, `price_ratio` |

The checkpoint is selected on out-of-time validation loss. The plateau after ~200
steps means extra training on 3,000 series will not fix the level bias; data coverage,
LoRA scope/targets, and inference settings are the levers that matter.

## Calibration

`src/m5/models/calibrate.py` implements two calibrators.

**1. Persistence (label-free)** — usable today with no labels and no GPU:

1. Let the model forecast the 28 test days. Sum per series.
2. Take each series' observed total over the preceding 28 days.
3. Global factor = Σ observed / Σ forecast (here 1.1375).
4. Per-series option: `(observed + c) / (forecast + c)`, clipped to `[0.5, 2.0]`.
   `c=0` (`--shrink 0`) preserves the historical total almost exactly and is the best
   variant measured (0.758); larger `c` trades total accuracy for stability.

**2. Labeled (validation-fitted)** — needs one GPU pass over `d_1886`–`d_1913`:

```bash
python scripts/08_calibrate.py --method labeled --scope series --weekday --horizon
```

It fits a global ratio, optional day-of-week and horizon factors, and shrunk
per-series factors on the validation window, each normalised so the global level is
preserved. This can capture the weekend under-forecast and the May seasonal lift that
persistence cannot see. The code path is unit-tested but has not yet been fitted on
real validation predictions (pending GPU).

Both calibrators write `y_hat` and every quantile column, clip at 0, and save a JSON
reusable on the future window.

---

## Code layout

```
src/m5/
  config.py          dataclass config loaders (YAML)
  paths.py           project directory layout
  data/              ingest, calendar, splits, long-table builder
  models/
    chronos_io.py    pandas ⇄ Chronos dataframe boundary
    finetune.py      LoRA training, checkpoints, resume
    predict.py       batched inference for val/test/future
    calibrate.py     persistence calibration (global / per-series)
  eval/
    wrmsse.py        official 12-level WRMSSE
    metrics.py       WAPE, bias, segment metrics
    evaluate.py      orchestration + plots + CSV upsert
    baselines.py     last-value / mean-28 / weekly-naive
    submission.py    wide M5 submission writer + validation
  utils/             logging, batching, timers
scripts/             one entry point per stage (01…09, remote_run)
tests/               unit tests (calibration, baselines, submission, evaluation)
notebooks/           thin results viewer
```

## Reproducibility notes

- Pinned inference stack: `chronos-forecasting>=3.0,<4`, `peft`, `torch`, `polars`.
- `pytest` covers calibration arithmetic (persistence + labeled), baseline
  shapes/weekday mapping, submission format validation and the evaluate upsert path.
- All metrics are written as CSV under `artifacts/metrics/`; runs are additive, so the
  ablation table in this README can be rebuilt from a single `results.csv`.
- Raw data (~450 MB) and prediction parquet files are git-ignored; checkpoints and
  metrics are zipped into `deliverables/m5_results.zip`.
- The remaining GPU steps and their local follow-ups are documented in
  `deliverables/GPU_RUNBOOK.md`.

## Limitations

- The adapter saw ~10% of M5 series and 1,000 steps; it is a few-shot demonstration,
  not a competition-winning model. Top M5 solutions score ≈0.52 WRMSSE.
- The quantile head is under-dispersed on M5; the raw point forecast is unusable
  without level calibration.
- Zero-shot Chronos-2 comparisons and validation-window predictions are still pending
  (they need ~15 min of GPU).
- Future prices are forward-filled from the last known price, so price shocks in the
  forecast window are not modelled.
- Evaluation uses the official M5 WRMSSE; the 12-level overall is the unweighted mean
  of level scores, matching the competition definition.
