# Summary — M5 Chronos-2 Fine-Tuning

## Goal

Fine-tune `amazon/chronos-2` with LoRA on the M5 daily-sales hierarchy and evaluate
it against naive baselines on the labelled test window (`d_1914`–`d_1941`).

## What was built

- Ingest → parquet, a single tidy long table (`d_1`–`d_1969`, 47.7M rows) with future
  covariates (price, SNAP, events, calendar) and null future targets.
- LoRA fine-tuning on a stratified 3,000-series sample, selected on an out-of-time
  validation window (`d_1886`–`d_1913`).
- Batched inference for the validation, test and future windows with quantile output
  (0.1–0.9), per-store batching and resumable part files.
- Official 12-level WRMSSE, WAPE and bias, per-level / per-segment CSVs and plots.
- Naive baselines (last value, mean-28, weekly naive) evaluated on the same rows.
- A label-free persistence calibration that corrects forecast level without labels.
- A validated M5 wide-submission writer (`id, F1…F28`).
- Unit tests for calibration, baselines, submission and evaluation upsert.

## Headline result

| Model | WRMSSE ↓ | WAPE ↓ | Bias |
|---|---|---|---|
| Repeat last week | 0.870 | 0.862 | −7.4% |
| Chronos-2 LoRA (raw) | 1.136 | **0.692** | −15.5% |
| Chronos-2 LoRA + global calibration | 0.771 | 0.709 | −3.9% |
| **Chronos-2 LoRA + per-series calibration** | **0.758** | 0.720 | −4.7% |
| Chronos-2 LoRA + oracle scale | 0.748 | 0.719 | 0.0% |

The model has the best WAPE of all methods but under-forecasts the level by 15.5%.
Because WRMSSE is dominated by aggregate levels, that bias made it lose to a weekly
naive despite far better per-row accuracy. A label-free calibration fitted on the
preceding 28 observed days fixes the level and moves the model ahead of every
baseline. The global factor is best on aggregates (total 1.306 → 0.642); the
per-series factor (exact persistence, clipped to [0.5, 2]) is best overall at 0.758,
keeping the aggregate gain while recovering `item`/`series` accuracy. The oracle-scale
run (0.748) bounds what better calibration can add: the residual gap is May's +4%
seasonal lift, which no label-free method can observe.

## Key diagnostics

- `y_hat` = mean of q0.1–q0.9: mean 1.219 vs actual 1.443; median is 0.974 (−32%).
  The quantile head is under-dispersed; the point statistic sits in the lower tail.
- Bias by volume decile: smallest decile +42%, top decile (51% of sales) −13%.
  The model regresses every series toward a global mean.
- Bias by weekday: weekdays −6…−18%, weekend −18…−24% (weekend uplift too weak).
- Daily total forecast-vs-actual correlation: 0.881.
- Validation loss plateaus after ~200 steps (0.75813 → 0.75908 at step 1000).

## Decisions and trade-offs

- **Test window** = `d_1914`–`d_1941`, the official M5 public-LB window and the only
  labelled window. `d_1942`–`d_1969` is for submission only and cannot be scored.
- **Calibration is fitted without labels** (persistence of the last 28 days), so it is
  honest and GPU-free. It is applied to all quantile columns, not just `y_hat`.
- **Per-series calibration** (`--scope series --shrink 0`) is the best measured variant:
  it preserves the historical total and reallocates across series, improving both
  aggregate and per-item levels. A validation-fitted variant with weekday/horizon
  factors is implemented and unit-tested, awaiting one GPU pass.

## Still open

1. Validation-window predictions with the best adapter → fit a labeled calibration on
   `d_1886`–`d_1913` and apply it to test (`--method labeled --weekday --horizon`).
2. Zero-shot `amazon/chronos-2` on the test window (missing ablation).
3. `cross_learning=True` and wider quantile levels (0.01–0.99) smoke tests.
4. Future-window predictions (`d_1942`–`d_1969`) for an official submission CSV.
5. Optional retrain: 10k sales-weighted series, r=32, 2–3k steps, select on val WRMSSE.

All five need GPU; total ≈15 min of inference plus an optional retrain. The local
pipeline, calibration, evaluation, tests and packaging are complete.

## Reproduction

```bash
python scripts/01_ingest.py
python scripts/02_build_long.py
python -m pytest -q
python scripts/07_baselines.py
python scripts/05_evaluate.py
python scripts/08_calibrate.py --scope global
python scripts/06_package_deliverables.py
```

Remote GPU stages: `python scripts/remote_run.py --stage all`.
