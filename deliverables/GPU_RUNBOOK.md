# GPU runbook (≈20 min on a free T4)

Everything local that does not need a GPU is already done (baselines, calibration,
evaluation, tests, packaging). The remaining steps need one short GPU session:
validation predictions, a zero-shot ablation, and the future-window submission.

If the original Colab account is still quota-blocked, switch the CLI to another
Google account:

```bash
colab logout
colab login            # pick the other Google account in the browser
```

Then run one combined stage (it reuses the local adapter and skips work that already
exists locally):

```bash
python scripts/remote_run.py --session m5-ft2 --stage all --keep-session
```

What it does, in order:

| Step | Remote script | Output (downloaded locally) |
|---|---|---|
| provision T4 + install `chronos-forecasting>=3.0,<4`, `peft`, `polars` | — | — |
| upload code, interim parquet, `long.parquet`, adapter | — | — |
| validation inference (d_1886–1913) | `04_predict_finetuned.py --split val` | `chronos2_ft_cov__val.parquet` |
| zero-shot inference (d_1914–1941) | `04_predict_finetuned.py --model-name chronos2_zeroshot` | `chronos2_zeroshot__test.parquet` |
| future inference (d_1942–1969) | `04_predict_finetuned.py --split future` | `chronos2_ft_cov__future.parquet` |
| test inference | skipped, already local | — |

When it finishes, stop the session in Colab (or `colab stop -s m5-ft2`). If you keep
it alive for a retrain, re-use it with `--reuse-session --skip-data-upload`.

## After the GPU session (all local)

1. Validation-fitted calibration on test (global + weekday + horizon + per-series):

   ```bash
   python scripts/08_calibrate.py --method labeled --scope series --shrink 0 --weekday --horizon
   ```

   Evaluate variants and keep the best:

   ```bash
   python scripts/08_calibrate.py --method labeled --scope global --weekday
   python scripts/08_calibrate.py --method labeled --scope global
   ```

2. Zero-shot ablation:

   ```bash
   python scripts/05_evaluate.py --model-name chronos2_zeroshot --split test
   ```

3. Official submission for the unlabelled window:

   ```bash
   python scripts/09_submission.py --split future
   # → deliverables/submission_future.csv  (30,490 x F1..F28, ids *_evaluation)
   ```

4. Repackage:

   ```bash
   python scripts/06_package_deliverables.py
   ```

All of these are additive: `artifacts/metrics/results.csv` will contain every model
(`baseline_*`, `chronos2_ft_cov`, `chronos2_ft_cov_cal_*`, `chronos2_zeroshot`, ...)
side by side, and the README ablation table can be regenerated from it.

## Optional: retrain (1–2 h)

Only worth it if time allows. Suggested changes, in order of expected value:

1. Increase `sample_size` to 10,000 and sample series by **dollar sales** instead of
   uniformly, so the high-volume series that dominate WRMSSE are seen more often.
2. LoRA on all linear layers, `lora_r: 32`, `lora_alpha: 64`.
3. Learning-rate sweep: `5e-5`, `1e-4`, `2e-4`; 2,000–3,000 steps with early stopping.
4. Select the checkpoint on **validation WRMSSE** (`scripts/05_evaluate.py --split val`)
   rather than validation loss; the loss plateau at step 200 did not correspond to the
   best aggregate forecast.
5. Re-run calibration after retraining; the bias direction may change.

Keep the retrained adapter only if the calibrated test WRMSSE beats 0.748 (the current
oracle-scale bound).
