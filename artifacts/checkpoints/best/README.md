---
base_model: amazon/chronos-2
library_name: peft
tags:
- chronos-2
- lora
- time-series
- m5
---

# Chronos-2 LoRA adapter — M5 daily sales

LoRA adapter for `amazon/chronos-2`, fine-tuned on a stratified sample of the M5
daily-sales hierarchy with future covariates (price, SNAP, calendar events,
day-of-week, month, price ratio).

## Training

- 3,000 series stratified by `(store_id, cat_id)`, seed 42
- Context 512 days, horizon 28 days, batch size 64
- LoRA r=16, alpha=32, dropout=0.05 on attention q/k/v/o and the output patch layer
- 1,000 steps at LR 1e-4 on a Colab T4 (383 s); best validation loss 0.758131 at step 200
- Best checkpoint selected by out-of-time validation loss (d_1886–d_1913)

## Evaluation (M5 test window d_1914–d_1941)

Raw adapter: WRMSSE 1.136, WAPE 0.692, bias -15.5%.

The point forecast exported by the adapter is the mean of quantiles 0.1–0.9. It is
systematically low; a label-free per-series persistence calibration raises WRMSSE to
**0.758** (WAPE 0.720, bias -4.7%), and a global factor gives 0.771. The oracle best
single scale is 0.748. See `artifacts/metrics/results.csv` for every variant.

## Usage

```python
from chronos import Chronos2Pipeline

pipe = Chronos2Pipeline.from_pretrained("artifacts/checkpoints/best", device_map="cuda")
```

Known future covariates used during fine-tuning: `sell_price`, `snap`,
`event_name_1`, `event_type_1`, `wday`, `month`, `price_ratio`.

## Limitations

- Fine-tuned on ~10% of M5 series and only 1,000 LoRA steps; the validation loss
  plateaus after ~200 steps.
- The quantile head is under-dispersed on M5; calibration is required for a usable
  point forecast.
- Future prices are forward-filled from the last known price; the adapter was not
  trained on price shocks beyond the training window.
