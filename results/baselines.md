# Baselines — test set A (simulated, held-out episodes)

> Superseded by `runs.md`. These are v1 simulator numbers (9 features, before the
> volume and ATR leakage fixes). Kept for the record; do not cite.

Task: classify the market regime 30 bars ahead (TREND / RANGE / CRISIS)
from 9 indicator features computed on the prior 60 bars.
Split: 105 train / 22 val / 23 test episodes, split by episode before any adaptation.

| Baseline | n | Accuracy | Macro-F1 | CRISIS recall | Notes |
|---|---|---|---|---|---|
| Majority class | 6,762 | 45.34% | — | 0% | floor |
| LightGBM (9 features) | 6,762 | 67.48% | 0.66 | 69.52% | trained on 30,870 rows |
| Qwen3.5-4B zero-shot | 500 | 54.60% | 0.40 | 1.20% | no training; 100% format compliance |

Qwen3.5-4B prediction spread: TREND 309 | RANGE 189 | CRISIS 2
LightGBM feature importance (gain): atr_pct 110k, eff_ratio_30 32k, vwap_dist 31k, adx_14 15k

Note: LightGBM is trained, the base LLM is zero-shot — not a like-for-like
comparison. The fair comparison is fine-tuned 4B vs LightGBM, both trained
on the same data.
