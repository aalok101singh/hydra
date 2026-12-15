# Baselines — test set A (simulated v2, held-out episodes)

Task: classify the market regime 30 bars ahead (TREND / RANGE / CRISIS)
from 10 indicator features computed on the prior 60 bars.
Split: 105 train / 22 val / 23 test episodes, split by episode before any adaptation.

| Baseline | n | Accuracy | Macro-F1 | CRISIS recall | Notes |
|---|---|---|---|---|---|
| Majority class | 7,222 | 41.44% | — | 0% | floor |
| LightGBM (10 features) | 7,222 | 63.25% | 0.61 | 55.97% | trained on 32,970 rows |
| Qwen3.5-4B zero-shot | 500 | 58.80% | 0.45 | 3.30% | no training; 100% format compliance |

Qwen3.5-4B prediction spread: TREND 261 | RANGE 235 | CRISIS 4
LightGBM feature importance (gain): atr_pct 110k, eff_ratio_30 32k, vwap_dist 31k,
days_to_expiry 20k, vol_idx_change_pct 17k, adx_14 16k, vol_idx 15k

Note: LightGBM is trained, the base LLM is zero-shot — not like-for-like.
Majority on the 500-row LLM subsample was 43.20%.
