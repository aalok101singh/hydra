# Dataset card — hydra-regime-seed

Prompt/completion pairs for intraday market regime classification, generated
from a regime-switching price simulator. **Fully synthetic.** No exchange data
is used, redistributed or derived.

- 32,970 training rows · 7,222 test rows (test set A)
- One row = one intraday snapshot, 10 indicator features, a 30-bar-ahead
  regime label, a route, and a grounded rationale
- Language: English. Domain: market analysis.

## Why synthetic

NSE market data may not be redistributed, raw or derived — a features-and-
labels release is still a derived dataset and equally prohibited. Publishing
weights and data openly is a submission requirement, so the only lawful path
was to generate the market. The organisers confirmed synthetic training data
was acceptable before this dataset was built.

## The simulator

`src/simulator.py`, pure stdlib, seed 42. 150 episodes × 375 one-minute bars
= 56,250 bars.

- Three-state Markov regime process (TREND / RANGE / CRISIS) with persistence
  tuned so runs exceed the 30-bar label horizon
- Ornstein-Uhlenbeck mean reversion inside RANGE, anchored per episode
- Student-t(3) innovations for fat tails; jump component inside CRISIS
- U-shaped intraday volatility
- Weekly expiry: Thursday pinning toward a blended strike anchor
- Forward-looking volatility index that anticipates regime change, with
  episode-level level shifts and observation noise

### Realism against stylised facts

| statistic | simulator |
|---|---|
| daily volatility | 1.69% |
| return kurtosis | 24.5 |
| return autocorrelation (lag 1) | 0.031 |
| absolute-return autocorrelation (lag 1) | 0.21 |
| intraday volatility, open/mid/close | 10.2 / 7.7 / 9.6 bps |
| overnight gap sigma | 0.38% |

Fat tails, near-zero return autocorrelation with strong volatility
clustering, and a U-shaped session — the properties that matter for this task.

### Leakage audit

Best achievable 3-class accuracy from any **single** feature, using the best
two thresholds, against a 41.4% majority baseline:

| feature | single-feature accuracy |
|---|---|
| volume | 56.1% |
| volatility index | 50.9% |
| bar range | 57.1% |

An earlier simulator version leaked badly — volume alone reached **100%**,
because volatility was written into volume without noise. ATR was also dead,
since every bar had an identical high-low range. Both were fixed before any
model was trained. The numbers above are post-fix.

## Features

`rsi_14`, `atr_pct`, `adx_14` (Wilder EWM), `bb_z`, `vwap_dist`, `vol_idx`,
`vol_idx_change_pct`, `orb_pos`, `eff_ratio_30` (Kaufman), `days_to_expiry`.

All features use `.shift(1)`; the label uses `.shift(-30)`. Features see only
the past, labels only the future.

## Splits

Episode-level, performed **before** any adaptation or expansion:
105 train / 22 validation / 23 test episodes. No episode appears in two
splits, so no intraday autocorrelation crosses the boundary. Episode ordering
is sorted numerically — an earlier version used set iteration order, which is
hash-randomised per process and made splits non-reproducible across runs.

## Class balance

| split | TREND | RANGE | CRISIS |
|---|---|---|---|
| train (32,970) | 12,995 | 13,670 | 6,305 |
| test A (7,222) | 2,973 | 2,993 | 1,256 |

## Quality gates

`src/check_seed.py` runs on every generated file:

| gate | result |
|---|---|
| schema violations | 0 (0.00%) |
| figures in rationale absent from prompt | 0 (0.00%) |
| bucket/rationale contradictions | 90 (0.27%) |
| label→route pairs | 3, all correct, zero off-diagonal |

The 0.27% are rows where ATR is bucketed "low" in the prompt while the
rationale describes conditions as disorderly. Known, unfixed, disclosed.

## Adaptive Data expansion

The seed was expanded on the Adaption Labs platform to 46,534 rows, then
filtered by `src/filter_adapted.py` to 45,042.

| | rows | |
|---|---|---|
| originals, untouched | 32,970 | label distribution unchanged |
| generated task rows | 6,594 | |
| retention rows | 6,970 | math, code, corporate, science — anti-forgetting, outside our schema |

Preservation check on the 39,564 task rows:

| failure | rows | rate |
|---|---|---|
| invented label (BLOWOFF, CLIMAX, MANIA, EXHAUSTION) | 40 | 0.10% |
| route mismatched to label | 754 | 1.91% |
| figure in rationale absent from prompt | 698 | 1.76% |
| **kept** | **38,072** | **96.23%** |

All 1,492 drops originated in the 6,594 generated rows — a **22.6% failure
rate on generated data**. Originals were unaffected.

The released model was trained on the **unexpanded seed**, because the
expanded run scored lower (0.53 macro-F1 / 26.4% CRISIS versus 0.56 / 45.1%).
That comparison is confounded by simultaneous rank and epoch changes; see the
model card.

## Ablation: diverse rationales (`data/v3_ablation/`)

A second generator (`src/format_seed_v3.py`) replaces the six rationale
templates with per-feature clause pools selected by z-score, plus a concessive
frame for rows where no indicator supports the forward label.

| | seed (released) | v3 ablation |
|---|---|---|
| rows | 32,970 | 39,275 (CRISIS oversampled 2×) |
| unique rationales | 6 templates | 39,231 of 39,275 |
| distinct 4-word openings | 6 | 10,754 |
| hallucinated figures | 0.00% | 0.00% |
| contradictions | 0.27% | 0.00% |
| **macro-F1 of model trained on it** | **0.59** | **0.40** |

Better by every data-quality measure, worse by the only measure that counts.
See the model card for the mechanism.

## Reproduce

```
python scripts/reproduce.py
```

Verifies output against committed content hashes. Deterministic in content,
not in bytes: raw float columns differ at ~the 13th decimal between Windows
and Linux numpy builds, and the `.1f`/`.2f` rounding used to build prompts
absorbs this entirely, so prompts, completions and labels are identical
everywhere.

## Limitations

- Synthetic. Calibrated against stylised facts, not fitted to any real
  instrument. A model trained here has no demonstrated transfer to live data.
- Rationales are rule-generated and grounded, but they are not reasoning.
- Expiry, session shape and volatility levels are modelled on Indian index
  intraday conventions; other markets are not represented.
- 0.27% contradiction rate, disclosed above.

## Figures

All charts below were generated on the Adaption Labs platform from the
uploaded datasets, not drawn locally.

### Released seed, before expansion

![Completion lengths: four discrete word counts](visualise/before_expand/Distribution%20of%20completion%20lengths.png)

Completion length takes only four values — 33, 40, 43 and 46 words. This is
the six-template rationale generator seen directly: every row is one of a
handful of fixed shapes. It is also, per the model card, the property that
made the dataset trainable.

![Completions by market regime label](visualise/before_expand/Completions%20by%20market%20regime%20label.png)
![Prompts by ADX trend strength](visualise/before_expand/Prompts%20by%20ADX%20trend%20strength.png)

### After Adaptive Data expansion

![Completion lengths after expansion: long tail to 600+ words](visualise/after_expand/Distribution%20of%20completion%20lengths.png)

The task rows stay at 25–49 words while a tail runs out past 600. That tail is
the 6,970 retention rows — math, code, corporate and science content injected
to prevent catastrophic forgetting. They sit outside our schema by design,
which is why `filter_adapted.py` passes them through unvalidated.

![Regime labels across completions](visualise/after_expand/Regime%20labels%20across%20completions.png)
![Prompts by ADX trend bucket](visualise/after_expand/Prompts%20by%20ADX%20trend%20bucket.png)

### v3 ablation dataset

Measured on a 5,000-row sample of the 39,275-row set; the counts shown are
sample counts, not dataset totals.

![Rationale character lengths: continuous distribution](visualise/Distribution%20of%20rationale%20character%20lengths.png)

Continuous from 85 to 300 characters, mean 195.5. Compare with the four
spikes in the released seed above.

![Most frequent four-word rationale openings](visualise/Most%20frequent%20four-word%20WHY%20openings%20among%201%2C142%20distinct%20openings.png)

1,142 distinct four-word openings in the sample (10,754 across the full set).
The most frequent, "Surface conditions look orderly", accounts for ~8.4% of
rows — it is the CRISIS concessive frame, the one fixed sentence shape the v3
generator retains.

![Regime labels](visualise/Regime%20labels%20across%205%2C000%20rows.png)
![Regime to route mapping: clean diagonal](visualise/Regimes%20and%20their%20assigned%20routes.png)

Zero off-diagonal entries: every regime maps to its expected route across the
whole dataset.
