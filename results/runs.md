# All training runs

Configs below are read from each released adapter's `adapter_config.json` and
`trainer_state.json` — what actually ran, not what was requested.

| # | artifact | base | r | alpha | dropout | modules | epochs | steps | trained on |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `hydra-4b-1ep-r8-drop00` | 4B | 8 | 8 | 0.00 | 2 | 1 | 118 | seed 32,970 |
| 2 | `hydra-4b-1ep-r8-drop10` | 4B | 8 | 8 | 0.10 | 2 | 1 | 118 | seed 32,970 |
| 3 | `hydra-4b-adapted` | 4B | 48 | 96 | 0.05 | 7 | 6 | 708 | expanded 45,042 |
| 4 | `hydra-4b-control` | 4B | 32 | 64 | 0.05 | 7 | 2 | 100 | seed 32,970 |
| 5 | **`hydra-2b-adapted`** | **2B** | **64** | **128** | **0.05** | **7** | **4** | **472** | **seed 32,970** |
| 6 | `hydra-2b-v3` | 2B | 32 | 64 | 0.00 | 7 | 2 | 116 | v3 ablation 39,275 |

Run 5 is the released model.

## Scores

500-row sample of test set A, seed 42, greedy, `max_new_tokens=48`, identical
system prompt. Majority class on this sample: 43.20%.

| # | run | acc % | macro-F1 | CRISIS % | fmt % |
|---|---|---|---|---|---|
| — | majority class | 43.20 | — | 0.00 | — |
| — | 2B base, no adapter | 53.00 | 0.39 | 0.00 | 100.0 |
| — | 4B base, no adapter | 58.80 | 0.45 | 3.30 | 100.0 |
| 1 | 4B 1ep r8 drop00 | 58.60 | 0.45 | 3.30 | 100.0 |
| 2 | 4B 1ep r8 drop10 | 58.60 | 0.45 | 3.30 | 100.0 |
| 3 | 4B 6ep r48 expanded | 58.00 | 0.53 | 26.37 | 100.0 |
| 4 | 4B 2ep r32 seed | 58.80 | 0.56 | 45.05 | 100.0 |
| 5 | **2B 4ep r64 seed** | **62.80** | **0.59** | **39.56** | 100.0 |
| 6 | 2B 2ep r32 v3 ablation | 54.20 | 0.40 | 0.00 | 100.0 |
| — | LightGBM, 10 features, 7,222 rows | 63.25 | 0.61 | 55.97 | — |

## Requested vs actual

Recorded for two runs:

| run | requested | actually ran |
|---|---|---|
| 5 | 2 epochs, r=32, alpha 64 | 4 epochs, r=64, alpha 128 |
| 6 | 4 epochs, r=64, alpha 128, lr 1e-5, dropout 0.05, n_evals 8 | 2 epochs, r=32, alpha 64, lr 1e-4, dropout 0.00, n_evals 5 |

Requests for runs 1–4 were not recorded; only the actual configs above are
claimed. Runs 1 and 2 attached **2** target modules rather than 7, which is
the most likely reason both produced output byte-identical to the base model.

**No two runs differ in exactly one variable.** Run 4 vs run 3 changes data,
rank and epochs together; run 5 vs run 6 changes data, rank, epochs, learning
rate and dropout together. The isolated effect of the Adaptive Data expansion
is therefore **unmeasured**, and so is the isolated effect of the v3
rationale rewrite.

## AutoScientist win rate vs task metric

| run | win rate (base / adapted) | macro-F1 |
|---|---|---|
| 3 | 83 / 17 | 0.53 |
| 5 | 40 / 60 | 0.59 |
| 6 | 49 / 52 | 0.40 |

Uncorrelated, and inverted between runs 5 and 6: the run with the better
domain win rate lost 0.19 macro-F1. Win rate was not used to select the
released model.

## Debugging notes worth keeping

- **Silent no-op adapter.** PEFT attached 256 modules and reported success
  while skipping every key, because the export writes
  `model.language_model.*` and the loaded model expects `model.*`. Logit delta
  was exactly 0.0 and eval numbers matched the base byte for byte. Fixed with
  a manual remap plus `assert n == len(sd)` and a per-run
  `assert delta > 0`. Cost about an hour before it was noticed.
- **Non-reproducible splits.** `split.py` iterated a set of episode ids;
  Python string hashing is randomised per process, so splits changed between
  runs with the same seed. Fixed with `sorted(..., key=int)`.
- **All-NaN ADX.** A numpy array was wrapped in a `pd.Series` without an
  index, so it never aligned with ATR and `dropna()` removed 49 of 50
  episodes — 294 rows survived instead of ~14,000.
- **Reasoning-model preamble.** The base model emitted "Thinking Process:"
  and scored 0% format compliance until `enable_thinking=False` was passed
  with a `TypeError` fallback and `<think>` blocks were stripped.
