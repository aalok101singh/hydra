# HYDRA — intraday market regime classifier

HYDRA reads ten technical indicators from a single intraday snapshot and
classifies the market regime 30 bars ahead as **TREND**, **RANGE** or
**CRISIS**, returning a strategy route and a one-sentence rationale grounded
only in figures present in its input.

```
REGIME: CRISIS
ROUTE: cash
WHY: Volatility index up 68% on the day is a warning while ATR at 0.26% of
     price is wide. Go to cash until conditions settle.
```

The released model is a LoRA adapter on Qwen3.5-2B, fine-tuned on Adaption
Labs. Against the untuned base it lifts macro-F1 from 0.39 to 0.59 and CRISIS
recall from **0% to 39.6%** — the base model never predicts CRISIS once in 500
test rows.

Trained and evaluated entirely on **simulated** data. No NSE data, raw or
derived, is used or redistributed.

| | |
|---|---|
| Weights | https://huggingface.co/aalok101singh/hydra-2b-regime |
| Weights (mirror) | https://www.kaggle.com/datasets/aaloksingh11/hydra-2b |
| Dataset | https://www.kaggle.com/datasets/aaloksingh11/hydra-regime-seed |
| Model card | [MODEL_CARD.md](MODEL_CARD.md) |
| Dataset card | [DATASET_CARD.md](DATASET_CARD.md) |
| All runs | [results/runs.md](results/runs.md) |

## Reproduce the dataset

```
pip install -r requirements.txt
python scripts/reproduce.py
```

Runs simulator → features → split → format → gate, then verifies the output
against committed content hashes. A passing run means you regenerated the
exact dataset the released adapter was trained on.

## Evaluate

`notebooks/eval.py` loads the base model, attaches the adapter and scores 500
held-out rows. It asserts the adapter is not a silent no-op before scoring —
an earlier run of this project reported base-identical numbers for an hour
because PEFT skipped every key in the exported checkpoint.

## Not investment advice

HYDRA labels market conditions. It does not size positions, manage risk or
place orders, and it has never been backtested against a live strategy. It is
an indicator-reading assistant trained on synthetic data, and nothing it
outputs is a recommendation to trade.
