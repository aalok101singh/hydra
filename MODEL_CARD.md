# Model card — hydra-2b-regime

LoRA adapter on **Qwen3.5-2B** that classifies intraday market regime 30 bars
ahead and emits a routing decision with a grounded rationale.

- **Developed by:** Aalok Singh
- **Built for:** HackCulture × Adaption Labs, Adaptive Intelligence Challenge, December 2026
- **Base model:** `Qwen/Qwen3.5-2B` 
- **Adapter:** LoRA, r=64, alpha=128, dropout 0.05, 7 target modules
  (`q,k,v,o,gate,up,down_proj`), 4 epochs, 472 steps
- **Trained on:** Adaption Labs AutoScientist, SFT, `train_seed.jsonl` (32,970 rows)
- **Licence:** inherits the base model's licence

## Output schemas

```
REGIME: <TREND|RANGE|CRISIS>
ROUTE: <trend_momentum|mean_reversion|cash>
WHY: <one or two sentences>
```

Regime maps to route 1:1 by construction — TREND→trend_momentum,
RANGE→mean_reversion, CRISIS→cash. The route carries no information beyond
the label; it exists so the output is directly consumable by a desk.

## Results

All LLM rows: 500-row sample of held-out test set A, `random.seed(42)`,
greedy decoding, `max_new_tokens=48`, identical system prompt. UNKNOWN
predictions count as wrong. Majority class on this sample is 43.20%.

| run | acc % | macro-F1 | CRISIS recall % | format % |
|---|---|---|---|---|
| majority class | 43.20 | — | 0.00 | — |
| **Qwen3.5-2B base, no adapter** | 53.00 | 0.39 | **0.00** | 100.0 |
| Qwen3.5-4B base, no adapter | 58.80 | 0.45 | 3.30 | 100.0 |
| 4B · 1ep · r8 · dropout 0.00 | 58.60 | 0.45 | 3.30 | 100.0 |
| 4B · 1ep · r8 · dropout 0.10 | 58.60 | 0.45 | 3.30 | 100.0 |
| 4B · 6ep · r48 · expanded data | 58.00 | 0.53 | 26.37 | 100.0 |
| 4B · 2ep · r32 · seed data | 58.80 | 0.56 | 45.05 | 100.0 |
| **2B · 4ep · r64 · seed data — RELEASED** | **62.80** | **0.59** | **39.56** | 100.0 |
| 2B · 2ep · r32 · diverse-rationale ablation | 54.20 | 0.40 | 0.00 | 100.0 |
| LightGBM, 10 features (reference) | 63.25 | 0.61 | 55.97 | — |

Released model, per class: TREND f1 0.69 · RANGE f1 0.62 · CRISIS f1 0.45
(recall 0.40, precision 0.52). Prediction spread: TREND 251, RANGE 180,
CRISIS 69.

**Headline:** macro-F1 0.39 → 0.59 (+51%), CRISIS recall 0% → 39.6%. The
untuned 2B emits only RANGE and TREND — CRISIS is absent from its output
distribution entirely. Adaptation introduces a class the base model does not
possess.

**LightGBM still wins on this task.** A gradient-boosted tree on the same ten
features scores 0.61 macro-F1 and 55.97% CRISIS recall, above the released
model on both. It is reported here because omitting it would misrepresent the
result. The LLM's contribution is the structured, grounded, human-readable
output — not raw accuracy. If you only need a label, use the tree. Note the
tree is scored on all 7,222 test rows and the LLM on a 500-row sample, so the
comparison is indicative rather than exact.

## Capacity findings

Three distinct failure modes, all measured:

| rank | behaviour |
|---|---|
| r=8 (2 modules) | **no-op.** Output byte-identical to base on both dropout settings. Underfit. |
| r=32–64 (7 modules) | working range. Best results. |
| r=48, 6 epochs | **memorisation.** Learned the six rationale templates; CRISIS recall fell to 26.4%. |

## The rationale-diversity ablation (negative result)

The six-template rationale generator looked like the obvious cause of the
memorisation at r=48. We rebuilt it: per-feature clause pools selected by
z-score against the training distribution, 39,231 unique rationales across
39,275 rows (up from 6 templates), 10,754 distinct four-word openings, with
0.00% hallucinated figures and 0.00% bucket contradictions — a *better*
dataset by every quality measure we had.

The change is visible without reading a number. Released seed, completion
length in words — the six templates collapse to **four** discrete lengths and
nothing lies between them:

![Completion lengths in the released seed: four discrete word counts](visualise/before_expand/Distribution%20of%20completion%20lengths.png)

The ablation dataset, rationale length in characters — a continuous
distribution from 85 to 300, mean 195.5:

![Rationale lengths in the v3 ablation: continuous distribution](visualise/Distribution%20of%20rationale%20character%20lengths.png)

Measured on a 5,000-row sample of the 39,275-row ablation set, drawn by the
Adaption Labs Visualize tool.

The second dataset is unambiguously the better artifact. The model trained on
it scored 0.40.

Macro-F1 fell from 0.59 to 0.40 and CRISIS recall from 39.6% to **0%**,
landing within noise of the untuned base.

The adapter had trained correctly — its outputs are verbatim in the new prose
style. It learned to write and stopped learning to classify. Mechanism: the
label is roughly 6 of ~55 completion tokens. With six templates the rationale
was nearly free to predict, so most of the gradient reached the label token.
Making the other 49 tokens genuinely hard to predict diverted the training
signal into prose. Validation loss converged normally (0.392 → 0.161) because
it was converging on rationale quality.

**The templates were load-bearing.** This is the clearest finding in the
project and it is the opposite of what we expected.

Caveat: AutoScientist also changed rank, epochs and learning rate on that run
(below), so the ablation is confounded and the effect size is not isolated.

## Training procedure and platform overrides

Trained via Adaption Labs AutoScientist. **Requested hyperparameters were not
always what ran.** Where we recorded the request:

| run | requested | actually ran |
|---|---|---|
| 2B released | 2ep, r32, alpha64 | **4ep, r64, alpha128** |
| 2B ablation | 4ep, r64, alpha128, lr 1e-5, dropout 0.05 | **2ep, r32, alpha64, lr 1e-4, dropout 0.00** |

For the 4B runs the request was not recorded, so `results/runs.md` reports
only what the exported `adapter_config.json` shows. Every config in that file
is read from the released artifacts, not from what was asked for.

Consequence: **no two runs differ in exactly one variable.** Every comparison
in this card is confounded to some degree, and the data/expansion effect in
particular is unmeasured.

AutoScientist's own domain win rate was uncorrelated with task performance
throughout — the worst win rate (17) accompanied the second-best macro-F1, and
the released model's successor scored a better win rate (52 vs 49 base) while
losing 0.19 macro-F1.

## Limitations

- **Simulated data only.** No real-market validation of any kind. Performance
  on live Indian index data is unknown.
- **Never backtested.** HYDRA has not been connected to a strategy, a cost
  model or an execution path. Claims about trading profitability cannot be
  made from anything here.
- **Rationales are generated from a rule-based template family**, not from
  model reasoning. They are grounded in the prompt but they are not evidence
  that the model reasons.
- **Confounded comparisons** throughout, per above.
- **CRISIS precision is 0.52** — roughly half of CRISIS calls are false
  alarms. For a risk-off signal that is the preferred direction of error, but
  it is not a precise detector.
- **A classical baseline beats it** on the metric (LightGBM, 0.61).
- **Mean rationale length 196 characters exceeds the 48-token generation
  budget** used at evaluation, so generated rationales are frequently cut
  mid-sentence. The label line is emitted first, so parsing and scoring are
  unaffected.
- **0.27% of training rows contain a bucket/rationale contradiction**
  (ATR bucketed "low" while the rationale calls conditions disorderly).
- Single random seed; no confidence intervals; 500-row evaluation sample.

## Intended use

Labelling market conditions for research and for routing between strategy
families. **Not investment advice.** Not a signal generator, not a risk
manager, and not validated on real money or real data.
