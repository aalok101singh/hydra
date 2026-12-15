# Dataset quality — Adaptive Data expansion

Seed: 32,970 rows (simulator-grounded, train episodes only)
Expanded: 46,534 rows
Clean: 45,042 rows → data/train_adapted_clean.jsonl

Expansion composition:
  originals (untouched)        32,970   label distribution unchanged
  'similar' (new task rows)     6,594
  retention (other domains)     6,970   math, code, corporate, science — by design
                                        not in our schema; prevents forgetting

Preservation check on task rows (39,564):
  invented label                   40   0.10%   BLOWOFF, CLIMAX, MANIA, EXHAUSTION
  route mismatch                  754   1.91%   CRISIS→mean_reversion, TREND→mean_reversion
  hallucinated number             698   1.76%   figures in WHY absent from prompt
  kept                         38,072  96.23%   preservation rate

All 1,492 drops originated in the 6,594 generated task rows —
a 22.6% failure rate on generated data. Originals were unaffected.

Seed baseline for comparison: 0% format violations, 0% hallucinated
numbers, 0.27% bucket contradictions.
