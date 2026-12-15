"""Preservation filter for the Adaptive Data expansion.

Task rows (original + 'similar') must keep the REGIME/ROUTE/WHY schema, a valid
label, the correct route for that label, and cite only numbers present in the
prompt. Retention rows ('domain-diversity', 'domain-specific') are other-domain
data included to prevent catastrophic forgetting; they are not in our schema by
design and are passed through unvalidated.
"""
import json, re, sys, collections

IN_PATH  = sys.argv[1] if len(sys.argv) > 1 else "data/train_seed.jsonl.jsonl"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "data/train_adapted_clean.jsonl"

VALID_ROUTE = {'TREND': 'trend_momentum', 'RANGE': 'mean_reversion', 'CRISIS': 'cash'}
RETENTION = {'domain-diversity', 'domain-specific'}
PAT = re.compile(r"REGIME: (\w+)\nROUTE: (\w+)\nWHY: (.+)$", re.DOTALL)

rows = [json.loads(l) for l in open(IN_PATH, encoding='utf-8')]
kept, stats = [], collections.Counter()

for r in rows:
    src = r.get('expand_row_source')
    if src in RETENTION:
        stats['retention_kept'] += 1
        kept.append(r)
        continue

    stats['task_total'] += 1
    m = PAT.match(r['completion'])
    if not m:
        stats['drop_bad_format'] += 1
        continue
    regime, route, why = m.group(1), m.group(2), m.group(3)
    if regime not in VALID_ROUTE:
        stats['drop_invented_label'] += 1
        continue
    if route != VALID_ROUTE[regime]:
        stats['drop_route_mismatch'] += 1
        continue
    if set(re.findall(r"\d+\.?\d*", why)) - set(re.findall(r"\d+\.?\d*", r['prompt'])):
        stats['drop_hallucinated_number'] += 1
        continue
    stats['task_kept'] += 1
    kept.append(r)

with open(OUT_PATH, "w", encoding='utf-8') as f:
    for r in kept:
        f.write(json.dumps(r) + "\n")

t = stats['task_total']
print(f"input rows            : {len(rows)}")
print(f"task rows             : {t}")
for k in ['drop_bad_format', 'drop_invented_label', 'drop_route_mismatch', 'drop_hallucinated_number']:
    print(f"  {k:<26}: {stats[k]:>6} ({stats[k]/t*100:5.2f}%)")
print(f"task rows kept        : {stats['task_kept']} ({stats['task_kept']/t*100:.2f}% preservation rate)")
print(f"retention rows kept   : {stats['retention_kept']}")
print(f"output rows           : {len(kept)}  ->  {OUT_PATH}")
