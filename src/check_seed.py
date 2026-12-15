import json, re, sys, collections

rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
print(f"rows: {len(rows)}")

CONTRA = [
    ("(choppy)",        ["holding direction", "confirms trend strength", "supports trend strength"]),
    ("(weak/no trend)", ["confirms trend strength", "supports trend strength"]),
    ("(directional)",   ["chop rather than trend", "little net distance"]),
    ("(low)",           ["disorderly conditions"]),
]

bad_fmt = bad_contra = bad_num = 0
examples = collections.defaultdict(list)
label_route = collections.Counter()

for r in rows:
    p, c = r['prompt'], r['completion']
    m = re.match(r"REGIME: (TREND|RANGE|CRISIS)\nROUTE: (trend_momentum|mean_reversion|cash)\nWHY: (.+)$", c, re.DOTALL)
    if not m:
        bad_fmt += 1
        if len(examples['fmt']) < 2: examples['fmt'].append(c[:200])
        continue
    regime, route, why = m.group(1), m.group(2), m.group(3)
    label_route[(regime, route)] += 1

    for bucket, phrases in CONTRA:
        if bucket in p:
            hit = next((ph for ph in phrases if ph in why), None)
            if hit:
                bad_contra += 1
                if len(examples['contra']) < 3:
                    examples['contra'].append((bucket, hit, p[:110], why[:160]))
                break

    missing = set(re.findall(r"\d+\.?\d*", why)) - set(re.findall(r"\d+\.?\d*", p))
    if missing:
        bad_num += 1
        if len(examples['num']) < 3:
            examples['num'].append((sorted(missing)[:5], p[:110], why[:160]))

n = len(rows)
print(f"\nformat violations    : {bad_fmt} ({bad_fmt/n*100:.2f}%)")
print(f"contradictions       : {bad_contra} ({bad_contra/n*100:.2f}%)")
print(f"numbers not in prompt: {bad_num} ({bad_num/n*100:.2f}%)")
print(f"\nlabel->route pairs: {dict(label_route)}")
for k, v in examples.items():
    if not v: continue
    print(f"\n--- {k} examples ---")
    for e in v: print(" ", e)
