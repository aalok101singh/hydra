import csv
import json
import random
import zlib
import statistics

# ---------------------------------------------------------------------------
# Prompt buckets -- UNCHANGED. The prompt text must stay byte-identical so the
# existing test set and all prior eval numbers remain comparable.
# ---------------------------------------------------------------------------

def bucket_adx(val):
    if val > 34: return "strong trend"
    if val < 19: return "weak/no trend"
    return "developing trend"

def bucket_rsi(val):
    if val > 70: return "overbought"
    if val < 30: return "oversold"
    return "neutral"

def bucket_vol_change(val):
    if val > 25: return "spiking"
    if val > 0: return "rising"
    return "falling"

def bucket_atr(val):
    if val > 0.20: return "high"
    if val < 0.10: return "low"
    return "normal"

def bucket_eff(val):
    if val > 0.36: return "directional"
    if val < 0.12: return "choppy"
    return "mixed"

def bucket_expiry(val):
    if val == 0: return "weekly expiry day"
    if val == 1: return "one day to expiry"
    return f"{val} days to expiry"

# ---------------------------------------------------------------------------
# Training distribution, used only to rank which features are most unusual in
# a given row. Never emitted, so it cannot leak into the text.
# ---------------------------------------------------------------------------

Z_FEATURES = ['adx_14', 'vol_idx', 'vol_idx_change_pct', 'rsi_14',
              'vwap_dist', 'atr_pct', 'eff_ratio_30']
STATS = {}

def compute_stats(rows):
    global STATS
    STATS = {}
    for k in Z_FEATURES:
        vals = [float(r[k]) for r in rows]
        sd = statistics.pstdev(vals)
        STATS[k] = (statistics.fmean(vals), sd if sd > 1e-12 else 1.0)
    return STATS

def zof(key, val):
    mu, sd = STATS.get(key, (0.0, 1.0))
    return (val - mu) / sd

# ---------------------------------------------------------------------------
# Clause pools. Each pool is keyed by the feature's OWN level, so every clause
# is true of its own indicator regardless of what the other features say.
# Every number uses the same format specifier as the prompt, so no figure in
# WHY is ever absent from the prompt.
# ---------------------------------------------------------------------------

def clauses_adx(v, s):
    if v > 34:
        return [f"ADX at {s} confirms an established trend",
                f"trend strength is real, with ADX at {s}",
                f"ADX {s} puts directional conviction behind the move",
                f"ADX reads {s}, firmly in trending territory"]
    if v < 19:
        return [f"ADX at {s} shows no trend worth trading",
                f"with ADX at {s}, directional conviction is absent",
                f"ADX {s} marks this as trendless",
                f"ADX sits at {s}, below anything tradeable as a trend"]
    return [f"ADX at {s} is building but unconfirmed",
            f"ADX {s} sits in the developing band",
            f"trend strength is still forming, ADX {s}",
            f"ADX reads {s}, neither trending nor dead"]

def clauses_eff(v, s):
    if v > 0.36:
        return [f"a 30-bar efficiency ratio of {s} shows price holding direction",
                f"an efficiency ratio of {s} over 30 bars means little wasted movement",
                f"price is covering ground efficiently, {s} across 30 bars",
                f"at {s}, the 30-bar path is close to a straight line"]
    if v < 0.12:
        return [f"a 30-bar efficiency ratio of {s} shows almost no net progress",
                f"an efficiency ratio of {s} over 30 bars is chop, not trend",
                f"at {s}, 30 bars of movement nets out near zero",
                f"the 30-bar efficiency ratio of {s} describes churn"]
    return [f"a 30-bar efficiency ratio of {s} leaves direction unsettled",
            f"an efficiency ratio of {s} over 30 bars is mixed",
            f"at {s}, the 30-bar move is neither clean trend nor pure chop",
            f"the 30-bar efficiency ratio of {s} is ambiguous"]

def clauses_atr(v, s):
    if v > 0.20:
        return [f"ATR at {s}% of price is wide",
                f"volatility is elevated, ATR {s}% of price",
                f"ATR {s}% means wide stops and real slippage",
                f"range is stretched, ATR {s}% of price"]
    if v < 0.10:
        return [f"ATR at {s}% of price is tight",
                f"volatility is compressed at {s}% ATR",
                f"ATR {s}% keeps ranges narrow",
                f"ATR reads {s}% of price, unusually contained"]
    return [f"ATR at {s}% of price is unremarkable",
            f"volatility sits mid-range, ATR {s}%",
            f"ATR {s}% is normal for the session",
            f"ATR holds at {s}% of price"]

def clauses_volchg(v, s):
    if v > 25:
        return [f"the volatility index is spiking, {s}% on the day",
                f"a {s}% jump in the volatility index signals stress entering",
                f"volatility index up {s}% on the day is a warning",
                f"the volatility index has torn {s}% higher today"]
    if v > 0:
        return [f"the volatility index is up {s}% on the day",
                f"volatility is creeping higher, {s}% on the day",
                f"a {s}% rise in the volatility index is mild",
                f"the volatility index has firmed {s}% today"]
    return [f"the volatility index is down {s}% on the day",
            f"volatility is bleeding lower, {s}% on the day",
            f"a {s}% fall in the volatility index points to calm",
            f"the volatility index has eased {s}% today"]

def clauses_rsi(v, s):
    if v > 70:
        return [f"RSI {s} is overbought, so chasing here is a poor entry",
                f"at RSI {s} the move is extended",
                f"RSI {s} argues for patience over pursuit",
                f"RSI has pushed to {s}, stretched to the upside"]
    if v < 30:
        return [f"RSI {s} is oversold",
                f"at RSI {s} selling is stretched",
                f"RSI {s} leaves room for a bounce",
                f"RSI has dropped to {s}, washed out"]
    return [f"RSI {s} is neutral and adds nothing either way",
            f"RSI sits at {s}, mid-range",
            f"RSI {s} gives no edge in either direction",
            f"RSI reads {s}, uncommitted"]

def clauses_vwap(v, s, d):
    if abs(v) > 0.3:
        return [f"price is {s}% {d} VWAP, a real stretch from the mean",
                f"at {s}% {d} VWAP there is distance left to close",
                f"price sits {s}% {d} VWAP",
                f"the gap to VWAP is {s}%, {d} the mean"]
    return [f"price is {s}% {d} VWAP, close to the mean",
            f"price hugs VWAP at {s}%",
            f"only {s}% {d} VWAP, so there is little stretch",
            f"price is anchored near VWAP, {s}% {d}"]

def clauses_volidx(z, s):
    if z > 0.75:
        return [f"the volatility index at {s} is bid relative to its own history",
                f"at {s}, the volatility index is already elevated",
                f"the volatility index sits high at {s}",
                f"implied volatility is rich at {s}"]
    if z < -0.75:
        return [f"the volatility index at {s} is subdued",
                f"at {s}, the volatility index is unusually low",
                f"the volatility index sits cheap at {s}",
                f"implied volatility is depressed at {s}"]
    return [f"the volatility index at {s} is near its usual level",
            f"at {s}, the volatility index is unexceptional",
            f"the volatility index holds around {s}",
            f"implied volatility is ordinary at {s}"]

def clauses_orb(orb):
    if orb == 1:
        return ["price holds above the opening range",
                "the opening range is acting as support",
                "price has cleared the opening range to the upside"]
    if orb == -1:
        return ["price has lost the opening range",
                "the opening range is now resistance overhead",
                "price has broken below the opening range"]
    return ["price is still inside the opening range",
            "the opening range has not broken either way",
            "price remains boxed in the opening range"]

def clauses_expiry(dte):
    if dte == 0:
        return ["it is weekly expiry day, so pinning and late-session whips are live",
                "expiry day adds pin risk to anything held",
                "this is expiry, where strikes pull price around"]
    if dte == 1:
        return ["with one day to expiry, pin risk is building",
                "expiry is tomorrow, so gamma is tightening",
                "one day out, expiry effects are starting to bite"]
    return [f"{dte} days to expiry leaves decay secondary",
            f"at {dte} days out, expiry is not yet a factor",
            f"{dte} days to expiry keeps the structure clean"]

CLOSING = {
    'trend_momentum': [
        "Route to trend momentum and add on pullbacks rather than breakouts.",
        "Trend momentum is the right book; size up only as direction confirms.",
        "Take the momentum route, with entries on retracement.",
        "Momentum route, scaled in rather than all at once.",
        "Trade this with the trend, buying weakness in an uptrend.",
    ],
    'mean_reversion': [
        "Fade extremes back toward the mean.",
        "Mean reversion is the route: sell strength and buy weakness inside the range.",
        "Route to mean reversion and wait for a stretch before acting.",
        "Work the range, fading moves back toward VWAP.",
        "Mean reversion book; let price come to the edges first.",
    ],
    'cash': [
        "Stand aside: capital preservation outranks any signal here.",
        "Go to cash until conditions settle.",
        "No position. The cost of being wrong is larger than the edge.",
        "Cash is the route; re-engage once volatility resolves.",
        "Flat is the correct position until this clears.",
    ],
}

# Used when no current indicator supports the forward label. The label is a
# 30-bar-ahead call, so the honest framing is that the tape has not caught up
# yet -- not that the indicators say something they do not say.
CONCESSIVE = {
    'TREND':  "Momentum is not yet confirmed -- {body} -- but the next 30 bars resolve directional.",
    'RANGE':  "The tape has not settled -- {body} -- but the next 30 bars stay range-bound.",
    'CRISIS': "Surface conditions look orderly -- {body} -- but the next 30 bars turn disorderly.",
}

HEDGED = {
    'trend_momentum': [
        "Scale into the momentum route only as direction appears.",
        "Momentum book, but start small and add on confirmation.",
        "Take the trend route in reduced size until the indicators agree.",
    ],
    'mean_reversion': [
        "Work mean reversion in reduced size until the range proves itself.",
        "Fade the edges, but keep size light until chop confirms.",
        "Mean reversion route, held lightly.",
    ],
    'cash': [
        "Reduce to cash ahead of it rather than after.",
        "Go flat now; the calm is not the signal.",
        "Stand aside early. Waiting for confirmation here is expensive.",
    ],
}

ROUTE = {'TREND': 'trend_momentum', 'RANGE': 'mean_reversion', 'CRISIS': 'cash'}

# Does a feature's current level support, contradict, or say nothing about the
# forward label? +1 support, 0 neutral, -1 contradict.
def support(key, regime, adx, vol_idx, vol_chg, rsi, vwap_d, atr, eff):
    z_vi = zof('vol_idx', vol_idx)
    if regime == 'TREND':
        return {'adx_14': 1 if adx > 34 else (-1 if adx < 19 else 0),
                'eff_ratio_30': 1 if eff > 0.36 else (-1 if eff < 0.12 else 0),
                'atr_pct': -1 if atr > 0.20 else 0,
                'vol_idx_change_pct': -1 if vol_chg > 25 else 0,
                'rsi_14': 0,
                'vwap_dist': 1 if abs(vwap_d) > 0.3 else 0,
                'vol_idx': -1 if z_vi > 0.75 else 0}[key]
    if regime == 'RANGE':
        return {'adx_14': 1 if adx < 19 else (-1 if adx > 34 else 0),
                'eff_ratio_30': 1 if eff < 0.12 else (-1 if eff > 0.36 else 0),
                'atr_pct': 1 if atr < 0.10 else (-1 if atr > 0.20 else 0),
                'vol_idx_change_pct': -1 if vol_chg > 25 else 0,
                'rsi_14': 1 if (rsi > 70 or rsi < 30) else 0,
                'vwap_dist': 1 if abs(vwap_d) > 0.3 else 0,
                'vol_idx': 1 if z_vi < -0.75 else (-1 if z_vi > 0.75 else 0)}[key]
    return {'adx_14': 0,
            'eff_ratio_30': 0,
            'atr_pct': 1 if atr > 0.20 else (-1 if atr < 0.10 else 0),
            'vol_idx_change_pct': 1 if vol_chg > 25 else (-1 if vol_chg < 0 else 0),
            'rsi_14': 1 if rsi < 30 else 0,
            'vwap_dist': 0,
            'vol_idx': 1 if z_vi > 0.75 else (-1 if z_vi < -0.75 else 0)}[key]

# Two views of the same underlying variable; never cite both in one rationale.
EXCLUSIVE = ('vol_idx', 'vol_idx_change_pct')

def _cap(t):
    return t[0].upper() + t[1:]

def _lower(t):
    """Lowercase the opening word unless it is an acronym such as ADX or RSI."""
    first = t.split(' ', 1)[0].strip('.,;')
    if len(first) > 1 and first.isupper():
        return t
    return t[0].lower() + t[1:]

def join_parts(parts, rng, allow_period=True):
    """Join clauses with varied connectors, using ', and ' at most once."""
    pool = ['; ', ' while ', ', and '] + (['. '] if allow_period else [])
    body = _cap(parts[0])
    gaps = len(parts) - 1
    if gaps == 1:
        joiners = [rng.choice(pool)]
    else:
        joiners = rng.sample(pool, gaps)
    for part, j in zip(parts[1:], joiners):
        body += j + (_cap(part) if j == '. ' else part)
    return body

def build_why(row, prompt, variant, vals):
    adx, vol_idx, vol_chg, rsi, vwap_d, atr, eff, dte, orb = vals
    regime = row['target_regime_30']
    # zlib.crc32 is stable across processes, unlike hash().
    rng = random.Random(zlib.crc32(prompt.encode('utf-8')) + variant * 7919)

    vwap_dir = 'above' if vwap_d > 0 else 'below'
    pools = {
        'adx_14':             clauses_adx(adx, f"{adx:.1f}"),
        'eff_ratio_30':       clauses_eff(eff, f"{eff:.2f}"),
        'atr_pct':            clauses_atr(atr, f"{atr:.2f}"),
        'vol_idx_change_pct': clauses_volchg(vol_chg, f"{abs(vol_chg):.0f}"),
        'rsi_14':             clauses_rsi(rsi, f"{rsi:.0f}"),
        'vwap_dist':          clauses_vwap(vwap_d, f"{abs(vwap_d):.1f}", vwap_dir),
        'vol_idx':            clauses_volidx(zof('vol_idx', vol_idx), f"{vol_idx:.1f}"),
    }
    raw = {'adx_14': adx, 'eff_ratio_30': eff, 'atr_pct': atr,
           'vol_idx_change_pct': vol_chg, 'rsi_14': rsi,
           'vwap_dist': vwap_d, 'vol_idx': vol_idx}

    # Most unusual first, but only among features that bear on this label.
    ranked = sorted(pools, key=lambda k: -abs(zof(k, raw[k])))
    scored = {k: support(k, regime, adx, vol_idx, vol_chg, rsi, vwap_d, atr, eff)
              for k in ranked}

    def take(keys, n):
        out = []
        for k in keys:
            if k in EXCLUSIVE and any(o in EXCLUSIVE for o in out):
                continue
            out.append(k)
            if len(out) == n:
                break
        return out

    pro = [k for k in ranked if scored[k] > 0]
    neu = [k for k in ranked if scored[k] == 0]
    con = [k for k in ranked if scored[k] < 0]

    concessive = not pro
    if concessive:
        chosen = take(con + neu, 2)
    else:
        chosen = take(pro + neu, rng.choice([2, 2, 3]))

    parts = [rng.choice(pools[k]) for k in chosen]

    if not concessive:
        roll = rng.random()
        if roll < 0.35:
            parts.append(rng.choice(clauses_expiry(dte)))
        elif roll < 0.60:
            parts.append(rng.choice(clauses_orb(orb)))

    route = ROUTE[regime]
    if concessive:
        inner = _lower(join_parts(parts, rng, allow_period=False))
        return CONCESSIVE[regime].format(body=inner) + ' ' + rng.choice(HEDGED[route])
    return join_parts(parts, rng) + '. ' + rng.choice(CLOSING[route])

def format_row(row, variant=0):
    adx = float(row['adx_14'])
    vol_idx = float(row['vol_idx'])
    vol_chg = float(row['vol_idx_change_pct'])
    rsi = float(row['rsi_14'])
    vwap_d = float(row['vwap_dist'])
    atr = float(row['atr_pct'])
    eff = float(row['eff_ratio_30'])
    dte = int(float(row['days_to_expiry']))
    orb = int(float(row['orb_pos']))
    regime = row['target_regime_30']

    # Prompt -- unchanged from v2.
    orb_text = "trading above the opening range" if orb == 1 else ("trading below the opening range" if orb == -1 else "inside the opening range")
    vwap_text = f"{abs(vwap_d):.1f}% {'above' if vwap_d > 0 else 'below'} VWAP"

    prompt = (
        f"Intraday snapshot, {row['time']}. "
        f"ADX {adx:.1f} ({bucket_adx(adx)}), "
        f"volatility index {vol_idx:.1f} {bucket_vol_change(vol_chg)} {abs(vol_chg):.0f}% on the day, "
        f"RSI {rsi:.0f} ({bucket_rsi(rsi)}), "
        f"price {vwap_text}, "
        f"ATR {atr:.2f}% of price ({bucket_atr(atr)}), "
        f"30-bar efficiency ratio {eff:.2f} ({bucket_eff(eff)}), "
        f"{bucket_expiry(dte)}, "
        f"{orb_text}. "
        f"Which regime is this, and which strategy should the desk route to?"
    )

    vals = (adx, vol_idx, vol_chg, rsi, vwap_d, atr, eff, dte, orb)
    why = build_why(row, prompt, variant, vals)
    completion = f"REGIME: {regime}\nROUTE: {ROUTE[regime]}\nWHY: {why}"
    return prompt, completion

def process_file(input_path, output_path, crisis_copies=1):
    with open(input_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not STATS:
        compute_stats(rows)

    jsonl_data = []
    for row in rows:
        n = crisis_copies if row['target_regime_30'] == 'CRISIS' else 1
        for v in range(n):
            prompt, completion = format_row(row, variant=v)
            jsonl_data.append({"prompt": prompt, "completion": completion})

    with open(output_path, "w", encoding="utf-8") as f:
        for item in jsonl_data:
            f.write(json.dumps(item) + "\n")

    return jsonl_data

def format_data():
    print("Computing training distribution...")
    with open("data/train.csv", "r", encoding="utf-8") as f:
        compute_stats(list(csv.DictReader(f)))

    print("Formatting Train data (CRISIS oversampled 2x)...")
    train_data = process_file("data/train.csv", "data/train_seed.jsonl", crisis_copies=2)

    print("Formatting Test A data...")
    test_rows = []
    with open("data/test_A.csv", "r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    for row in test_rows:
        prompt, completion = format_row(row)
        row['prompt'] = prompt
        row['completion'] = completion

    with open("data/test_A_ground_truth.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=test_rows[0].keys())
        writer.writeheader()
        writer.writerows(test_rows)

    process_file("data/test_A.csv", "data/test_A_seed.jsonl")

    print(f"\nFormatted {len(train_data)} train rows.")
    if train_data:
        print("\n--- SAMPLE COMPLETIONS ---")
        for item in train_data[:4]:
            print(item['completion'])
            print("-" * 60)

if __name__ == "__main__":
    format_data()
