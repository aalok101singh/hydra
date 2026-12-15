import csv
import json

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

def format_row(row):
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

    # Prompt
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

    # Completion
    if regime == 'TREND':
        route = 'trend_momentum'
        if adx > 34 and eff > 0.36:
            why = (f"A 30-bar efficiency ratio of {eff:.2f} shows price holding direction, and ADX at {adx:.1f} "
                   f"confirms trend strength. Price sits {abs(vwap_d):.1f}% {'above' if vwap_d > 0 else 'below'} VWAP. "
                   f"RSI at {rsi:.0f} argues against chasing; prefer entries on pullbacks.")
        else:
            why = (f"Directional evidence is still thin — ADX {adx:.1f}, 30-bar efficiency ratio {eff:.2f} — but "
                   f"volatility is contained at {atr:.2f}% ATR, which favours a trend stance forming rather than "
                   f"a break down. Scale in gradually and add only once direction confirms.")
    elif regime == 'RANGE':
        route = 'mean_reversion'
        stretch = (f"Price is {abs(vwap_d):.1f}% from VWAP, far enough to fade back toward the mean."
                   if abs(vwap_d) > 0.3 else "Price is near VWAP, so wait for a stretch before fading.")
        if eff < 0.14:
            why = (f"A 30-bar efficiency ratio of {eff:.2f} shows little net distance covered, so this is chop "
                   f"rather than trend. ATR at {atr:.2f}% of price is contained. {stretch}")
        else:
            why = (f"Price has covered ground (efficiency ratio {eff:.2f}), but ADX at {adx:.1f} and ATR at "
                   f"{atr:.2f}% suggest the move lacks the volatility to extend. Treat it as a range forming. {stretch}")
    else:
        route = 'cash'
        if atr > 0.20 or vol_chg > 25:
            why = (f"ATR at {atr:.2f}% of price with a volatility index change of {vol_chg:+.0f}% indicates "
                   f"disorderly conditions. Gap and slippage risk is elevated, so capital preservation "
                   f"outranks any signal.")
        else:
            why = (f"Surface conditions look calm — ATR {atr:.2f}%, volatility index change {vol_chg:+.0f}% — but "
                   f"the volatility index at {vol_idx:.1f} is already bid relative to realised movement. That gap "
                   f"typically precedes disorderly trade. Stand aside until it resolves.")

    completion = f"REGIME: {regime}\nROUTE: {route}\nWHY: {why}"
    return prompt, completion

def process_file(input_path, output_path):
    jsonl_data = []
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prompt, completion = format_row(row)
            jsonl_data.append({"prompt": prompt, "completion": completion})
            row['prompt'] = prompt
            row['completion'] = completion

    with open(output_path, "w", encoding="utf-8") as f:
        for item in jsonl_data:
            f.write(json.dumps(item) + "\n")

    return jsonl_data

def format_data():
    print("Formatting Train data...")
    train_data = process_file("data/train.csv", "data/train_seed.jsonl")

    print("Formatting Test A data...")
    # Also save full test_A with ground truth for later scoring
    test_rows = []
    with open("data/test_A.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        test_rows = list(reader)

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
        print("\n--- SAMPLE PROMPT ---")
        print(train_data[0]['prompt'])
        print("\n--- SAMPLE COMPLETION ---")
        print(train_data[0]['completion'])

if __name__ == "__main__":
    format_data()
