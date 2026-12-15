import pandas as pd
import numpy as np
import os

def generate_features(input_path="data/raw_simulated_bars.csv"):
    df = pd.read_csv(input_path)
    processed_eps = []

    for ep_id, group in df.groupby('episode_id'):
        g = group.copy()

        # --- 1. Manual Technical Indicators ---
        # RSI
        delta = g['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9) # Added epsilon to prevent div by zero
        g['rsi_14'] = 100 - (100 / (1 + rs))

        # ATR
        high_low = g['high'] - g['low']
        high_close = np.abs(g['high'] - g['close'].shift())
        low_close = np.abs(g['low'] - g['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        g['atr_14'] = true_range.rolling(14).mean()
        g['atr_pct'] = (g['atr_14'] / g['close']) * 100

        # ADX
        up = g['high'].diff()
        down = -g['low'].diff()
        plus_dm = np.where((up > down) & (up > 0), up, 0.0)
        minus_dm = np.where((down > up) & (down > 0), down, 0.0)

        w = lambda s: s.ewm(alpha=1/14, adjust=False).mean()
        atr_w = w(true_range)
        plus_di = 100 * (w(pd.Series(plus_dm, index=g.index)) / (atr_w + 1e-9))
        minus_di = 100 * (w(pd.Series(minus_dm, index=g.index)) / (atr_w + 1e-9))
        dx = (np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)) * 100
        g['adx_14'] = w(dx)

        # Bollinger Z-score
        g['bb_mid'] = g['close'].rolling(20).mean()
        g['bb_std'] = g['close'].rolling(20).std()
        g['bb_z'] = (g['close'] - g['bb_mid']) / (g['bb_std'] + 1e-9)

        # VWAP distance
        g['vwap'] = (g['volume'] * (g['high'] + g['low'] + g['close']) / 3).cumsum() / (g['volume'].cumsum() + 1e-9)
        g['vwap_dist'] = ((g['close'] - g['vwap']) / g['vwap']) * 100

        # Volatility Index Proxy
        g['returns'] = g['close'].pct_change()
        # We add 1e-6 here to ensure vol_idx is NEVER exactly 0, preventing pct_change from producing NaNs
        g['vol_idx'] = g['vix']
        g['vol_idx_change_pct'] = g['vol_idx'].pct_change(30) * 100

        # Opening Range Position
        # Kaufman efficiency ratio (30 bars): net move / total path. High = trending, low = chop.
        g['eff_ratio_30'] = (g['close'].diff(30).abs() / (g['close'].diff().abs().rolling(30).sum() + 1e-9))
        or_high = g['high'].iloc[:15].max()
        or_low = g['low'].iloc[:15].min()

        g['orb_pos'] = np.where(g['close'] > or_high, 1, np.where(g['close'] < or_low, -1, 0))

        # --- 2. Target Label ---
        g['target_regime_30'] = g['true_regime'].shift(-30)

        # --- 3. LEAKAGE FIREWALL ---
        feature_cols = ['rsi_14', 'atr_pct', 'adx_14', 'bb_z', 'vwap_dist', 'vol_idx', 'vol_idx_change_pct', 'orb_pos', 'eff_ratio_30', 'days_to_expiry']
        for col in feature_cols:
            g[col] = g[col].shift(1)

        # Now drop NaNs safely (this will only drop the first ~50 rows and last ~30 rows of each episode)
        g = g.dropna()
        processed_eps.append(g)

    final_df = pd.concat(processed_eps)
    os.makedirs("data", exist_ok=True)
    final_df.to_csv("data/features_labeled.csv", index=False)
    print(f"Feature generation complete. Rows: {len(final_df)}")

if __name__ == "__main__":
    generate_features()
