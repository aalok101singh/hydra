import random
import csv
import os
import math

# Per-regime base bar volatility. Jittered per bar so distributions overlap
# and no single threshold recovers the label.
BASE_SIGMA = {'TREND': 0.00050, 'RANGE': 0.00034, 'CRISIS': 0.00115}
# Resting level of the volatility index per regime.
VIX_BASE   = {'TREND': 13.0, 'RANGE': 12.0, 'CRISIS': 16.5}

STATES = ['TREND', 'RANGE', 'CRISIS']
# Runs average 111/83/67 bars, so the 30-bar-ahead label is predictable.
TRANSITION = [
    [0.991, 0.007, 0.002], # TREND
    [0.007, 0.988, 0.005], # RANGE
    [0.006, 0.009, 0.985]  # CRISIS
]


def t3():
    """Student-t(3) draw, scaled to unit variance. Fat tails without scipy."""
    z = random.gauss(0, 1)
    v = sum(random.gauss(0, 1) ** 2 for _ in range(3))
    return (z / math.sqrt(v / 3.0)) / math.sqrt(3.0)


def regime_path(n):
    """Full regime sequence for one session, generated up front so the
    volatility index can look ahead."""
    idx = random.choices([0, 1, 2], weights=[0.44, 0.44, 0.12])[0]
    path = []
    for _ in range(n):
        idx = random.choices([0, 1, 2], weights=TRANSITION[idx])[0]
        path.append(idx)
    return path


def generate_markov_episodes(num_episodes=150, bars_per_episode=375, seed=42):
    random.seed(seed)
    os.makedirs("data", exist_ok=True)
    price = 100.0

    with open("data/raw_simulated_bars.csv", mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(['episode_id', 'bar_idx', 'time', 'open', 'high', 'low',
                         'close', 'volume', 'vix', 'days_to_expiry', 'true_regime'])

        for ep in range(num_episodes):
            path = regime_path(bars_per_episode)

            # Weekly option expiry falls on Thursday (weekday 3).
            weekday = ep % 5
            days_to_expiry = (3 - weekday) % 5
            is_expiry = (days_to_expiry == 0)
            expiry_vol = 1.35 if is_expiry else 1.0

            # Overnight gap from the previous close, fat-tailed (news risk).
            price = price * (1 + 0.004 * t3())
            anchor = price
            # Round-number strike the market pins to on expiry day.
            pin = round(price * 2) / 2

            trend_dir = random.choice([-1, 1])
            prev_idx = path[0]
            # Each session sits at its own volatility level.
            ep_vix_shift = math.exp(random.gauss(0, 0.28))
            vix = VIX_BASE[STATES[path[0]]] * ep_vix_shift

            for i in range(bars_per_episode):
                state_idx = path[i]
                state = STATES[state_idx]
                if state_idx == 0 and prev_idx != 0:
                    trend_dir = random.choice([-1, 1])
                if state_idx == 1 and prev_idx != 1:
                    anchor = price  # a new range forms around the current level
                prev_idx = state_idx

                # Intraday U-shape: ~1.8x at the open, 1.0 midday, ~1.5x at the close.
                u = 1.0 + 0.8 * math.exp(-i / 40) + 0.5 * math.exp(-(bars_per_episode - 1 - i) / 30)
                # Lognormal jitter makes per-regime volatility overlap.
                sigma = BASE_SIGMA[state] * u * expiry_vol * math.exp(random.gauss(0, 0.35))

                # --- Volatility index: anticipates the next 20 bars, then is
                # smoothed and observed with noise so it informs without
                # determining the label. ---
                window = path[i + 1:i + 21]
                future_crisis = (sum(1 for s in window if s == 2) / len(window)) if window else 0.0
                vix_target = (VIX_BASE[state] + 6.0 * future_crisis) * ep_vix_shift
                vix = 0.93 * vix + 0.07 * vix_target
                vix_obs = vix * math.exp(random.gauss(0, 0.10))

                if state == 'TREND':
                    ret = random.gauss(trend_dir * 0.42 * sigma, sigma)
                elif state == 'RANGE':
                    # On expiry day the range centre drifts toward the nearest
                    # round strike (pinning), but only mildly.
                    target = (0.75 * anchor + 0.25 * pin) if is_expiry else anchor
                    ret = random.gauss(-0.20 * (price - target) / target, sigma)
                else: # CRISIS
                    jump = random.gauss(0, 3 * sigma) if random.random() > 0.98 else 0.0
                    ret = random.gauss(-0.15 * sigma, sigma) + jump

                open_p = price
                price = price * (1 + ret)
                close_p = price

                # Wicks scale with the same sigma, so ATR carries regime information.
                high_p = max(open_p, close_p) * (1 + abs(random.gauss(0, sigma)))
                low_p = min(open_p, close_p) * (1 - abs(random.gauss(0, sigma)))

                # Volume tracks realised volatility with heavy lognormal noise,
                # so the bands overlap instead of revealing the label.
                vol = 1500 * u * (sigma / (BASE_SIGMA['TREND'] * u)) ** 1.1 * math.exp(random.gauss(0, 0.55))

                total_mins = 9 * 60 + 15 + i
                time_str = f"{total_mins // 60:02d}:{total_mins % 60:02d}"

                writer.writerow([ep, i, time_str, open_p, high_p, low_p, close_p,
                                 vol, vix_obs, days_to_expiry, state])

    print(f"Generated {num_episodes * bars_per_episode} bars across {num_episodes} episodes.")


if __name__ == "__main__":
    generate_markov_episodes()
