import collections
import numpy as np
import pandas as pd
import lightgbm as lgb

FEATURES = ['rsi_14', 'atr_pct', 'adx_14', 'bb_z', 'vwap_dist',
            'vol_idx', 'vol_idx_change_pct', 'orb_pos', 'eff_ratio_30',
            'days_to_expiry']
CLASSES = ['TREND', 'RANGE', 'CRISIS']


def metrics(y_true, y_pred):
    acc = float(np.mean(y_true == y_pred))
    f1s, crisis_recall = [], 0.0
    for c in CLASSES:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        rec = tp / (tp + fn) if tp + fn else 0.0
        pre = tp / (tp + fp) if tp + fp else 0.0
        f1s.append(2 * pre * rec / (pre + rec) if pre + rec else 0.0)
        print(f"  {c:<7} recall {rec:.2f}  precision {pre:.2f}  f1 {f1s[-1]:.2f}  (n={tp + fn})")
        if c == 'CRISIS':
            crisis_recall = rec
    return acc, float(np.mean(f1s)), crisis_recall


def run():
    tr = pd.read_csv("data/train.csv")
    va = pd.read_csv("data/val.csv")
    te = pd.read_csv("data/test_A.csv")

    idx = {c: i for i, c in enumerate(CLASSES)}
    ytr = tr.target_regime_30.map(idx).values
    yva = va.target_regime_30.map(idx).values
    yte = te.target_regime_30.values

    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=500,
        learning_rate=0.05, num_leaves=31, class_weight="balanced",
        random_state=42, verbose=-1,
    )
    model.fit(tr[FEATURES], ytr,
              eval_set=[(va[FEATURES], yva)],
              callbacks=[lgb.early_stopping(50, verbose=False)])

    pred = np.array(CLASSES)[model.predict(te[FEATURES])]
    dist = collections.Counter(yte)
    majority = max(dist.values()) / len(yte) * 100

    print(f"\nTest distribution: {dict(dist)}")
    print(f"Best iteration: {model.best_iteration_}\n")
    acc, macro_f1, crisis_recall = metrics(yte, pred)

    print("\n--- LIGHTGBM BASELINE (TEST SET A) ---")
    print(f"Rows evaluated:    {len(yte)}")
    print(f"Majority baseline: {majority:.2f}%")
    print(f"Accuracy:          {acc*100:.2f}%")
    print(f"Macro-F1:          {macro_f1:.2f}")
    print(f"CRISIS recall:     {crisis_recall*100:.2f}%")
    print(f"Prediction spread: {dict(collections.Counter(pred))}")
    print("--------------------------------------")
    print("\nFeature importance (gain):")
    for f, g in sorted(zip(FEATURES, model.booster_.feature_importance("gain")),
                       key=lambda x: -x[1]):
        print(f"  {f:<20} {g:,.0f}")


if __name__ == "__main__":
    run()
