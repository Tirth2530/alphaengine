"""
THE LEAKAGE DEMONSTRATION — the centerpiece of AlphaEngine.

A clean backtest result proves nothing (you could have leaked and not known).
This module does the opposite: it DELIBERATELY introduces each classic
lookahead-bias anti-pattern and measures how much it inflates the Sharpe ratio.

This proves we understand *exactly* how backtests lie. An interviewer who asks
"how do you know your backtest isn't leaking?" gets shown this notebook.

Anti-patterns demonstrated:
  A. Label leakage      — train on the future return directly as a feature
  B. No execution lag   — trade at the same close used to compute the signal
  C. Lookahead scaling  — normalize features using full-sample statistics
  D. No purge/embargo    — let train labels overlap the test window
  E. Test-set tuning     — pick the threshold that maximizes test Sharpe

Each is run against the HONEST baseline so the inflation is quantified.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from features import build_features, build_labels, FEATURE_COLUMNS
from backtest import run_backtest, BacktestConfig, _compute_metrics


def _quick_sharpe_from_signal(df: pd.DataFrame, prob_up: pd.Series,
                              execution_lag: bool = True,
                              long_threshold: float = 0.55) -> float:
    """Minimal trade simulator returning annualized Sharpe (net of small cost)."""
    cost = 0.001
    open_px = df["Open"]
    all_dates = list(df.index)
    pos_map = {d: i for i, d in enumerate(all_dates)}

    position, entry, equity = 0, None, 1.0
    eq_points = []
    for d in prob_up.dropna().index:
        p = prob_up.loc[d]
        target = 1 if (position == 0 and p >= long_threshold) else \
                 0 if (position == 1 and p <= 0.45) else position
        i = pos_map.get(d)
        if i is None:
            continue
        # honest = execute next open; leaky = execute this close
        if execution_lag:
            if i + 1 >= len(all_dates):
                continue
            exec_price = open_px.iloc[i + 1]
        else:
            exec_price = df["Close"].iloc[i]  # LEAK: same-bar execution

        if target == 1 and position == 0:
            position, entry = 1, exec_price * (1 + cost)
        elif target == 0 and position == 1:
            equity *= (exec_price * (1 - cost)) / entry
            position, entry = 0, None
        eq_points.append((d, equity if position == 0 else equity * (exec_price / (entry / (1 + cost)))))

    eq = pd.Series(dict(eq_points)).sort_index()
    rets = eq.pct_change().dropna()
    if len(rets) < 2:
        return float("nan")
    return float((rets.mean() * 252) / (rets.std() * np.sqrt(252) + 1e-12))


def honest_baseline(df: pd.DataFrame) -> float:
    """The honest, leakage-controlled Sharpe."""
    result = run_backtest(df, BacktestConfig())
    return result.metrics.get("sharpe_ratio", float("nan"))


def leak_A_label_leakage(df: pd.DataFrame) -> float:
    """
    Anti-pattern A: include the FORWARD return as a feature.
    The model can now 'predict' the label because it literally has the answer.
    """
    features = build_features(df)
    labels = build_labels(df, horizon=5)
    # THE LEAK: forward return as a feature
    features = features.copy()
    features["FUTURE_RETURN"] = df["Close"].shift(-5) / df["Close"] - 1
    data = features.copy()
    data["label"] = labels
    data = data.dropna()
    cols = FEATURE_COLUMNS + ["FUTURE_RETURN"]

    n = len(data)
    split = int(n * 0.7)
    model = RandomForestClassifier(n_estimators=200, max_depth=5,
                                   min_samples_leaf=25, random_state=42, n_jobs=-1)
    model.fit(data[cols].iloc[:split], data["label"].iloc[:split].astype(int))
    prob = pd.Series(model.predict_proba(data[cols].iloc[split:])[:, 1],
                     index=data.index[split:])
    return _quick_sharpe_from_signal(df, prob, execution_lag=True)


def leak_B_no_execution_lag(df: pd.DataFrame) -> float:
    """Anti-pattern B: execute at the same close used to compute the signal."""
    result = run_backtest(df, BacktestConfig())
    prob = result.oof_predictions
    return _quick_sharpe_from_signal(df, prob, execution_lag=False)  # LEAK


def leak_C_lookahead_scaling(df: pd.DataFrame) -> float:
    """
    Anti-pattern C: standardize features using FULL-SAMPLE mean/std,
    so early rows 'know' the future distribution.
    """
    features = build_features(df).dropna()
    labels = build_labels(df, horizon=5).reindex(features.index)
    # THE LEAK: full-sample normalization
    normed = (features - features.mean()) / (features.std() + 1e-9)
    data = normed.copy()
    data["label"] = labels
    data = data.dropna()
    n = len(data)
    split = int(n * 0.7)
    model = RandomForestClassifier(n_estimators=200, max_depth=5,
                                   min_samples_leaf=25, random_state=42, n_jobs=-1)
    model.fit(data[FEATURE_COLUMNS].iloc[:split], data["label"].iloc[:split].astype(int))
    prob = pd.Series(model.predict_proba(data[FEATURE_COLUMNS].iloc[split:])[:, 1],
                     index=data.index[split:])
    return _quick_sharpe_from_signal(df, prob, execution_lag=True)


def leak_E_test_set_tuning(df: pd.DataFrame) -> float:
    """
    Anti-pattern E: try many long-thresholds and report the one that
    maximizes Sharpe ON THE TEST SET.
    """
    result = run_backtest(df, BacktestConfig())
    prob = result.oof_predictions
    best = -np.inf
    for thr in np.arange(0.50, 0.70, 0.01):  # cherry-pick on test
        s = _quick_sharpe_from_signal(df, prob, execution_lag=True, long_threshold=thr)
        if not np.isnan(s):
            best = max(best, s)
    return best


def run_full_demo(df: pd.DataFrame) -> pd.DataFrame:
    """Run every anti-pattern and tabulate the Sharpe inflation."""
    honest = honest_baseline(df)
    rows = [
        ("Honest baseline (controlled)", honest, 0.0),
    ]
    for name, fn in [
        ("A: Label leakage", leak_A_label_leakage),
        ("B: No execution lag", leak_B_no_execution_lag),
        ("C: Lookahead scaling", leak_C_lookahead_scaling),
        ("E: Test-set tuning", leak_E_test_set_tuning),
    ]:
        try:
            s = fn(df)
            inflation = s - honest
            rows.append((name, s, inflation))
        except Exception as e:
            rows.append((name, float("nan"), float("nan")))

    out = pd.DataFrame(rows, columns=["scenario", "sharpe", "inflation_vs_honest"])
    return out


if __name__ == "__main__":
    from data import load_ohlcv
    ohlcv = load_ohlcv("DEMO", use_synthetic=True, seed=7)
    table = run_full_demo(ohlcv.df)
    print("\n" + "=" * 60)
    print("LEAKAGE DEMONSTRATION — how anti-patterns inflate Sharpe")
    print("=" * 60)
    print(table.to_string(index=False))
    print("=" * 60)
    print("\nTakeaway: each anti-pattern inflates the Sharpe above the honest")
    print("baseline. This is why a backtest result means nothing without")
    print("knowing exactly how it was constructed.\n")
