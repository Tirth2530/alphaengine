"""
Leakage unit tests — the proof that features are point-in-time safe.

The core test (test_features_no_lookahead) perturbs FUTURE price values and
asserts that features at the current timestamp DO NOT CHANGE. If any feature
used future data, perturbing the future would change it and the test fails.

This is the single most important test in the project: it mechanically proves
the absence of the most common backtest lie.
"""
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import build_features, build_labels, FEATURE_COLUMNS
from data import generate_synthetic_ohlcv


def test_features_no_lookahead():
    """Perturbing the future must not change current features."""
    ohlcv = generate_synthetic_ohlcv("TEST", n_days=500, seed=1)
    df = ohlcv.df.copy()

    features_original = build_features(df)

    # Pick a timestamp in the middle
    t = 300
    cutoff_date = df.index[t]

    # Perturb ALL future rows drastically
    df_perturbed = df.copy()
    df_perturbed.iloc[t + 1:] = df_perturbed.iloc[t + 1:] * 5.0

    features_perturbed = build_features(df_perturbed)

    # Features at and before t must be IDENTICAL
    orig = features_original.iloc[:t + 1]
    pert = features_perturbed.iloc[:t + 1]

    # Compare only non-NaN cells
    for col in FEATURE_COLUMNS:
        o = orig[col].dropna()
        p = pert[col].reindex(o.index)
        max_diff = (o - p).abs().max()
        assert max_diff < 1e-9, f"LEAKAGE in {col}: future perturbation changed past by {max_diff}"

    print("PASS: no feature uses future data (perturbation test)")


def test_label_is_forward_looking():
    """The label SHOULD look forward — verify it does (sanity check)."""
    ohlcv = generate_synthetic_ohlcv("TEST", n_days=200, seed=2)
    df = ohlcv.df
    labels = build_labels(df, horizon=5)
    # last `horizon` labels must be NaN (no future available)
    assert labels.iloc[-5:].isna().all(), "Label should be NaN where future is unavailable"
    print("PASS: label is correctly forward-looking and NaN at the end")


def test_no_nan_explosion():
    """Features should be mostly non-NaN after warmup."""
    ohlcv = generate_synthetic_ohlcv("TEST", n_days=500, seed=3)
    features = build_features(ohlcv.df)
    # after 60-day warmup, < 1% NaN
    after_warmup = features.iloc[60:]
    nan_frac = after_warmup.isna().mean().mean()
    assert nan_frac < 0.01, f"Too many NaNs after warmup: {nan_frac:.3f}"
    print("PASS: features are well-defined after warmup")


def test_backtest_runs_and_is_honest():
    """The honest backtest should produce a modest, finite Sharpe."""
    from backtest import run_backtest, BacktestConfig
    ohlcv = generate_synthetic_ohlcv("TEST", n_days=1000, seed=4)
    result = run_backtest(ohlcv.df)
    sharpe = result.metrics["sharpe_ratio"]
    assert np.isfinite(sharpe), "Sharpe must be finite"
    # An honest backtest on noisy data should NOT have an absurd Sharpe
    assert sharpe < 2.5, f"Suspiciously high honest Sharpe ({sharpe}) — check for leakage"
    print(f"PASS: honest backtest produces plausible Sharpe ({sharpe})")


def test_leakage_inflates_sharpe():
    """Label leakage MUST inflate Sharpe far above the honest baseline."""
    from leakage_demo import honest_baseline, leak_A_label_leakage
    ohlcv = generate_synthetic_ohlcv("TEST", n_days=1000, seed=5)
    honest = honest_baseline(ohlcv.df)
    leaked = leak_A_label_leakage(ohlcv.df)
    assert leaked > honest + 1.0, \
        f"Label leakage should massively inflate Sharpe (honest={honest}, leaked={leaked})"
    print(f"PASS: label leakage inflates Sharpe {honest:.2f} -> {leaked:.2f}")


if __name__ == "__main__":
    print("Running leakage test suite...\n")
    test_features_no_lookahead()
    test_label_is_forward_looking()
    test_no_nan_explosion()
    test_backtest_runs_and_is_honest()
    test_leakage_inflates_sharpe()
    print("\nAll tests passed.")
