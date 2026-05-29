"""
Portfolio-level runner: run the honest backtest across many instruments and
report AGGREGATE results. Single-ticker results are noisy; the honest story is
in the cross-sectional average.

Also runs the leakage demo across all tickers and reports the AVERAGE inflation
per anti-pattern — which is far more honest than showing one cherry-picked seed.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from data import load_ohlcv
from backtest import run_backtest, BacktestConfig
from leakage_demo import (honest_baseline, leak_A_label_leakage,
                          leak_B_no_execution_lag, leak_C_lookahead_scaling,
                          leak_E_test_set_tuning)


DEFAULT_UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM",
                    "V", "WMT", "PG", "XOM", "JNJ", "HD", "BAC", "DIS"]


def run_portfolio(tickers=None, use_synthetic=True) -> dict:
    """Run honest backtest across the universe; aggregate the metrics."""
    tickers = tickers or DEFAULT_UNIVERSE
    rows = []
    for tk in tickers:
        try:
            ohlcv = load_ohlcv(tk, use_synthetic=use_synthetic)
            res = run_backtest(ohlcv.df)
            m = res.metrics
            if "error" in m:
                continue
            rows.append({
                "ticker": tk,
                "sharpe": m["sharpe_ratio"],
                "deflated_sharpe": m["deflated_sharpe"],
                "ann_return": m["annualized_return"],
                "max_dd": m["max_drawdown"],
                "bh_return": m["buy_hold_return"],
                "n_trades": m["n_trades"],
                "signal_acc": m["signal_accuracy"],
            })
        except Exception as e:
            print(f"  skip {tk}: {e}")

    df = pd.DataFrame(rows)
    summary = {
        "n_instruments": len(df),
        "mean_sharpe": round(df["sharpe"].mean(), 3),
        "median_sharpe": round(df["sharpe"].median(), 3),
        "mean_deflated_sharpe": round(df["deflated_sharpe"].mean(), 3),
        "mean_signal_accuracy": round(df["signal_acc"].mean(), 4),
        "pct_beating_buyhold": round((df["ann_return"] > df["bh_return"]).mean(), 3),
        "mean_max_drawdown": round(df["max_dd"].mean(), 4),
    }
    return {"per_ticker": df, "summary": summary}


def run_leakage_study(tickers=None, use_synthetic=True) -> pd.DataFrame:
    """Average leakage inflation across the universe — the honest version."""
    tickers = tickers or DEFAULT_UNIVERSE[:10]
    records = {"A: Label leakage": [], "B: No execution lag": [],
               "C: Lookahead scaling": [], "E: Test-set tuning": []}
    honest_sharpes = []

    for tk in tickers:
        try:
            df = load_ohlcv(tk, use_synthetic=use_synthetic).df
            h = honest_baseline(df)
            honest_sharpes.append(h)
            records["A: Label leakage"].append(leak_A_label_leakage(df) - h)
            records["B: No execution lag"].append(leak_B_no_execution_lag(df) - h)
            records["C: Lookahead scaling"].append(leak_C_lookahead_scaling(df) - h)
            records["E: Test-set tuning"].append(leak_E_test_set_tuning(df) - h)
        except Exception:
            continue

    rows = [("Honest baseline", np.mean(honest_sharpes), 0.0)]
    for name, infl in records.items():
        rows.append((name, np.mean(honest_sharpes) + np.mean(infl), np.mean(infl)))
    return pd.DataFrame(rows, columns=["scenario", "mean_sharpe", "mean_inflation"])


if __name__ == "__main__":
    print("=" * 64)
    print("ALPHAENGINE — Honest Portfolio Backtest (synthetic universe)")
    print("=" * 64)
    result = run_portfolio()
    print("\nPer-instrument results:")
    print(result["per_ticker"].to_string(index=False))
    print("\nAggregate summary:")
    for k, v in result["summary"].items():
        print(f"  {k:28s}: {v}")

    print("\n" + "=" * 64)
    print("LEAKAGE STUDY — average Sharpe inflation per anti-pattern")
    print("=" * 64)
    study = run_leakage_study()
    print(study.to_string(index=False))
    print("\nThe honest baseline is modest. Each anti-pattern inflates it.")
    print("Label leakage is the most dangerous and the most common.\n")
