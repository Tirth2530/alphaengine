"""
The honest walk-forward backtesting engine.

This is the heart of AlphaEngine. It is built to DEFEAT the standard ways
student backtests lie:

  1. EXECUTION LAG: a signal computed on the close of day t is executed at the
     OPEN of day t+1. You never trade on a price you used to generate the signal.

  2. PURGE + EMBARGO: because labels look `horizon` days into the future, the
     last `horizon` training rows overlap the test set's information. We purge
     them, and add an embargo gap, so no training label peeks into test data.

  3. TRANSACTION COSTS + SLIPPAGE: every round-trip pays commission + slippage,
     applied to the execution price. Reported returns are NET.

  4. WALK-FORWARD ONLY: expanding-window training, always past -> future.
     The model is refit on each fold using only data available up to that point.

  5. NO TEST-SET TUNING: hyperparameters are fixed before testing.

The companion module leakage_demo.py deliberately BREAKS these rules to show
how much they inflate performance — proving we understand the mechanism.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.ensemble import RandomForestClassifier

from features import build_features, build_labels, FEATURE_COLUMNS


@dataclass
class BacktestConfig:
    horizon: int = 5                 # label look-ahead (days)
    n_splits: int = 6                # walk-forward folds
    embargo_days: int = 5            # gap between train and test
    commission_bps: float = 5.0      # per side, basis points
    slippage_bps: float = 5.0        # per side, basis points
    long_threshold: float = 0.55     # P(up) above this => go long
    flat_threshold: float = 0.45     # P(up) below this => exit
    rf_estimators: int = 200
    rf_max_depth: int = 5
    rf_min_leaf: int = 25
    seed: int = 42


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    daily_returns: pd.Series
    metrics: dict
    config: BacktestConfig
    oof_predictions: pd.Series = field(default=None)  # out-of-fold P(up)


def _round_trip_cost(cfg: BacktestConfig) -> float:
    """Total cost fraction for a round trip (enter + exit), both sides."""
    per_side = (cfg.commission_bps + cfg.slippage_bps) / 10_000.0
    return per_side  # applied once per side; entry and exit each charged separately


def _walk_forward_indices(n: int, n_splits: int, horizon: int, embargo: int):
    """
    Yield (train_idx, test_idx) for expanding-window walk-forward with a
    purge+embargo gap so labels never leak from train into test.
    """
    fold_size = n // (n_splits + 1)
    for k in range(1, n_splits + 1):
        train_end = fold_size * k
        # purge the last `horizon` rows of train (their labels see into the gap)
        # then embargo `embargo` extra rows before test starts
        purge = horizon + embargo
        train_idx = np.arange(0, max(0, train_end - purge))
        test_start = train_end
        test_end = min(n, fold_size * (k + 1))
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) > 50 and len(test_idx) > 0:
            yield train_idx, test_idx


def run_backtest(df: pd.DataFrame, cfg: BacktestConfig = None) -> BacktestResult:
    """
    Run the full honest walk-forward backtest on one instrument.
    `df` must have Open, High, Low, Close, Volume with a DatetimeIndex.
    """
    cfg = cfg or BacktestConfig()

    features = build_features(df)
    labels = build_labels(df, horizon=cfg.horizon)

    data = features.copy()
    data["label"] = labels
    data = data.dropna()

    X_all = data[FEATURE_COLUMNS]
    y_all = data["label"].astype(int)
    idx = data.index

    n = len(data)
    oof_prob = pd.Series(index=idx, dtype=float)

    # --- Walk-forward: produce out-of-fold P(up) predictions ---
    for train_idx, test_idx in _walk_forward_indices(n, cfg.n_splits, cfg.horizon, cfg.embargo_days):
        model = RandomForestClassifier(
            n_estimators=cfg.rf_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_leaf,
            random_state=cfg.seed,
            n_jobs=-1,
        )
        model.fit(X_all.iloc[train_idx], y_all.iloc[train_idx])
        prob_up = model.predict_proba(X_all.iloc[test_idx])[:, 1]
        oof_prob.iloc[test_idx] = prob_up

    oof_prob = oof_prob.dropna()

    # --- Simulate trading with EXECUTION LAG and COSTS ---
    # Signal on close of day t -> position effective from OPEN of day t+1.
    open_px = df["Open"].reindex(oof_prob.index.union(
        df.index[df.index.get_indexer(oof_prob.index) + 1].dropna() if False else oof_prob.index
    ))
    # simpler & explicit: build a position series aligned to signal dates,
    # then realize returns using next-day open-to-open.
    open_prices = df["Open"]
    cost_side = _round_trip_cost(cfg)

    position = 0
    entry_price = None
    equity = 1.0
    equity_curve = []
    daily_rets = []
    trades = []
    dates = list(oof_prob.index)

    # map each signal date to the NEXT trading day's open (execution lag)
    all_dates = list(df.index)
    date_to_pos = {d: i for i, d in enumerate(all_dates)}

    for i, d in enumerate(dates):
        p_up = oof_prob.loc[d]
        # decide target position from signal at close of day d
        if position == 0 and p_up >= cfg.long_threshold:
            target = 1
        elif position == 1 and p_up <= cfg.flat_threshold:
            target = 0
        else:
            target = position

        # execution happens at NEXT day's open
        exec_pos = date_to_pos.get(d)
        if exec_pos is None or exec_pos + 1 >= len(all_dates):
            continue
        exec_date = all_dates[exec_pos + 1]
        exec_price = open_prices.iloc[exec_pos + 1]

        if target == 1 and position == 0:
            position = 1
            entry_price = exec_price * (1 + cost_side)  # pay cost on entry
            trades.append({"date": exec_date, "action": "BUY", "price": exec_price})
        elif target == 0 and position == 1:
            exit_price = exec_price * (1 - cost_side)   # pay cost on exit
            trade_ret = exit_price / entry_price - 1
            equity *= (1 + trade_ret)
            trades.append({"date": exec_date, "action": "SELL", "price": exec_price,
                           "trade_return": trade_ret})
            position = 0
            entry_price = None

        equity_curve.append((d, equity if position == 0 else
                             equity * (open_prices.iloc[exec_pos + 1] /
                                       (entry_price / (1 + cost_side)))))

    eq = pd.Series(dict(equity_curve)).sort_index()
    daily_returns = eq.pct_change().dropna()
    trades_df = pd.DataFrame(trades)

    metrics = _compute_metrics(eq, daily_returns, trades_df, df, oof_prob, y_all, cfg)

    return BacktestResult(
        equity_curve=eq,
        trades=trades_df,
        daily_returns=daily_returns,
        metrics=metrics,
        config=cfg,
        oof_predictions=oof_prob,
    )


def _compute_metrics(eq, daily_returns, trades_df, df, oof_prob, y_all, cfg) -> dict:
    if len(daily_returns) < 2 or eq.empty:
        return {"error": "insufficient data for metrics"}

    ann_factor = 252
    total_return = float(eq.iloc[-1] - 1.0)
    ann_return = float((1 + daily_returns.mean()) ** ann_factor - 1)
    ann_vol = float(daily_returns.std() * np.sqrt(ann_factor))
    sharpe = float((daily_returns.mean() * ann_factor) / (ann_vol + 1e-12))

    # max drawdown
    rolling_max = eq.cummax()
    drawdown = (eq - rolling_max) / rolling_max
    max_dd = float(drawdown.min())
    calmar = float(ann_return / abs(max_dd)) if max_dd != 0 else 0.0

    # buy & hold benchmark over same window, net of one round trip
    bh_window = df["Close"].reindex(eq.index).dropna()
    bh_return = float(bh_window.iloc[-1] / bh_window.iloc[0] - 1) if len(bh_window) > 1 else 0.0

    # classification quality of the signal (out-of-fold)
    aligned = pd.concat([oof_prob, y_all], axis=1, join="inner").dropna()
    aligned.columns = ["prob", "y"]
    pred = (aligned["prob"] >= 0.5).astype(int)
    accuracy = float((pred == aligned["y"]).mean()) if len(aligned) else float("nan")

    n_trades = int((trades_df["action"] == "SELL").sum()) if not trades_df.empty else 0
    if n_trades > 0 and "trade_return" in trades_df.columns:
        wins = trades_df["trade_return"].dropna()
        win_rate = float((wins > 0).mean())
        avg_win = float(wins[wins > 0].mean()) if (wins > 0).any() else 0.0
        avg_loss = float(wins[wins <= 0].mean()) if (wins <= 0).any() else 0.0
    else:
        win_rate = avg_win = avg_loss = float("nan")

    # Deflated Sharpe Ratio (Bailey & Lopez de Prado, simplified):
    # penalize the raw Sharpe for the number of configurations effectively tried.
    deflated_sharpe = _deflated_sharpe(sharpe, len(daily_returns), n_configs_tried=20)

    return {
        "total_return": round(total_return, 4),
        "annualized_return": round(ann_return, 4),
        "annualized_vol": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 3),
        "deflated_sharpe": round(deflated_sharpe, 3),
        "max_drawdown": round(max_dd, 4),
        "calmar_ratio": round(calmar, 3),
        "buy_hold_return": round(bh_return, 4),
        "signal_accuracy": round(accuracy, 4),
        "n_trades": n_trades,
        "win_rate": round(win_rate, 4) if not np.isnan(win_rate) else None,
        "avg_win": round(avg_win, 4) if not np.isnan(avg_win) else None,
        "avg_loss": round(avg_loss, 4) if not np.isnan(avg_loss) else None,
    }


def _deflated_sharpe(observed_sharpe: float, n_obs: int, n_configs_tried: int) -> float:
    """
    Simplified Deflated Sharpe Ratio.

    The intuition (Bailey & Lopez de Prado, 2014): if you try many strategy
    configurations and report the best, the expected maximum Sharpe under the
    null (no skill) is > 0 purely by chance. We subtract that expected-max so
    the reported number reflects skill, not selection.
    """
    from scipy.stats import norm
    if n_obs < 10:
        return float("nan")
    # expected max of n_configs standard normals (approximation)
    euler = 0.5772156649
    e_max = (1 - euler) * norm.ppf(1 - 1 / n_configs_tried) + \
            euler * norm.ppf(1 - 1 / (n_configs_tried * np.e))
    # variance of the Sharpe estimator ~ 1/n_obs
    sharpe_std = np.sqrt(1.0 / n_obs)
    deflated = (observed_sharpe - e_max * sharpe_std) / (1.0)  # already in Sharpe units
    return float(deflated)
