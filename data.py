"""
Data layer for AlphaEngine.

Provides OHLCV data either from yfinance (live) or from a realistic
synthetic generator (offline, reproducible, used for tests and demos).

The synthetic generator uses a regime-switching geometric Brownian motion
with volatility clustering (GARCH-like) so that backtests on it behave
like real markets: fat tails, vol clustering, trends and reversals.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class OHLCV:
    """Container for a single instrument's price history."""
    ticker: str
    df: pd.DataFrame  # columns: Open, High, Low, Close, Volume ; DatetimeIndex

    def __post_init__(self) -> None:
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"OHLCV for {self.ticker} missing columns: {missing}")
        if not isinstance(self.df.index, pd.DatetimeIndex):
            raise ValueError(f"OHLCV for {self.ticker} must have a DatetimeIndex")


def generate_synthetic_ohlcv(
    ticker: str,
    n_days: int = 1500,
    start: str = "2018-01-01",
    seed: int | None = None,
    annual_drift: float = 0.07,
    base_annual_vol: float = 0.20,
) -> OHLCV:
    """
    Generate realistic synthetic daily OHLCV with:
      - regime switching (bull / bear / choppy) via a hidden Markov-ish process
      - volatility clustering (GARCH(1,1)-style conditional variance)
      - intraday high/low consistent with close-to-close moves

    This is deliberately NOT a clean random walk: it has exploitable structure
    (momentum within regimes) AND noise, so an honest backtest finds a modest,
    not absurd, edge.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)

    # --- Regime process: 0=bull, 1=bear, 2=choppy ---
    # transition matrix (persistent regimes)
    P = np.array([
        [0.97, 0.01, 0.02],
        [0.02, 0.96, 0.02],
        [0.03, 0.03, 0.94],
    ])
    regime_drift = np.array([annual_drift, -annual_drift * 1.5, 0.0]) / 252.0
    regime_vol_mult = np.array([0.8, 1.8, 1.1])

    regimes = np.zeros(n_days, dtype=int)
    regimes[0] = 0
    for t in range(1, n_days):
        regimes[t] = rng.choice(3, p=P[regimes[t - 1]])

    # --- GARCH(1,1) conditional variance for vol clustering ---
    daily_var_base = (base_annual_vol ** 2) / 252.0
    omega = daily_var_base * 0.05
    alpha = 0.08   # reaction to last shock
    beta = 0.90    # persistence
    cond_var = np.empty(n_days)
    cond_var[0] = daily_var_base
    shocks = rng.standard_normal(n_days)
    returns = np.empty(n_days)

    max_daily_var = (0.10 ** 2)  # cap conditional vol at 10%/day for stability
    for t in range(n_days):
        if t > 0:
            cond_var[t] = omega + alpha * (returns[t - 1] ** 2) + beta * cond_var[t - 1]
            cond_var[t] = min(cond_var[t], max_daily_var)
        vol_t = np.sqrt(cond_var[t]) * regime_vol_mult[regimes[t]]
        drift_t = regime_drift[regimes[t]]
        # clip the standardized shock to +/- 5 sigma to avoid pathological tails
        r = drift_t + vol_t * np.clip(shocks[t], -5, 5)
        returns[t] = np.clip(r, -0.25, 0.25)  # no single day moves more than 25%

    # --- Build price path ---
    close = 100.0 * np.exp(np.cumsum(returns))

    # --- Construct OHLC consistent with closes ---
    # open near previous close with small gap; high/low bracket the move
    open_ = np.empty(n_days)
    high = np.empty(n_days)
    low = np.empty(n_days)
    open_[0] = 100.0
    for t in range(n_days):
        prev_close = close[t - 1] if t > 0 else 100.0
        gap = rng.normal(0, np.sqrt(cond_var[t]) * 0.3)
        open_[t] = prev_close * (1 + gap)
        intraday_range = abs(rng.normal(0, np.sqrt(cond_var[t]))) * close[t]
        hi = max(open_[t], close[t]) + intraday_range * 0.5
        lo = min(open_[t], close[t]) - intraday_range * 0.5
        high[t] = hi
        low[t] = max(lo, 0.01)

    volume = rng.lognormal(mean=15, sigma=0.4, size=n_days).astype(int)
    # volume spikes in high-vol regimes
    volume = (volume * (1 + 0.5 * (regime_vol_mult[regimes] - 0.8))).astype(int)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    return OHLCV(ticker=ticker, df=df)


def load_ohlcv(ticker: str, period: str = "5y", use_synthetic: bool = True,
               seed: int | None = None) -> OHLCV:
    """
    Load price data. Defaults to synthetic so the whole project runs offline
    and reproducibly. Set use_synthetic=False to pull live data via yfinance.
    """
    if use_synthetic:
        # deterministic seed per ticker so results are reproducible
        s = seed if seed is not None else abs(hash(ticker)) % (2**31)
        return generate_synthetic_ohlcv(ticker, seed=s)

    import yfinance as yf  # imported lazily so offline use needs no install
    raw = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for {ticker}")
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return OHLCV(ticker=ticker, df=raw)
