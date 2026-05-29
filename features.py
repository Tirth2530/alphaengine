"""
Feature engineering for AlphaEngine.

EVERY feature here is computed using ONLY past and current data at each
timestamp. The cardinal rule of this module: no feature at row t may use
any information from row t+1 or later.

We enforce this with an explicit assertion harness in tests/test_no_leakage.py
that perturbs future values and confirms current features do not change.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing via EWM; min_periods ensures no early peeking
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series) -> pd.DataFrame:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return pd.DataFrame({"macd": macd, "macd_signal": signal, "macd_hist": macd - signal})


def _bollinger(close: pd.Series, period: int = 20) -> pd.Series:
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    # position within band in [0,1]; 0.5 = at the mean
    return (close - lower) / (upper - lower).replace(0, np.nan)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean() / close  # normalized ATR (fraction of price)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct the 12-feature matrix. All features are point-in-time safe.

    Features:
      rsi_14, rsi_7, macd, macd_hist, bb_position, atr_norm,
      ret_1d, ret_5d, ret_20d, vol_ratio, price_sma_ratio, mom_accel
    """
    close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]
    f = pd.DataFrame(index=df.index)

    f["rsi_14"] = _rsi(close, 14)
    f["rsi_7"] = _rsi(close, 7)

    macd = _macd(close)
    f["macd"] = macd["macd"]
    f["macd_hist"] = macd["macd_hist"]

    f["bb_position"] = _bollinger(close, 20)
    f["atr_norm"] = _atr(high, low, close, 14)

    f["ret_1d"] = close.pct_change(1)
    f["ret_5d"] = close.pct_change(5)
    f["ret_20d"] = close.pct_change(20)

    f["vol_ratio"] = volume / volume.rolling(20).mean()
    f["price_sma_ratio"] = close / close.rolling(50).mean()

    # momentum acceleration: change in 5d return (2nd-order momentum)
    f["mom_accel"] = f["ret_5d"].diff(5)

    return f


def build_labels(df: pd.DataFrame, horizon: int = 5, threshold: float = 0.0) -> pd.Series:
    """
    Label = sign of FORWARD return over `horizon` days.

    CRITICAL: the forward return at row t uses close[t+horizon], so this label
    is INHERENTLY future-looking — that is correct for a label. The leakage
    guard is that labels must be SHIFTED OUT of the feature set and the
    train/test split must purge the overlap window (see backtest.py).

    Returns 1 if forward return > threshold, else 0.
    """
    fwd_return = df["Close"].shift(-horizon) / df["Close"] - 1.0
    label = (fwd_return > threshold).astype("float")
    label[fwd_return.isna()] = np.nan  # preserve NaN where future is unavailable
    return label.rename("label")


FEATURE_COLUMNS = [
    "rsi_14", "rsi_7", "macd", "macd_hist", "bb_position", "atr_norm",
    "ret_1d", "ret_5d", "ret_20d", "vol_ratio", "price_sma_ratio", "mom_accel",
]
