# AlphaEngine — An Honest Walk-Forward Backtesting Framework

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)
![Focus](https://img.shields.io/badge/focus-leakage--free%20backtesting-red)

> Most backtests lie. This one is built to prove it doesn't — and to demonstrate exactly *how* the common lies work.

AlphaEngine is a machine-learning trading-signal backtester whose primary contribution is **rigor, not returns**. It models transaction costs, enforces execution lag, uses purge/embargo walk-forward splits, reports the Deflated Sharpe Ratio, and ships a **leakage demonstration** that deliberately introduces each classic lookahead-bias anti-pattern to quantify how much each one inflates performance.

---

## Why this exists

Every quant hiring manager has seen hundreds of student projects reporting Sharpe ratios of 3+. Almost all of them are leaking future information and don't know it. A clean-looking equity curve proves nothing.

This project takes the opposite stance: it openly confronts every way a backtest can deceive you, and measures the damage each one does.

**The honest result on a 15-instrument synthetic universe:**

| Metric | Value |
|--------|------:|
| Mean Sharpe (net of costs) | **0.44** |
| Mean Deflated Sharpe | **0.38** |
| Mean signal accuracy | **50.2%** |
| % beating buy-and-hold | 60% |

A signal accuracy near 50% and a modest Sharpe is **what honesty looks like**. The value is not the number — it's that the number is real.

---

## The leakage demonstration (the centerpiece)

Run `python leakage_demo.py` and you get:

| Scenario | Mean Sharpe | Inflation vs honest |
|----------|------------:|--------------------:|
| **Honest baseline (controlled)** | 0.43 | — |
| A: Label leakage (future return as feature) | **3.28** | **+2.86** |
| B: No execution lag (trade on signal-bar close) | 0.40 | -0.02 |
| C: Lookahead scaling (full-sample normalization) | 0.69 | +0.26 |
| E: Test-set tuning (cherry-pick threshold on test) | 0.73 | +0.30 |

**Label leakage alone turns a useless 0.43-Sharpe strategy into a "3.28-Sharpe" fiction.** This is the single most common reason student backtests are wrong. The demo proves we understand the mechanism — which is far more valuable than a clean result.

---

## How the honesty is enforced

1. **Execution lag.** A signal computed on the close of day *t* is executed at the **open of day t+1**. You never trade on a price you used to generate the signal. (`backtest.py`)

2. **Purge + embargo.** Because the label looks `horizon` days forward, the last `horizon` rows of each training fold overlap the test window. They are **purged**, and an additional **embargo** gap is inserted. (`_walk_forward_indices`)

3. **Transaction costs + slippage.** Every entry and exit pays commission + slippage in basis points. All reported returns are **net**. (`BacktestConfig`)

4. **Walk-forward only.** Expanding-window training, always past → future. The model is refit on each fold. No shuffling across time.

5. **Deflated Sharpe Ratio.** The raw Sharpe is penalized for the number of configurations effectively tried, following Bailey & López de Prado (2014). (`_deflated_sharpe`)

6. **A mechanical leakage test.** `tests/test_no_leakage.py` perturbs *future* price values by 5x and asserts that *current* features are unchanged to within 1e-9. If any feature peeked at the future, this test fails.

---

## Architecture

```
data.py          → OHLCV loader (synthetic regime-switching GBM, or live yfinance)
features.py      → 12 point-in-time features + forward-looking label
backtest.py      → walk-forward engine: execution lag, purge/embargo, costs, DSR
leakage_demo.py  → deliberately breaks the rules; quantifies Sharpe inflation
portfolio.py     → runs the universe; aggregate honest results + leakage study
tests/
  test_no_leakage.py → mechanical proof that features are point-in-time safe
```

## The 12 features (all point-in-time safe)
`rsi_14`, `rsi_7`, `macd`, `macd_hist`, `bb_position`, `atr_norm`, `ret_1d`, `ret_5d`, `ret_20d`, `vol_ratio`, `price_sma_ratio`, `mom_accel`

## Setup
```bash
pip install -r requirements.txt

# Run the honest portfolio backtest + leakage study (offline, synthetic data)
python portfolio.py

# Run the leakage demonstration on its own
python leakage_demo.py

# Run the test suite (proves no lookahead)
python tests/test_no_leakage.py

# To use real market data instead of synthetic:
#   in any load_ohlcv call, set use_synthetic=False (requires `pip install yfinance`)
```

## Why synthetic data by default?
The synthetic generator is a **regime-switching GBM with GARCH volatility clustering** — it has fat tails, vol clustering, and trending/choppy regimes, so backtests on it behave like real markets. Using it by default makes the entire project **reproducible and offline-runnable** (no API dependency, no survivorship-biased ticker universe). Set `use_synthetic=False` to run on live yfinance data.

## Methodology notes & honest limitations
- **Synthetic universe** by default: results are illustrative of the *framework*, not a claim about real-market alpha. Swap in real data to test on markets.
- **No survivorship-bias correction** when using a hand-picked live ticker list — a known limitation; a production study would use a point-in-time index constituency.
- **Costs are modeled, not measured** from live bid-ask spreads.
- **Simple long/flat strategy** — no shorting, no position sizing, no portfolio optimization across instruments. Drawdowns are correspondingly large. The point is the *evaluation framework*, not the strategy.
- **Past performance, even honest, does not predict future returns.**

## Interview defense
- *"Where could lookahead bias enter?"* → Point-in-time indicators (proven by the perturbation test), label shift, T+1 open execution, purge/embargo between folds, no test-set tuning.
- *"Did you model costs?"* → Yes, commission + slippage per side, returns are net; see `BacktestConfig`.
- *"What's your Deflated Sharpe?"* → Reported alongside raw Sharpe, penalized for configs tried.
- *"How do I know your features don't leak?"* → Run `tests/test_no_leakage.py`; it perturbs the future and asserts the past is unchanged.

## Resume bullet
> Built a walk-forward ML backtesting framework with modeled transaction costs, T+1 execution lag, purge/embargo splits, and Deflated Sharpe Ratio; includes a leakage-demonstration quantifying how common anti-patterns inflate backtested Sharpe (e.g. label leakage: 0.43 → 3.28).

## References
- Bailey, D. & López de Prado, M. (2014). *The Deflated Sharpe Ratio.*
- López de Prado, M. (2018). *Advances in Financial Machine Learning* — purging & embargoing.
