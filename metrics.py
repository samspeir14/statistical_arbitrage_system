"""Performance metrics. All returns are simple daily returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe_ratio(returns, min_obs=20):
    """Annualized Sharpe (rf = 0). NaN when there is too little data."""
    r = pd.Series(returns).dropna()
    if len(r) < min_obs:
        return np.nan
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS))


def annual_return(returns):
    """Geometric annualized return (CAGR) of a daily return series."""
    r = pd.Series(returns).dropna()
    if r.empty:
        return np.nan
    growth = float((1.0 + r).prod())
    if growth <= 0:
        return -1.0
    return growth ** (TRADING_DAYS / len(r)) - 1.0


def max_drawdown(returns):
    """Most negative peak-to-trough equity drawdown (a negative number)."""
    r = pd.Series(returns).dropna()
    if r.empty:
        return np.nan
    equity = (1.0 + r).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def annual_turnover(turnover):
    """Average gross notional traded per year, as a multiple of capital."""
    t = pd.Series(turnover).dropna()
    if t.empty:
        return np.nan
    years = len(t) / TRADING_DAYS
    return float(t.sum() / years) if years > 0 else np.nan


def summarize(returns, turnover=None, n_trades=None):
    """One row of headline stats for a return series."""
    row = {
        "sharpe": sharpe_ratio(returns),
        "ann_return": annual_return(returns),
        "max_drawdown": max_drawdown(returns),
    }
    if turnover is not None:
        row["ann_turnover"] = annual_turnover(turnover)
    if n_trades is not None:
        row["trades"] = int(n_trades)
    return row
