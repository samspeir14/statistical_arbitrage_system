"""Vectorized backtest engine.

Timing convention (the no-lookahead contract, enforced by tests):
  * the target position for a pair is decided from the z-score at close t
  * the trade fills at the close of t+1        -> executed = target.shift(1)
  * a position held at close s earns day s+1's asset returns
so a signal on day t first affects P&L on day t+2. Transaction costs are
charged on the fill day: cost_bps per side, i.e. cost = cost_bps/1e4 times
the change in each executed leg's weight.

Capital convention: each pair runs on its own "unit" of capital with gross
exposure 1 while active — weight 1/(1+|beta|) on leg A against -beta/(1+|beta|)
on leg B. The portfolio gives each pair a fixed slot of 1/max_concurrent of
total capital (idle slots sit in cash at 0%), which keeps portfolio gross
exposure <= 1 and avoids cross-pair rebalancing churn when pairs enter/exit.
Open positions hold constant weights (no daily re-levering), so costs accrue
only on entries, exits and flips.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(prices, pairs, target_positions, cost_bps=10.0, max_concurrent=10):
    """Turn target positions into gross/net returns, turnover and trades.

    Returns a dict with per-pair DataFrames (per unit of pair capital) and a
    portfolio DataFrame (per unit of total capital).
    """
    pair_names = list(pairs["pair"])
    rets = prices.pct_change(fill_method=None).fillna(0.0)

    ret_a = rets[list(pairs["ticker_a"])].copy()
    ret_a.columns = pair_names
    ret_b = rets[list(pairs["ticker_b"])].copy()
    ret_b.columns = pair_names

    beta = pairs["hedge_ratio"].to_numpy()
    gross_exposure = 1.0 + np.abs(beta)
    unit_a = pd.Series(1.0 / gross_exposure, index=pair_names)
    unit_b = pd.Series(-beta / gross_exposure, index=pair_names)

    target = target_positions[pair_names].astype(float)
    executed = target.shift(1).fillna(0.0)  # fill at the close AFTER the signal

    w_a = executed.mul(unit_a, axis=1)
    w_b = executed.mul(unit_b, axis=1)

    # a position established at close s earns returns from day s+1 onward
    held_a = w_a.shift(1).fillna(0.0)
    held_b = w_b.shift(1).fillna(0.0)

    pair_gross = held_a * ret_a + held_b * ret_b
    pair_turnover = w_a.diff().abs().fillna(0.0) + w_b.diff().abs().fillna(0.0)
    pair_costs = (cost_bps / 1e4) * pair_turnover
    pair_net = pair_gross - pair_costs

    slot = 1.0 / max_concurrent
    portfolio = pd.DataFrame({
        "gross": pair_gross.sum(axis=1) * slot,
        "net": pair_net.sum(axis=1) * slot,
        "turnover": pair_turnover.sum(axis=1) * slot,
    })

    # a "trade" = opening a new position (a flip counts as one new position)
    prev_target = target.shift(1).fillna(0.0)
    entries = (target != prev_target) & (target != 0)

    return {
        "pair_gross": pair_gross,
        "pair_net": pair_net,
        "pair_turnover": pair_turnover,
        "portfolio": portfolio,
        "entries": entries,
        "executed_positions": executed,
    }
