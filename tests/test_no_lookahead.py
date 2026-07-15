"""Tests for the no-lookahead contract and the position state machine.

The contract: a signal computed from close t fills at close t+1 and first
affects P&L on day t+2. Nothing computed at day t may depend on data after t.
"""

import numpy as np
import pandas as pd
import pytest

from backtest import run_backtest
from signals import compute_spreads, generate_positions, rolling_zscore


def make_synthetic_prices(n_days=800, seed=7):
    """Two cointegrated series (AAA ~ 0.85 * BBB) plus two unrelated walks."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-02", periods=n_days)
    log_b = np.log(50.0) + np.cumsum(rng.normal(0, 0.010, n_days))
    noise = np.zeros(n_days)
    shocks = rng.normal(0, 0.004, n_days)
    for t in range(1, n_days):
        noise[t] = 0.92 * noise[t - 1] + shocks[t]
    log_a = 0.30 + 0.85 * log_b + noise
    log_c = np.log(30.0) + np.cumsum(rng.normal(0, 0.012, n_days))
    log_d = np.log(80.0) + np.cumsum(rng.normal(0, 0.009, n_days))
    return pd.DataFrame(
        {"AAA": np.exp(log_a), "BBB": np.exp(log_b),
         "CCC": np.exp(log_c), "DDD": np.exp(log_d)},
        index=idx,
    )


def synthetic_pairs():
    return pd.DataFrame([{
        "pair": "AAA/BBB", "ticker_a": "AAA", "ticker_b": "BBB",
        "pvalue": 0.001, "hedge_ratio": 0.85,
    }])


def run_pipeline(prices):
    pairs = synthetic_pairs()
    spreads = compute_spreads(np.log(prices), pairs)
    z = rolling_zscore(spreads, window=60)
    positions = generate_positions(z, entry_z=2.0, stop_z=4.0, max_concurrent=10)
    results = run_backtest(prices, pairs, positions, cost_bps=10.0, max_concurrent=10)
    return positions, results


def test_truncation_invariance():
    """Everything known at day t must be identical whether or not the future exists.

    Run the full pipeline on all 800 days and on the first 650 only; every
    position and every portfolio return on the common index must match
    exactly. Any lookahead (centered windows, full-sample statistics, shift
    in the wrong direction) breaks this.
    """
    prices = make_synthetic_prices()
    pos_full, res_full = run_pipeline(prices)
    pos_trunc, res_trunc = run_pipeline(prices.iloc[:650])

    common = pos_trunc.index
    pd.testing.assert_frame_equal(pos_full.loc[common], pos_trunc)
    pd.testing.assert_series_equal(
        res_full["portfolio"].loc[common, "net"],
        res_trunc["portfolio"]["net"],
    )
    # sanity: the synthetic pair actually trades, so the test has teeth
    assert (pos_trunc != 0).to_numpy().any()


def test_signal_fills_next_close_and_pays_the_day_after():
    """Signal at t -> fill (and cost) at t+1 -> first P&L at t+2, last P&L on exit-fill day."""
    idx = pd.bdate_range("2020-01-01", periods=12)
    rng = np.random.default_rng(3)
    prices = pd.DataFrame({
        "AAA": 100 * np.cumprod(1 + rng.normal(0.002, 0.01, 12)),
        "BBB": 90 * np.cumprod(1 + rng.normal(-0.001, 0.01, 12)),
    }, index=idx)
    pairs = pd.DataFrame([{
        "pair": "AAA/BBB", "ticker_a": "AAA", "ticker_b": "BBB",
        "pvalue": 0.01, "hedge_ratio": 1.0,
    }])

    target = pd.DataFrame(0, index=idx, columns=["AAA/BBB"], dtype=np.int8)
    target.iloc[4:7] = 1  # entry signal day 4, exit signal day 7

    res = run_backtest(prices, pairs, target, cost_bps=10.0, max_concurrent=10)
    turnover = res["pair_turnover"]["AAA/BBB"].to_numpy()
    gross = res["pair_gross"]["AAA/BBB"].to_numpy()

    # fills: entry at close of day 5, exit at close of day 8 — nothing else
    assert set(np.flatnonzero(turnover > 0)) == {5, 8}
    # P&L: held close 5 -> close 8, so returns accrue on days 6, 7, 8 only
    assert set(np.flatnonzero(gross != 0)) == {6, 7, 8}


def test_future_price_change_cannot_alter_past_results():
    """Perturbing the final price must leave every earlier day untouched."""
    prices = make_synthetic_prices()
    _, res_base = run_pipeline(prices)

    bumped = prices.copy()
    bumped.iloc[-1, 0] *= 1.10
    _, res_bumped = run_pipeline(bumped)

    pd.testing.assert_series_equal(
        res_base["portfolio"]["net"].iloc[:-1],
        res_bumped["portfolio"]["net"].iloc[:-1],
    )


def test_state_machine_entry_exit_stop_and_block():
    """Entry above 2, stop beyond 4, blocked until z re-crosses 0, then re-entry."""
    z_values = [np.nan, 0.0, 2.5, 4.5, 3.0, 2.6, -0.1, 2.4]
    z = pd.DataFrame({"P": z_values},
                     index=pd.bdate_range("2020-01-01", periods=len(z_values)))
    pos = generate_positions(z, entry_z=2.0, stop_z=4.0, max_concurrent=10)
    assert pos["P"].tolist() == [0, 0, -1, 0, 0, 0, 0, -1]


def test_no_entry_when_z_already_beyond_stop():
    z = pd.DataFrame({"P": [0.0, 4.5, 4.2, 3.0, 0.5]},
                     index=pd.bdate_range("2020-01-01", periods=5))
    pos = generate_positions(z, entry_z=2.0, stop_z=4.0, max_concurrent=10)
    # no entry at 4.5/4.2 (beyond stop); enters at 3.0; still short at 0.5
    # because z has not yet crossed 0
    assert pos["P"].tolist() == [0, 0, 0, -1, -1]


def test_max_concurrent_cap_respects_priority():
    idx = pd.bdate_range("2020-01-01", periods=3)
    z = pd.DataFrame({
        "P1": [-2.5, -2.5, -2.5],
        "P2": [-2.5, 0.5, 0.5],   # exits on day 1, freeing a slot
        "P3": [-2.5, -2.5, -2.5],
    }, index=idx)
    pos = generate_positions(z, entry_z=2.0, stop_z=4.0, max_concurrent=2)
    assert pos.iloc[0].tolist() == [1, 1, 0]   # P3 rationed out by priority
    assert pos.iloc[1].tolist() == [1, 0, 1]   # freed slot goes to P3
    assert pos.iloc[2].tolist() == [1, 0, 1]


def test_costs_charged_on_fill_day_at_10bps_per_side():
    idx = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"AAA": [100.0] * 6, "BBB": [50.0] * 6}, index=idx)
    pairs = pd.DataFrame([{
        "pair": "AAA/BBB", "ticker_a": "AAA", "ticker_b": "BBB",
        "pvalue": 0.01, "hedge_ratio": 1.0,
    }])
    target = pd.DataFrame(0, index=idx, columns=["AAA/BBB"], dtype=np.int8)
    target.iloc[1:3] = 1  # signal day 1 -> fill day 2; exit signal day 3 -> fill day 4

    res = run_backtest(prices, pairs, target, cost_bps=10.0, max_concurrent=10)
    net = res["pair_net"]["AAA/BBB"]
    # flat prices: the only P&L is cost; gross weight per pair is 1.0, so each
    # fill costs 10 bps of pair capital, on the fill day
    expected = pd.Series([0.0, 0.0, -0.001, 0.0, -0.001, 0.0], index=idx,
                         name="AAA/BBB")
    pd.testing.assert_series_equal(net, expected)
