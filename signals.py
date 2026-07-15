"""Signal construction: cointegration screen, spreads, z-scores, positions.

Everything that is *fit* (pair selection, hedge ratios) uses training data
only. The rolling z-score is a purely backward-looking transform, so it may
run over the full sample without refitting anything.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


def find_cointegrated_pairs(train_log_prices, pvalue_threshold=0.05, top_n=20,
                            verbose=True):
    """Engle-Granger cointegration test on every ticker pair, TRAIN DATA ONLY.

    Pairs are tested in one fixed (alphabetical) ordering: coint(log A, log B)
    with A < B. Returns at most `top_n` pairs with p-value below the
    threshold, sorted by p-value, with the hedge ratio taken from an OLS of
    log A on log B (plus intercept) over the same training window.
    """
    tickers = sorted(train_log_prices.columns)
    all_pairs = list(combinations(tickers, 2))
    rows = []
    for i, (a, b) in enumerate(all_pairs):
        if verbose and i % 200 == 0:
            print(f"  cointegration tests: {i}/{len(all_pairs)}")
        y, x = train_log_prices[a], train_log_prices[b]
        _, pvalue, _ = coint(y, x)
        if pvalue < pvalue_threshold:
            beta = float(sm.OLS(y, sm.add_constant(x)).fit().params[b])
            rows.append({
                "pair": f"{a}/{b}", "ticker_a": a, "ticker_b": b,
                "pvalue": pvalue, "hedge_ratio": beta,
            })

    columns = ["pair", "ticker_a", "ticker_b", "pvalue", "hedge_ratio"]
    pairs = pd.DataFrame(rows, columns=columns)
    pairs = pairs.sort_values("pvalue").head(top_n).reset_index(drop=True)
    if verbose:
        print(f"  {len(rows)}/{len(all_pairs)} pairs below p={pvalue_threshold}; "
              f"keeping top {len(pairs)}")
    return pairs


def compute_spreads(log_prices, pairs):
    """spread = log(A) - beta * log(B), beta fixed from training.

    The OLS intercept is irrelevant here: the rolling z-score demeans the
    spread, so any constant offset cancels.
    """
    data = {
        row.pair: log_prices[row.ticker_a] - row.hedge_ratio * log_prices[row.ticker_b]
        for row in pairs.itertuples()
    }
    return pd.DataFrame(data, index=log_prices.index)


def rolling_zscore(spreads, window=60):
    """(spread - rolling mean) / rolling std, using only data through day t."""
    mean = spreads.rolling(window, min_periods=window).mean()
    std = spreads.rolling(window, min_periods=window).std()
    return (spreads - mean) / std


def generate_positions(zscores, entry_z=2.0, stop_z=4.0, max_concurrent=10):
    """Map z-scores to target spread positions in {-1, 0, +1} per pair.

    Rules (state per pair):
      * enter long spread (+1) when z < -entry_z; short spread (-1) when
        z > entry_z — but never enter when |z| already exceeds the stop level
      * exit when z touches or crosses 0
      * stop out when |z| > stop_z on the losing side; after a stop the pair
        is blocked from re-entry until z has come all the way back through 0
      * at most `max_concurrent` pairs hold positions at once; when slots are
        scarce, earlier columns win, so callers must pass columns sorted by
        priority (main sorts by training p-value)

    The rules are inherently stateful, so time runs in a Python loop; all
    per-pair work inside each step is vectorized numpy. Positions at day t use
    only z-scores up to and including day t.
    """
    z = zscores.to_numpy(dtype=float)
    n_days, n_pairs = z.shape
    pos = np.zeros((n_days, n_pairs), dtype=np.int8)
    cur = np.zeros(n_pairs, dtype=np.int8)
    blocked = np.zeros(n_pairs, dtype=np.int8)  # sign of a stopped-out position

    for t in range(n_days):
        zt = z[t]
        valid = np.isfinite(zt)

        # 1) unblock stopped pairs whose z has mean-reverted through 0
        unblock = (((blocked == 1) & valid & (zt >= 0))
                   | ((blocked == -1) & valid & (zt <= 0)))
        blocked[unblock] = 0

        # 2) exits: z has crossed 0 against the entry side
        exit_mask = (((cur == 1) & valid & (zt >= 0))
                     | ((cur == -1) & valid & (zt <= 0)))
        cur[exit_mask] = 0

        # 3) stops: spread diverged beyond stop_z on the entry side
        stop_mask = (((cur == 1) & valid & (zt < -stop_z))
                     | ((cur == -1) & valid & (zt > stop_z)))
        blocked[stop_mask] = cur[stop_mask]
        cur[stop_mask] = 0

        # 4) entries, respecting the concurrency cap (column order = priority)
        can_enter = ((cur == 0) & (blocked == 0) & valid
                     & (np.abs(zt) > entry_z) & (np.abs(zt) <= stop_z))
        free = max_concurrent - int(np.count_nonzero(cur))
        if free > 0:
            chosen = np.flatnonzero(can_enter)[:free]
            cur[chosen] = np.where(zt[chosen] < 0, 1, -1)

        pos[t] = cur

    return pd.DataFrame(pos, index=zscores.index, columns=zscores.columns)
