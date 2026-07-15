"""Run the full pairs-trading backtest end to end.

Usage:  python main.py
Outputs: printed per-pair/portfolio metrics, results/*.csv,
         results/equity_curve.png, and a plain-language verdict.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from backtest import run_backtest
from data import UNIVERSE, clean_prices, download_prices
from metrics import sharpe_ratio, summarize
from signals import (compute_spreads, find_cointegrated_pairs,
                     generate_positions, rolling_zscore)

# --- configuration (fixed up front; nothing below was tuned on test data) ---
DATA_START = "2015-01-01"   # covers the 2015-2021 training window
TRAIN_END = "2021-12-31"
TEST_START = "2022-01-01"

PVALUE_THRESHOLD = 0.05
TOP_N_PAIRS = 20            # tradeable book: best training p-values
Z_WINDOW = 60
ENTRY_Z = 2.0
STOP_Z = 4.0                # exit when z crosses 0
COST_BPS = 10.0             # per side, per trade
MAX_CONCURRENT = 10

RESULTS_DIR = "results"
VERDICT_SHARPE_BAR = 0.5


def pair_table(results, pairs, start, end):
    """Per-pair metrics over [start, end], per unit of pair capital."""
    rows = {}
    for name in pairs["pair"]:
        rows[name] = summarize(
            results["pair_net"].loc[start:end, name],
            results["pair_turnover"].loc[start:end, name],
            int(results["entries"].loc[start:end, name].sum()),
        )
    table = pd.DataFrame(rows).T
    meta = pairs.set_index("pair")
    table.insert(0, "pvalue", meta["pvalue"])
    table.insert(1, "hedge_ratio", meta["hedge_ratio"])
    return table


def portfolio_table(results, start, end):
    """Gross vs net portfolio metrics over [start, end]."""
    port = results["portfolio"].loc[start:end]
    n_trades = int(results["entries"].loc[start:end].to_numpy().sum())
    return pd.DataFrame({
        "gross": summarize(port["gross"], port["turnover"], n_trades),
        "net": summarize(port["net"], port["turnover"], n_trades),
    }).T


def plot_equity(portfolio, test_start, out_path, train_sharpe, test_sharpe):
    """Equity curve with train/test regions shaded separately.

    Colors come from the skill's validated reference palette; the sub-3:1
    gross line gets direct end labels (in ink tones) as its relief.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtransforms

    SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
    GRID, BASELINE = "#e1e0d9", "#c3c2b7"
    NET_BLUE, GROSS_BLUE = "#2a78d6", "#86b6ef"
    TRAIN_WASH, TEST_WASH = "#f0efec", "#cde2fb"

    net_eq = (1.0 + portfolio["net"]).cumprod()
    gross_eq = (1.0 + portfolio["gross"]).cumprod()
    idx = net_eq.index
    split = pd.Timestamp(test_start)

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    fig.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.axvspan(idx[0], split, color=TRAIN_WASH, alpha=0.55, zorder=0)
    ax.axvspan(split, idx[-1], color=TEST_WASH, alpha=0.30, zorder=0)
    ax.axvline(split, color=BASELINE, lw=1.0, zorder=1)

    ax.plot(idx, gross_eq, color=GROSS_BLUE, lw=1.4, ls=(0, (4, 2)),
            label="Gross (before costs)", zorder=2)
    ax.plot(idx, net_eq, color=NET_BLUE, lw=1.9,
            label=f"Net (after {COST_BPS:.0f} bps/side)", zorder=3)

    for series, tag in ((net_eq, "net"), (gross_eq, "gross")):
        ax.annotate(f"{tag} {series.iloc[-1]:.2f}",
                    xy=(idx[-1], series.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK_2,
                    fontsize=9, va="center")

    region_y = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    mid_train = idx[0] + (split - idx[0]) / 2
    mid_test = split + (idx[-1] - split) / 2
    ax.text(mid_train, 0.965, f"Train (in-sample) · net Sharpe {train_sharpe:.2f}",
            transform=region_y, ha="center", va="top", color=INK_2, fontsize=9.5)
    ax.text(mid_test, 0.965, f"Test (out-of-sample) · net Sharpe {test_sharpe:.2f}",
            transform=region_y, ha="center", va="top", color=INK_2, fontsize=9.5)

    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=MUTED, labelsize=9)
    ax.set_ylabel("Growth of $1", color=INK_2, fontsize=10)
    ax.margins(x=0.015)
    lo = min(net_eq.min(), gross_eq.min())
    hi = max(net_eq.max(), gross_eq.max())
    ax.set_ylim(lo - 0.04 * (hi - lo + 1e-9), hi + 0.12 * (hi - lo + 1e-9))

    ax.set_title("Pairs-trading portfolio — equity curve",
                 loc="left", color=INK, fontsize=13, pad=24)
    ax.text(0, 1.045,
            f"Top {TOP_N_PAIRS} Engle-Granger pairs · entry |z|>{ENTRY_Z:.0f}, "
            f"exit z=0, stop |z|>{STOP_Z:.0f} · max {MAX_CONCURRENT} concurrent · "
            "t+1-close execution",
            transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK_2)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved equity curve to {out_path}")


def print_verdict(train_net_sharpe, test_net_sharpe, test_gross_sharpe,
                  n_tests_run, n_selected, test_index):
    line = "=" * 72
    print(f"\n{line}\nVERDICT — does the edge survive costs out-of-sample?\n{line}")
    print(f"Test window: {test_index[0].date()} .. {test_index[-1].date()}")
    print(f"Portfolio Sharpe — train net: {train_net_sharpe:.2f} | "
          f"test gross: {test_gross_sharpe:.2f} | test net: {test_net_sharpe:.2f}")
    if np.isnan(test_net_sharpe):
        print("\nNo (or too little) out-of-sample trading — no verdict possible, "
              "which itself means the strategy is not deployable as specified.")
    elif test_net_sharpe >= VERDICT_SHARPE_BAR:
        print(f"\nThe edge SURVIVES costs out-of-sample by the pre-registered bar: "
              f"test net Sharpe {test_net_sharpe:.2f} >= {VERDICT_SHARPE_BAR}.")
        print("Treat this as encouraging, not conclusive — see the caveats below.")
    else:
        print(f"\nThe edge does NOT survive out-of-sample: test net Sharpe "
              f"{test_net_sharpe:.2f} < {VERDICT_SHARPE_BAR}. Plainly: as specified, "
              "this strategy is not tradeable on the walk-forward evidence.")
    if not np.isnan(test_net_sharpe) and not np.isnan(test_gross_sharpe):
        print(f"Cost drag in test: gross {test_gross_sharpe:.2f} -> net "
              f"{test_net_sharpe:.2f} Sharpe at {COST_BPS:.0f} bps/side.")
    print("\nCaveats that bias this result UP:")
    print(f"  * multiple testing: {n_tests_run} pair tests at p<{PVALUE_THRESHOLD} "
          f"imply ~{n_tests_run * PVALUE_THRESHOLD:.0f} false positives by chance; "
          f"the {n_selected} selected pairs are partly luck")
    print("  * survivorship: the universe is ETFs that are liquid TODAY")
    print("  * costs exclude borrow fees on short legs and any slippage beyond "
          f"{COST_BPS:.0f} bps")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v: .3f}")

    prices = download_prices(UNIVERSE, DATA_START)
    prices, report = clean_prices(prices, DATA_START)
    if report["dropped"]:
        print("Dropped tickers (insufficient history / too many gaps):")
        for ticker, why in report["dropped"].items():
            print(f"  {ticker}: {why}")
    print(f"Clean universe: {prices.shape[1]} tickers, "
          f"{prices.index[0].date()} .. {prices.index[-1].date()} "
          f"({len(prices)} days; {report['rows_dropped']} incomplete rows dropped)")

    log_px = np.log(prices)
    train_log = log_px.loc[:TRAIN_END]
    n_tickers = train_log.shape[1]
    n_tests = n_tickers * (n_tickers - 1) // 2
    print(f"\nEngle-Granger screen on TRAIN ONLY "
          f"({train_log.index[0].date()} .. {train_log.index[-1].date()}):")
    pairs = find_cointegrated_pairs(train_log, PVALUE_THRESHOLD, TOP_N_PAIRS)
    if pairs.empty:
        print("No cointegrated pairs below the p-value threshold; nothing to trade.")
        return
    pairs.to_csv(os.path.join(RESULTS_DIR, "selected_pairs.csv"), index=False)
    print("\nSelected pairs (train p-values, train hedge ratios):")
    print(pairs.to_string(index=False))

    spreads = compute_spreads(log_px, pairs)
    zscores = rolling_zscore(spreads, Z_WINDOW)
    positions = generate_positions(zscores, ENTRY_Z, STOP_Z, MAX_CONCURRENT)
    results = run_backtest(prices, pairs, positions, COST_BPS, MAX_CONCURRENT)

    first_day, last_day = prices.index[0], prices.index[-1]
    train_pairs_tbl = pair_table(results, pairs, first_day, TRAIN_END)
    test_pairs_tbl = pair_table(results, pairs, TEST_START, last_day)
    train_port_tbl = portfolio_table(results, first_day, TRAIN_END)
    test_port_tbl = portfolio_table(results, TEST_START, last_day)

    print("\nPer-pair metrics — TRAIN (per unit of pair capital):")
    print(train_pairs_tbl.to_string())
    print("\nPer-pair metrics — TEST (per unit of pair capital):")
    print(test_pairs_tbl.to_string())
    print("\nPortfolio — TRAIN:")
    print(train_port_tbl.to_string())
    print("\nPortfolio — TEST:")
    print(test_port_tbl.to_string())

    train_pairs_tbl.to_csv(os.path.join(RESULTS_DIR, "pair_metrics_train.csv"))
    test_pairs_tbl.to_csv(os.path.join(RESULTS_DIR, "pair_metrics_test.csv"))
    train_port_tbl.to_csv(os.path.join(RESULTS_DIR, "portfolio_metrics_train.csv"))
    test_port_tbl.to_csv(os.path.join(RESULTS_DIR, "portfolio_metrics_test.csv"))
    results["portfolio"].to_csv(os.path.join(RESULTS_DIR, "portfolio_daily.csv"))

    port = results["portfolio"]
    train_net_sharpe = sharpe_ratio(port.loc[:TRAIN_END, "net"])
    test_net_sharpe = sharpe_ratio(port.loc[TEST_START:, "net"])
    test_gross_sharpe = sharpe_ratio(port.loc[TEST_START:, "gross"])

    plot_equity(port, TEST_START, os.path.join(RESULTS_DIR, "equity_curve.png"),
                train_net_sharpe, test_net_sharpe)
    print_verdict(train_net_sharpe, test_net_sharpe, test_gross_sharpe,
                  n_tests, len(pairs), port.loc[TEST_START:].index)


if __name__ == "__main__":
    main()
