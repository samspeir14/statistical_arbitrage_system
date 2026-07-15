# ETF Pairs-Trading Backtest

A walk-forward Engle-Granger pairs-trading backtest on ~50 liquid US ETFs
(sector SPDRs, country funds, bonds, commodities), with explicit no-lookahead
discipline, 10 bps/side transaction costs, and a plain-language out-of-sample
verdict.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest                # verifies the no-lookahead contract, among other things
python main.py        # downloads data, runs the backtest, prints the verdict
```

Outputs land in `results/`: per-pair and portfolio metric CSVs (train and test
separately), daily portfolio returns, `equity_curve.png` (train/test shaded),
and a printed verdict. Prices are cached in `data/prices.csv`; delete it to
force a re-download.

## Methodology

**Data** — daily adjusted closes via yfinance from 2015-01-01 (the sample
starts in 2015 rather than a literal trailing 10 years so it covers the
specified 2015–2021 training window). Tickers must have near-complete history
over the whole sample; the exact missing-data policy is documented in
`data.py`, and dropped tickers (e.g. XLC, inception 2018) are reported at
runtime.

**Signal** — Engle-Granger cointegration tests on every ticker pair using log
prices from the **training window only** (2015-01-01 .. 2021-12-31). Pairs
with p < 0.05 are ranked by p-value and the top 20 form the tradeable book.
Each pair's hedge ratio is the OLS beta of log A on log B over the same
training window, frozen thereafter. The spread `log A − β·log B` is scored
with a rolling 60-day z-score (backward-looking, so it runs over the full
sample without refitting).

**Trading rules** — enter long (short) the spread when z < −2 (z > +2); exit
when z crosses 0; stop out when |z| exceeds 4, after which the pair may not
re-enter until z has come back through 0. At most 10 pairs hold positions at
once; when slots are scarce, lower training p-value wins.

**Backtest** — signals computed on day t fill at the close of day t+1, so a
signal first affects P&L on day t+2. Costs are 10 bps per side, charged on
fill days against the notional actually traded in each leg. Train
2015–2021, test 2022–present; pair selection and hedge ratios are never
refit on test data, and no parameter anywhere was tuned against the test set.

## Design decisions (fixed up front, not optimized)

* **Log prices** for cointegration, hedge ratios and spreads — leg weights and
  spread moves then map cleanly onto portfolio returns.
* **Pair capital**: gross exposure 1 per active pair — weight `1/(1+|β|)` on
  leg A against `−β/(1+|β|)` on leg B. Open positions keep constant weights;
  costs accrue on entries/exits/flips (maintenance rebalancing is second-order
  and ignored).
* **Fixed slots**: each pair gets 1/10 of portfolio capital while active; idle
  slots sit in cash at 0%. This caps gross exposure at 1× and avoids
  cross-pair rebalancing churn whenever the active count changes.
* **Top-20 book / 60-day window / 2·0·4 z-levels**: taken from the brief or
  set once by convention. None were searched over, and nothing was fitted to
  the test period.
* The stateful entry/exit/stop logic runs as one pass over time with
  vectorized numpy per step; all return, cost and portfolio math is fully
  vectorized pandas.

## Known limitations (they bias results UP)

* **Multiple testing**: ~1,200+ cointegration tests at p < 0.05 imply dozens
  of false positives by chance; selected pairs are partly luck. The verdict
  says so.
* **Survivorship**: the universe is ETFs that are liquid *today*.
* **Costs**: 10 bps/side covers commissions+spread for liquid ETFs, but borrow
  fees on short legs and stress-day slippage are not modeled.
* Pairs share tickers, so the book is more correlated than 10 independent
  bets; ETF closes are the only marks (no intraday fills).

## Tests

`tests/test_no_lookahead.py` pins the no-lookahead contract:

* **Truncation invariance** — positions and returns computed with the future
  removed match the full-sample run exactly on the common dates.
* **Timing** — a signal at day t provably fills (and pays costs) at t+1 and
  first earns P&L at t+2.
* **Perturbation** — changing the last price cannot alter any earlier result.
* Plus state-machine cases: stop-then-block behavior, no entry beyond the stop
  level, the max-concurrency priority rationing, and exact 10 bps cost math.
