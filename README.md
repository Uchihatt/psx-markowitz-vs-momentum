# Markowitz on the PSX: optimal, or momentum in disguise?

Out-of-sample backtest of four long-only portfolios on 15 large PSX stocks (Feb 2015 – Nov 2026), rebalanced monthly using only the previous 36 months:
equal weight (1/N), Max-Sharpe (Markowitz tangency, 35% cap), min-variance, and a simple 11-month momentum rule (top 4).

| | 1/N | Max-Sharpe | Min-var | Momentum |
|---|---|---|---|---|
| CAGR | 18% | 25% | 21% | 23% |
| Sharpe (rf 10%) | 0.42 | 0.63 | 0.57 | 0.57 |
| Worst drawdown | -42% | -40% | -29% | -34% |

**Findings**
- Max-Sharpe promised an average in-sample Sharpe of 1.45 and delivered 0.63.
- It beat 1/N in 12/12 lookback × cap settings (`robustness_grid.csv`), but the monthly edge has t ≈ 1.3.
- Its monthly returns have a correlation of 0.82 with the momentum rule, and the gap between them has t ≈ 0.3.

**Run:** `pip install numpy pandas scipy matplotlib yfinance`, then `python psx_portfolio.py`. Prices are in `psx_raw.csv` (Yahoo Finance daily closes, `.KA` tickers).

**Caveats:** price returns, not total return. One-day moves beyond 15% (PSX limit ≈ 10%) are treated as unadjusted splits and zeroed (15 cases). Survivorship bias. No costs or capital-gains tax. Not investment advice.

Carousel: `carousel.pdf`.
