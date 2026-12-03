"""
"Optimal" portfolios on the PSX: does Markowitz beat splitting money equally?

15 large PSX stocks, 2012-2026 (Yahoo Finance daily closes).
Every month we re-estimate on the previous 36 months only (no look-ahead) and hold:
  - 1/N: equal weight
  - Max-Sharpe (Markowitz tangency, long-only, 35% cap)
  - Min-variance (long-only, 35% cap)
  - Momentum: equal weight in the 4 stocks with the best past 11-month return (skip last month)
Then compare what each PROMISED in-sample with what it DELIVERED out of sample,
check robustness across lookbacks/caps, and test whether Max-Sharpe is just momentum in disguise.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(OUT)
sys.path[:0] = [OUT, ROOT]
from slides import Deck, ACCENT, WARN, GOOD, MUTED, FG

LOOKBACK = 36
CAP = 0.35
RF_ANNUAL = 0.10  # rough average PKR T-bill yield over the period, used for Sharpe

_csv = f"{OUT}/psx_raw.csv" if os.path.exists(f"{OUT}/psx_raw.csv") else f"{ROOT}/psx_raw.csv"
px = pd.read_csv(_csv, index_col=0, parse_dates=True)
px = px[[c for c in px.columns if px[c].notna().sum() > 3800]].ffill()
daily = px.pct_change()
# PSX price limit is ~10%/day, so larger one-day moves are unadjusted splits/bonus issues or bad ticks.
n_fixed = int((daily.abs() > 0.15).sum().sum())
daily = daily.mask(daily.abs() > 0.15, 0.0)
monthly = (1 + daily).resample("ME").prod() - 1
monthly = monthly.iloc[1:]
if monthly.index[-1].month == pd.Timestamp.today().month:
    monthly = monthly.iloc[:-1]  # drop partial current month
names = [c.replace(".KA", "") for c in monthly.columns]
rf_m = (1 + RF_ANNUAL) ** (1 / 12) - 1


def weights(mu, cov, kind):
    n = len(mu)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bnds = [(0, CAP)] * n
    w0 = np.full(n, 1 / n)
    if kind == "minvar":
        f = lambda w: w @ cov @ w
    else:
        f = lambda w: -((w @ mu - rf_m) / np.sqrt(w @ cov @ w))
    return minimize(f, w0, bounds=bnds, constraints=cons, method="SLSQP").x


rows, promised, wts = [], [], {"maxsharpe": [], "minvar": []}
for i in range(LOOKBACK, len(monthly)):
    hist = monthly.iloc[i - LOOKBACK:i]
    mu, cov = hist.mean().values, hist.cov().values
    nxt = monthly.iloc[i].values
    w_ms = weights(mu, cov, "maxsharpe")
    w_mv = weights(mu, cov, "minvar")
    w_eq = np.full(len(mu), 1 / len(mu))
    top = ((1 + monthly.iloc[i - 12:i - 1]).prod() - 1).nlargest(4).index
    w_mom = np.array([0.25 if c in top else 0.0 for c in monthly.columns])
    rows.append({"date": monthly.index[i], "Equal weight (1/N)": nxt @ w_eq,
                 "Max-Sharpe": nxt @ w_ms, "Min-variance": nxt @ w_mv, "Momentum (top 4)": nxt @ w_mom})
    sr_prom = (w_ms @ mu - rf_m) / np.sqrt(w_ms @ cov @ w_ms) * np.sqrt(12)
    promised.append(sr_prom)
    wts["maxsharpe"].append(w_ms); wts["minvar"].append(w_mv)

oos = pd.DataFrame(rows).set_index("date")


def stats(r):
    ann = (1 + r).prod() ** (12 / len(r)) - 1
    vol = r.std() * np.sqrt(12)
    sharpe = (r.mean() - rf_m) / r.std() * np.sqrt(12)
    wealth = (1 + r).cumprod()
    mdd = (wealth / wealth.cummax() - 1).min()
    return dict(cagr=ann, vol=vol, sharpe=sharpe, max_drawdown=mdd)


S = {k: stats(oos[k]) for k in oos}
W = np.array(wts["maxsharpe"])
turnover = np.abs(np.diff(W, axis=0)).sum(axis=1).mean() / 2  # one-way, per month
conc = (W.max(axis=1)).mean()
n_held = (W > 0.01).sum(axis=1).mean()
# which stock got the top weight most often
top_counts = pd.Series(np.array(names)[W.argmax(axis=1)]).value_counts()


def tstat(a, b):
    d = oos[a] - oos[b]
    return float(d.mean() / d.std() * np.sqrt(len(d)))


# robustness: does Max-Sharpe beat 1/N across lookbacks and caps?
grid = []
for lb in [12, 24, 36, 60]:
    for cap in [0.20, 0.35, 1.00]:
        CAP_ = cap
        r_ms, r_eq = [], []
        for i in range(lb, len(monthly)):
            h = monthly.iloc[i - lb:i]
            n = len(h.columns)
            w = minimize(lambda w: -((w @ h.mean().values - rf_m) / np.sqrt(w @ h.cov().values @ w)),
                         np.full(n, 1 / n), bounds=[(0, CAP_)] * n,
                         constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), method="SLSQP").x
            r_ms.append(monthly.iloc[i].values @ w); r_eq.append(monthly.iloc[i].values.mean())
        sh = lambda r: (np.mean(r) - rf_m) / np.std(r, ddof=1) * np.sqrt(12)
        grid.append(dict(lookback=lb, cap=cap, sharpe_ms=sh(r_ms), sharpe_eq=sh(r_eq)))
grid = pd.DataFrame(grid)

results = dict(
    stocks=names, start=str(oos.index[0].date()), end=str(oos.index[-1].date()), months=len(oos),
    split_fixes=n_fixed, stats=S, promised_sharpe_avg=float(np.mean(promised)),
    maxsharpe_turnover_monthly=float(turnover), maxsharpe_avg_top_weight=float(conc),
    maxsharpe_avg_stocks_held=float(n_held), top_weight_counts=top_counts.head(5).to_dict(),
    wealth_1m={k: float(1_000_000 * (1 + oos[k]).prod()) for k in oos},
    t_ms_vs_eq=tstat("Max-Sharpe", "Equal weight (1/N)"), t_ms_vs_mom=tstat("Max-Sharpe", "Momentum (top 4)"),
    corr_ms_mom=float(oos["Max-Sharpe"].corr(oos["Momentum (top 4)"])),
    robustness_wins=int((grid.sharpe_ms > grid.sharpe_eq).sum()), robustness_runs=len(grid),
)
grid.to_csv(f"{OUT}/robustness_grid.csv", index=False)
json.dump(results, open(f"{OUT}/results.json", "w"), indent=2, default=float)
oos.to_csv(f"{OUT}/out_of_sample_monthly_returns.csv")
if "--no-deck" in sys.argv:
    print(json.dumps(results, indent=1, default=float)); raise SystemExit

# ---------------- carousel ----------------
R = results
eq, ms, mv, mo = (S[k] for k in ["Equal weight (1/N)", "Max-Sharpe", "Min-variance", "Momentum (top 4)"])
COLS = {"Equal weight (1/N)": GOOD, "Max-Sharpe": WARN, "Min-variance": ACCENT, "Momentum (top 4)": "#C084FC"}
deck = Deck(f"{OUT}/carousel.pdf")
deck.text("Portfolio theory on the PSX",
          "I tested the 'optimal' portfolio on 12 years of PSX data. It won. That's the problem.",
          f"Sharpe ratio Markowitz promised, on average, each time it rebalanced.\n\n"
          f"It delivered {ms['sharpe']:.2f}. It still beat splitting money equally. "
          "And a four-line momentum rule matched it, statistically.",
          big=f"{R['promised_sharpe_avg']:.2f}", big_color=WARN)
deck.text("The setup",
          f"{len(names)} PSX blue chips. {R['start'][:4]}–{R['end'][:4]}. No hindsight.",
          "Every month, use only the past 36 months to build:\n\n"
          "• Equal weight (1/N): no maths at all\n"
          "• Max-Sharpe: the textbook 'optimal' portfolio\n"
          "• Min-variance: ignore returns, minimise risk\n"
          "• Momentum: hold last year's 4 best performers\n\n"
          f"Long-only, max {CAP:.0%} per stock. Hold one month, repeat. {R['months']} months tested.")


def wealth_plot(ax):
    for k in oos.columns:
        w = 1_000_000 * (1 + oos[k]).cumprod()
        ax.plot(w.index, w / 1e6, color=COLS[k], lw=3, label=k)
    ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.set_ylabel("PKR millions, log scale (from 1M)"); ax.legend(frameon=False, labelcolor=FG, loc="upper left")


deck.chart("Result 1", "PKR 1 million, out of sample", wealth_plot,
           f"Max-Sharpe: PKR {R['wealth_1m']['Max-Sharpe']/1e6:.1f}M. Momentum: {R['wealth_1m']['Momentum (top 4)']/1e6:.1f}M. "
           f"Min-variance: {R['wealth_1m']['Min-variance']/1e6:.1f}M. Equal weight: {R['wealth_1m']['Equal weight (1/N)']/1e6:.1f}M. "
           "Price returns only, before dividends, costs and tax.")


def stat_table(ax):
    ax.axis("off")
    cols = [("1/N", eq, GOOD), ("Max-Sh.", ms, WARN), ("Min-var", mv, ACCENT), ("Mom.", mo, "#C084FC")]
    rows_ = [("CAGR", "cagr", "{:.0%}"), ("Volatility", "vol", "{:.0%}"),
             ("Sharpe", "sharpe", "{:.2f}"), ("Worst drop", "max_drawdown", "{:.0%}")]
    for j, (c, _, col) in enumerate(cols):
        ax.text(0.36 + j * 0.18, 0.92, c, ha="center", fontsize=18, weight="bold", color=col)
    for i, (lab, key, fmt) in enumerate(rows_):
        y = 0.75 - i * 0.18
        ax.text(0.0, y, lab, fontsize=20, color=FG, va="center")
        for j, (_, st, _) in enumerate(cols):
            ax.text(0.36 + j * 0.18, y, fmt.format(st[key]), ha="center", fontsize=22, va="center", color=FG)


deck.chart("Scorecard", "Return, risk, and the drop you'd have to sit through", stat_table,
           f"Sharpe uses a {RF_ANNUAL:.0%} risk-free rate (rough T-bill average). Min-variance had the "
           f"shallowest drawdown ({mv['max_drawdown']:.0%}) without forecasting a single return.")
deck.text("Twist 1: the promise",
          "It delivered less than half of what it promised.",
          f"Promised Sharpe: {R['promised_sharpe_avg']:.2f}. Delivered: {ms['sharpe']:.2f}.\n\n"
          "Markowitz needs expected returns. With 36 months of data, the error on a stock's average return "
          "is about as big as the average itself. The optimiser treats that noise as signal, so its "
          "in-sample Sharpe is always flattering.\n\nIn-sample Sharpe ratios are marketing.")
deck.text("Twist 2: is the win real?",
          "It beat 1/N in every setting I tried. That still isn't proof.",
          f"Lookbacks of 12–60 months, caps of 20–100%: Max-Sharpe beat equal weight in "
          f"{R['robustness_wins']} of {R['robustness_runs']} runs.\n\n"
          f"But the gap over 1/N has a t-stat of {R['t_ms_vs_eq']:.1f}. Twelve years of monthly data "
          "can't separate it from luck at conventional levels.\n\n"
          "Famous result: DeMiguel et al. (2009) found none of 14 models reliably beat 1/N in US data.")
deck.text("Twist 3: what is it really betting on?",
          "The 'optimiser' is mostly a momentum strategy in disguise.",
          f"Its monthly returns have a correlation of {R['corr_ms_mom']:.2f} with 'hold last year's top 4'. "
          f"The difference between the two has a t-stat of {R['t_ms_vs_mom']:.1f}: statistically nothing.\n\n"
          f"Why: it ranks stocks by recent average return, then concentrates. On average it held "
          f"{R['maxsharpe_avg_stocks_held']:.1f} stocks, with the biggest at {R['maxsharpe_avg_top_weight']:.0%}.\n\n"
          "If a simple rule explains your model, the model isn't adding much.")
deck.text("Takeaways",
          "Before trusting any optimiser, ask:",
          "1. What did it promise in-sample vs deliver out of sample?\n\n"
          "2. Does the result survive different settings, and is it statistically distinguishable from a naive baseline?\n\n"
          "3. Which simple rule explains most of what it does?\n\n"
          "That applies to credit scoring, demand forecasting and pricing models as much as to portfolios.")
deck.text("Caveats",
          "What this does and doesn't show.",
          f"Yahoo Finance prices, not total return; {R['split_fixes']} one-day jumps beyond PSX's price limit "
          "were treated as unadjusted splits and removed. 15 large caps that exist today, so survivorship bias "
          "flatters every strategy. No costs or CGT.\n\nNot investment advice. Code, data and the robustness grid in the comments.")
deck.save(png_dir=f"{OUT}/png")
print(json.dumps(results, indent=1, default=float))
