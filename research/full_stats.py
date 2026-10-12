"""Full performance statistics for the Jump Engine (leak-free, walk-forward, 2013 -> Oct 2026).

Strategies:
  SEQUENTIAL   the followable rule: markets in closing order, buy when score >= threshold, 5 slots
  BEST5        best 5 scores across all markets each day (needs foresight of later markets)
Daily series are portfolio returns (index-tracking cash included, 0.3% cost per trade side).
Trade-level stats are recomputed for each pick (realised return buy -> next open, minus 0.6%).
Outputs: results/full_stats.csv, results/full_stats_yearly.csv, results/full_stats_trades.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import RESULTS
from sequential_rule import CLOSE_ORDER

CONTESTS = {2023: "2023-10-16", 2024: "2024-10-14", 2025: "2025-10-13"}


def drawdown(eq: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp, int]:
    peak = eq.cummax()
    dd = eq / peak - 1
    trough = dd.idxmin()
    start = eq.loc[:trough].idxmax()
    after = eq.loc[trough:]
    rec = after[after >= eq.loc[start]]
    end = rec.index[0] if len(rec) else None
    days = len(eq.loc[start:end]) if end is not None else len(eq.loc[start:])
    return float(dd.min()), start, end, days


def series_stats(S: pd.DataFrame) -> dict:
    r, b = S.port, S.bench
    a = r - b
    eq = (1 + r).cumprod()
    rel = (1 + r).cumprod() / (1 + b).cumprod()
    yrs = len(r) / 252
    mdd, s, e, d = drawdown(eq)
    rmdd, rs, re, rd = drawdown(rel)
    neg = r[r < 0]
    w25 = []
    gp, gi = (1 + r).values, (1 + b).values
    for i in range(0, len(r) - 25, 5):
        w25.append(np.prod(gp[i:i + 25]) - np.prod(gi[i:i + 25]))
    w25 = np.array(w25)
    return {
        "days": len(r), "avg_positions": S.n.mean(), "days_invested_%": 100 * (S.n > 0).mean(),
        "mean_daily_%": 100 * r.mean(), "median_daily_%": 100 * r.median(),
        "mean_daily_vs_index_%": 100 * a.mean(),
        "daily_win_rate_%": 100 * (r > 0).mean(), "daily_beat_index_%": 100 * (a > 0).mean(),
        "best_day_%": 100 * r.max(), "worst_day_%": 100 * r.min(),
        "daily_vol_%": 100 * r.std(), "annual_vol_%": 100 * r.std() * np.sqrt(252),
        "sharpe": r.mean() / r.std() * np.sqrt(252), "sortino": r.mean() / neg.std() * np.sqrt(252),
        "max_drawdown_%": 100 * mdd, "mdd_peak": s.date(), "mdd_recovered": e.date() if e is not None else "not yet",
        "mdd_length_days": d,
        "max_drawdown_vs_index_%": 100 * rmdd, "rel_mdd_peak": rs.date(),
        "rel_mdd_recovered": re.date() if re is not None else "not yet", "rel_mdd_length_days": rd,
        "calmar_like (mean daily / |MDD|)": r.mean() / abs(mdd),
        "5wk_median_vs_index_%": 100 * np.median(w25), "5wk_worst_vs_index_%": 100 * w25.min(),
        "5wk_best_vs_index_%": 100 * w25.max(), "5wk_beat_index_%": 100 * (w25 > 0).mean(),
        "5wk_P(>=+32%)_%": 100 * (w25 >= 0.32).mean(), "5wk_P(>=+100%)_%": 100 * (w25 >= 1).mean(),
        "5wk_P(<=-20%)_%": 100 * (w25 <= -0.2).mean(),
        "losing_days_in_a_row_max": int(max_run(r.values < 0)),
    }


def max_run(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def sequential_trades() -> pd.DataFrame:
    D = pd.read_parquet(RESULTS / "jump_engine_v7_candidates.parquet")
    X = D[D.y_exec.notna() & D.m.notna()].copy()
    fifth = X.groupby("date").m.apply(lambda s: s.nlargest(5).iloc[-1] if len(s) >= 5 else s.min())
    thr = fifth.rolling(250, min_periods=120).quantile(0.5).shift(1)
    X["thr"] = X.date.map(thr)
    X["order"] = X.market.map(CLOSE_ORDER)
    X = X[(X.m >= np.maximum(X.thr, 0.006)) & (X.date >= "2013-01-01")]
    X = X.sort_values(["date", "order", "m"], ascending=[True, True, False]).groupby("date").head(5)
    X["net"] = X.y_exec - 0.006
    return X


def trade_stats(T: pd.DataFrame) -> dict:
    n = T.net
    wins, losses = n[n > 0], n[n <= 0]
    return {"trades": len(T), "trades_per_year": len(T) / (T.date.nunique() / 252 * (T.date.nunique() and 1)),
            "trade_win_rate_%": 100 * (n > 0).mean(), "avg_trade_%": 100 * n.mean(), "median_trade_%": 100 * n.median(),
            "avg_win_%": 100 * wins.mean(), "avg_loss_%": 100 * losses.mean(),
            "payoff_ratio": wins.mean() / abs(losses.mean()), "profit_factor": wins.sum() / abs(losses.sum()),
            "best_trade_%": 100 * n.max(), "worst_trade_%": 100 * n.min(),
            "share_limit_locked_%": 100 * T.locked.mean()}


def main():
    seq = pd.read_parquet(RESULTS / "jump_engine_sequential_q50_daily.parquet")
    best = pd.read_parquet(RESULTS / "jump_engine_v7_best_daily.parquet")
    T = sequential_trades()
    T.to_csv(RESULTS / "full_stats_trades.csv", index=False)
    rows = {}
    for name, S in (("SEQUENTIAL (followable)", seq), ("BEST5 (needs foresight)", best)):
        for period, s in (("2013-2026", S), ("2013-2022 dev", S[S.index.year <= 2022]), ("2023-2026 holdout", S[S.index.year >= 2023])):
            rows[(name, period)] = series_stats(s)
    for period, t in (("2013-2026", T), ("2013-2022 dev", T[T.date.dt.year <= 2022]), ("2023-2026 holdout", T[T.date.dt.year >= 2023])):
        rows[("SEQUENTIAL (followable)", period)].update(trade_stats(t))
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / "full_stats.csv")

    yr = []
    for y, s in seq.groupby(seq.index.year):
        t = T[T.date.dt.year == y]
        eq = (1 + s.port).cumprod()
        yr.append({"year": y, "days": len(s), "trades": len(t), "trade_win_%": 100 * (t.net > 0).mean(),
                   "daily_win_%": 100 * (s.port > 0).mean(), "mean_daily_vs_index_%": 100 * (s.port - s.bench).mean(),
                   "max_dd_%": 100 * drawdown(eq)[0], "worst_day_%": 100 * s.port.min(), "best_day_%": 100 * s.port.max()})
    Y = pd.DataFrame(yr).set_index("year")
    Y.to_csv(RESULTS / "full_stats_yearly.csv")

    cw = []
    for y, a in CONTESTS.items():
        s = seq.loc[a:].iloc[:25]
        t = T[(T.date >= s.index[0]) & (T.date <= s.index[-1])]
        eq = (1 + s.port).cumprod()
        cw.append({"contest": y, "start": a, "end": str(s.index[-1].date()),
                   "portfolio_%": 100 * (eq.iloc[-1] - 1), "index_%": 100 * ((1 + s.bench).prod() - 1),
                   "vs_index_%": 100 * (eq.iloc[-1] - (1 + s.bench).prod()), "trades": len(t),
                   "trade_win_%": 100 * (t.net > 0).mean(), "max_dd_in_window_%": 100 * drawdown(eq)[0],
                   "worst_day_%": 100 * s.port.min()})
    C = pd.DataFrame(cw).set_index("contest")
    C.to_csv(RESULTS / "full_stats_contests.csv")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(R.to_string())
    print("\nYEAR BY YEAR (SEQUENTIAL):\n", Y.round(2).to_string())
    print("\nCONTEST WINDOWS (SEQUENTIAL):\n", C.round(2).to_string())
    print("\nMARKETS TRADED (SEQUENTIAL):\n", T.groupby("market").net.agg(trades="size", win_rate=lambda x: 100 * (x > 0).mean(),
                                                                       avg_pct=lambda x: 100 * x.mean()).round(2).sort_values("trades", ascending=False).to_string())


if __name__ == "__main__":
    main()
