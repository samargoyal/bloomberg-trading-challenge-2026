"""Implementable version of the v7 engine: markets close one after another (IST), so stocks are
bought in close order whenever their score clears a threshold, until 5 slots are filled.
Threshold for day t = median of the daily 5th-best score over the previous 250 trading days
(walk-forward, no look-ahead). Compared with the 'best 5 across all markets' backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import DATA, RESULTS
from run_jump_engine import COST, contest_results, summarize, windows

CLOSE_ORDER = {"TW": 1, "KR": 2, "JP": 3, "CN10": 4, "CN20": 4, "IN_OTHER_ASIA": 5, "HK": 6, "IN": 7,
               "SA": 8, "OTHER": 9, "EU": 10}


def main(q: float = 0.5, tag: str = "q50"):
    D = pd.read_parquet(RESULTS / "jump_engine_v7_candidates.parquet")
    X = D[D.y_exec.notna() & D.m.notna()].copy()
    X["y"] = X.y_exec
    fifth = X.groupby("date").m.apply(lambda s: s.nlargest(5).iloc[-1] if len(s) >= 5 else s.min())
    thr = fifth.rolling(250, min_periods=120).quantile(q).shift(1)
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(X.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vn = vt.pct_change().shift(-1).fillna(0.0)
    X["order"] = X.market.map(CLOSE_ORDER)
    X = X.sort_values(["date", "order", "m"], ascending=[True, True, False])
    out, prev = [], set()
    grp = {d: g for d, g in X.groupby("date")}
    for d in days[days >= "2013-01-01"][:-1]:
        g = grp.get(d)
        T = thr.get(d, np.nan)
        names, rets = [], []
        if g is not None and np.isfinite(T):
            for tk, sc, y in zip(g.ticker, g.m, g.y):
                if sc >= max(T, 0.006) and len(names) < 5:
                    names.append(tk)
                    rets.append(y)
        n = len(names)
        port = 0.2 * n * (np.mean(rets) if n else 0) + (1 - 0.2 * n) * vn.get(d, 0) - COST * 0.2 * len(set(names) ^ prev)
        out.append({"date": d, "n": n, "port": port, "bench": vn.get(d, 0), "active": port - vn.get(d, 0)})
        prev = set(names)
    S = pd.DataFrame(out).set_index("date")
    S.to_parquet(RESULTS / f"jump_engine_sequential_{tag}_daily.parquet")
    R = pd.DataFrame([summarize(f"SEQUENTIAL {tag}", S)]).set_index("variant")
    best = pd.read_parquet(RESULTS / "jump_engine_v7_best_daily.parquet")
    R = pd.concat([pd.DataFrame([summarize("v7 best-5-across-markets", best)]).set_index("variant"), R])
    pd.set_option("display.width", 250)
    print(R[["avg_holdings", "dev_daily_active", "dev_p", "hold_daily_active", "hold_p", "win25_median",
             "win25_P_ge32", "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]].round(4).to_string())
    print("threshold now:", round(float(thr.dropna().iloc[-1]), 4))
    R.to_csv(RESULTS / f"jump_engine_sequential_{tag}.csv")


if __name__ == "__main__":
    import sys
    q = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    main(q, f"q{int(round(q * 100)):02d}")
