"""Exit timing for the v3 engine: sell at the next OPEN instead of the next close?

TMSG fills an order placed while the market is closed at the next opening price, so exiting at
the open is executable. Money from a sale at the open sits in the index until that day's close,
when new picks are bought (still one decision per day, one buy at the close).
Returns in local currency (one-day FX moves are negligible next to these moves).

Exit rules compared (entry as in HYBRID: limit-locked bought at the close of t, others at t+1):
  CLOSE   sell at the next close (current rule)
  OPEN    sell at the next open
  SMART   sell at the next open unless the stock opened at its limit, then hold to the close
          (known at the open: the opening price itself)
Decision on 2013-2022; holdout and contests reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import DATA, RESULTS
from run_jump_engine import simulate, summarize


def main():
    D = pd.read_parquet(RESULTS / "jump_engine_v3_candidates.parquet")
    dates = pd.DatetimeIndex(sorted(D.date.unique()))
    cal = pd.read_parquet(DATA / "bench_close.parquet")["SPY"].dropna().index
    cal = cal[cal >= dates[0] - pd.Timedelta(days=10)]
    cols = sorted(D.ticker.unique())
    C = pd.read_parquet(DATA / "intl_close.parquet").reindex(columns=cols)
    C = C.reindex(C.index.union(cal)).ffill(limit=3).reindex(cal)
    O = pd.read_parquet(DATA / "intl_open.parquet").reindex(columns=cols)
    O = O.reindex(O.index.union(cal)).reindex(cal)
    ri = {d: i for i, d in enumerate(cal)}
    ci = {c: i for i, c in enumerate(cols)}
    t = D.date.map(ri).values
    j = D.ticker.map(ci).values
    Cv, Ov = C.values, O.values
    n = len(cal)

    def at(M, k):
        out = np.full(len(D), np.nan)
        ok = t + k < n
        out[ok] = M[t[ok] + k, j[ok]]
        return out

    c0, c1, o1, o2 = at(Cv, 0), at(Cv, 1), at(Ov, 1), at(Ov, 2)
    lim = D.market.map({"CN10": 0.10, "TW": 0.10, "KR": 0.30}).fillna(0.20).values
    with np.errstate(divide="ignore", invalid="ignore"):
        y_open = o1 / c0 - 1                               # bought at close t, sold at open t+1
        y2_open = o2 / c1 - 1                              # bought at close t+1, sold at open t+2
        open_at_lim1 = (o1 / c0 - 1) >= (lim - 0.003)
        open_at_lim2 = (o2 / c1 - 1) >= (lim - 0.003)
    # sanity: drop obviously broken opens (missing or > 60% gaps outside limit markets)
    y_open = np.where(np.abs(y_open) < 0.6, y_open, np.nan)
    y2_open = np.where(np.abs(y2_open) < 0.6, y2_open, np.nan)

    locked = (D.at_limit == 1) & D.market.isin(["CN10", "CN20", "TW", "KR", "JP"])
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    vt = vt.reindex(vt.index.union(dates)).ffill().reindex(dates)
    vn = vt.pct_change().shift(-1).fillna(0.0)

    def variant(rule: str) -> pd.DataFrame:
        X = D.copy()
        close_now, close_lag = X.y.values, X.y2.values
        if rule == "CLOSE":
            a, b = close_now, close_lag
        elif rule == "OPEN":
            a, b = y_open, y2_open
        else:  # SMART: open exit unless it opened at the limit
            a = np.where(open_at_lim1, close_now, y_open)
            b = np.where(open_at_lim2, close_lag, y2_open)
        X["y"] = np.where(locked, a, b)
        X = X[np.isfinite(X.y)]
        return X

    rows = []
    for rule in ("CLOSE", "OPEN", "SMART"):
        S = simulate(variant(rule), "pred3", vn)
        rows.append(summarize(f"exit {rule}", S))
        S.to_parquet(RESULTS / f"exit_{rule.lower()}_daily.parquet")
    R = pd.DataFrame(rows).set_index("variant")
    R.to_csv(RESULTS / "exit_timing.csv")
    pd.set_option("display.width", 250)
    cols = ["dev_daily_active", "dev_p", "hold_daily_active", "hold_p", "win25_median", "win25_P_ge32",
            "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]
    print(R[cols].round(4).to_string())
    print("\nPre-specified choice: best development-period daily result ->", R.dev_daily_active.idxmax())


if __name__ == "__main__":
    main()
