"""Execution-timing robustness for the jump engine.

The base backtest buys at the close of the signal day. In TMSG an order fills at the next tick,
and the Terminal shows prices with a ~20-minute delay, so buying exactly at the close is only
realistic for stocks locked at their daily limit (the price is pinned there).
  LAG1:    every position is bought one day later (close t+1 -> close t+2). Very conservative.
  HYBRID:  stocks locked at a daily limit (China, Taiwan, Korea) bought at the close of t;
           all other stocks one day later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import DATA, RESULTS
from engine import load_panel
from run_jump_engine import contest_results, simulate, summarize


def main():
    D = pd.read_parquet(RESULTS / "jump_engine_candidates.parquet")
    p = load_panel("global")
    col = {t: i for i, t in enumerate(p.tickers)}
    row = {d: i for i, d in enumerate(p.dates)}
    ti = D.date.map(row).values
    ji = D.ticker.map(col).values
    r = p.r
    ok = ti + 2 < len(p.dates)
    y2 = np.full(len(D), np.nan, dtype=np.float32)
    y2[ok] = r[ti[ok] + 2, ji[ok]]
    D["y2"] = y2
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vt_next = vt.pct_change().shift(-1).fillna(0.0)
    vt_next2 = vt.pct_change().shift(-2).fillna(0.0)

    out = []
    base = simulate(D, "pred", vt_next)
    out.append(summarize("BASE (buy at signal close)", base))
    L = D.copy()
    L["y"] = L["y2"]
    out.append(summarize("LAG1 (everything bought 1 day later)", simulate(L, "pred", vt_next2)))
    H = D.copy()
    locked = (H.at_limit == 1) & H.market.isin(["CN10", "CN20", "TW", "KR"])
    H["y"] = np.where(locked, H["y"], H["y2"])
    out.append(summarize("HYBRID (limit-locked at close, others 1 day later)", simulate(H, "pred", vt_next)))
    R = pd.DataFrame(out).set_index("variant")
    R.to_csv(RESULTS / "jump_engine_timing.csv")
    pd.set_option("display.width", 250)
    cols = ["daily_active_mean", "p_NW", "hold_daily_active", "hold_p", "win25_median", "win25_beat_index",
            "win25_P_ge32", "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]
    print(R[cols].round(4).to_string())
    print("\nShare of engine picks that were limit-locked:",
          round(float(locked[D.pred > 0.006].mean()), 3))


if __name__ == "__main__":
    main()
