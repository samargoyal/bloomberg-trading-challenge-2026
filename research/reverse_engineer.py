"""Reverse-engineer what past winners must have held.

For a contest window: every WLS stock's USD return, biggest run-up, and the perfect-hindsight
upper bounds under the rules (5+ names, max 20% each, long only, no leverage):
  B1  buy-and-hold the 5 best stocks of the window, 20% each
  B2  re-pick the 5 best stocks of each week, 20% each, compounding (20% of current value)
  B3  re-pick the single best stock each day at 20% with the other 80% in the index (sanity bound)
Prices: Yahoo closes, split-adjusted, converted to USD. No liquidity filter.

Usage: python research/reverse_engineer.py 2025-10-13 2025-11-14
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from data import DATA, load_wls


def usd_prices(start: str, end: str) -> pd.DataFrame:
    lo = pd.Timestamp(start) - pd.Timedelta(days=10)
    us = pd.read_parquet(DATA / "us_close.parquet").loc[lo:end]
    it = pd.read_parquet(DATA / "intl_close.parquet").loc[lo:end]
    fx = pd.read_parquet(DATA / "fx.parquet").loc[lo - pd.Timedelta(days=10):end]
    wls = load_wls()
    ccy = dict(zip(wls.yahoo, wls.ccy))
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    for a, y in alt.items():
        ccy[a] = ccy.get(y)
    cal = us.index.union(it.index)
    fxa = fx.reindex(fx.index.union(cal)).ffill().reindex(cal)
    it = it.reindex(cal).ffill(limit=3)
    conv = pd.DataFrame({c: fxa[ccy[c]] for c in it.columns if ccy.get(c) in fxa.columns}, index=cal)
    it_usd = it[conv.columns] / conv
    return pd.concat([us.reindex(cal).ffill(limit=3), it_usd], axis=1).loc[start:end]


def main(start: str, end: str):
    px = usd_prices(start, end)
    px = px.dropna(axis=1, thresh=int(0.8 * len(px)))
    wls = load_wls().dropna(subset=["yahoo"]).drop_duplicates("yahoo").set_index("yahoo")
    vol = pd.read_parquet(DATA / "us_volume.parquet").loc[start:end]
    first, last = px.ffill().iloc[0], px.ffill().iloc[-1]
    ret = last / first - 1
    runup = px.max() / first - 1
    day = px.pct_change(fill_method=None)
    big_day = day.max()
    tab = pd.DataFrame({"ret": ret, "max_runup": runup, "max_day": big_day, "start_px_usd": first})
    tab = tab.join(wls[["bbg", "name"]]).sort_values("ret", ascending=False)

    pd.set_option("display.width", 250)
    print(f"Window {px.index[0].date()} -> {px.index[-1].date()}  ({len(px)} trading days, {px.shape[1]} stocks)")
    for q in (0.5, 0.9, 0.99, 0.999):
        print(f"  {q:.1%} percentile stock return: {tab.ret.quantile(q):+.1%}")
    print(f"  stocks up >100%: {(tab.ret > 1).sum()}, >200%: {(tab.ret > 2).sum()}, >400%: {(tab.ret > 4).sum()}")
    print("\nTop 25 stocks over the window:")
    print(tab.head(25).round(3).to_string())

    b1 = tab.ret.head(5).mean()
    weeks = list(range(0, len(px), 5))
    v = 1.0
    picks = []
    for a in weeks:
        b = min(a + 5, len(px) - 1)
        if b <= a:
            break
        wr = (px.iloc[b] / px.iloc[a] - 1).dropna().sort_values(ascending=False)
        v *= 1 + wr.head(5).mean()
        picks.append((str(px.index[a].date()), list(wr.head(5).index), round(float(wr.head(5).mean()), 3)))
    print(f"\nPerfect hindsight, buy-and-hold best 5 (20% each): {b1:+.0%}")
    print(f"Perfect hindsight, best 5 re-picked every week, compounding: {v - 1:+.0%}")
    for w in picks:
        print("   ", w)


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else ("2025-10-13", "2025-11-14")))
