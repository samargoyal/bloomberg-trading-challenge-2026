"""Timing check for Taiwan and Korea with Yahoo 5-minute bars (last ~60 trading days).

Decision state (when you would buy, on live prices):
  Taiwan  locked through the 13:10-13:15 bar (decision ~13:15 Taipei = 10:45 IST; close 13:30)
  Korea   locked through the 14:55-15:00 bar (last bar Yahoo provides; real decision ~15:10 KST,
          so this is slightly conservative; close 15:30)
Close and next open come from the daily data. For every WLS stock-day that touched its limit:
  locked_decision, held_close, ret = next open / limit price - 1.
Output: results/intraday_lock_check_tw_kr.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from data import DATA, RESULTS, load_wls

SETUP = {"TW": {"lim": 0.10, "tol": 0.003, "tz": "Asia/Taipei", "bar": "13:10", "start": "2026-07-20"},
         "KR": {"lim": 0.30, "tol": 0.005, "tz": "Asia/Seoul", "bar": "14:55", "start": "2026-07-15"}}


def stocks(market: str) -> list[str]:
    w = load_wls()
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    inv = {v: k for k, v in alt.items()}
    if market == "TW":
        return [inv.get(y, y) for y, e in zip(w.yahoo, w.exch) if e == "TT" and isinstance(y, str)]
    return [y for y, e in zip(w.yahoo, w.exch) if e in ("KP", "KQ") and isinstance(y, str)]


def main():
    C = pd.read_parquet(DATA / "intl_close.parquet")
    O = pd.read_parquet(DATA / "intl_open.parquet")
    H = pd.read_parquet(DATA / "intl_high.parquet")
    events = []
    for mkt, s in SETUP.items():
        cand = []
        for t in stocks(mkt):
            if t not in C:
                continue
            c = C[t].dropna()
            h = H[t].reindex(c.index)
            hit = (h >= c.shift(1) * (1 + s["lim"] - s["tol"])).loc[s["start"]:]
            if hit.any():
                cand.append(t)
        print(f"{mkt}: {len(cand)} WLS stocks touched the limit since {s['start']}; downloading 5-minute bars", flush=True)
        for i in range(0, len(cand), 40):
            batch = cand[i:i + 40]
            d = yf.download(batch, period="60d", interval="5m", progress=False, auto_adjust=False, group_by="ticker", threads=True)
            for t in batch:
                try:
                    x = d[t] if isinstance(d.columns, pd.MultiIndex) else d
                except KeyError:
                    continue
                x = x.dropna(subset=["Close"])
                if x.empty:
                    continue
                x.index = x.index.tz_convert(s["tz"])
                c = C[t].dropna()
                o = O[t].reindex(c.index)
                h = H[t].reindex(c.index)
                for day, bars in x.groupby(x.index.date):
                    dt = pd.Timestamp(day)
                    if dt not in c.index:
                        continue
                    k = c.index.get_loc(dt)
                    if k == 0 or k + 1 >= len(c):
                        continue
                    pc = c.iloc[k - 1]
                    edge = pc * (1 + s["lim"] - s["tol"])
                    if h.iloc[k] < edge:
                        continue
                    lim_px = h.iloc[k]
                    b = bars[bars.index.strftime("%H:%M") == s["bar"]]
                    locked_dec = bool(len(b) and b.Close.iloc[0] >= edge and b.Low.iloc[0] >= edge)
                    nxt = o.iloc[k + 1]
                    events.append({"market": mkt, "ticker": t, "date": dt, "opened_locked": o.iloc[k] >= edge,
                                   "locked_decision": locked_dec, "held_close": c.iloc[k] >= edge,
                                   "ret": nxt / lim_px - 1})
            print(f"  {mkt}: {min(i + 40, len(cand))}/{len(cand)}", flush=True)
    E = pd.DataFrame(events)
    E = E[E.ret.abs() < 0.6]
    E.to_csv(RESULTS / "intraday_lock_check_tw_kr.csv", index=False)
    for mkt in SETUP:
        X = E[E.market == mkt]
        if X.empty:
            continue
        print(f"\n{mkt}: {X.date.min().date()} -> {X.date.max().date()}, limit-touch events {len(X)}")

        def line(lab, s):
            x = X[s]
            n = x.ret - 0.006
            print(f"  {lab:44s} n={len(x):4d}  held to close {x.held_close.mean():6.1%}  avg {100 * x.ret.mean():+.2f}%  "
                  f"after costs {100 * n.mean():+.2f}%  win {100 * (n > 0).mean():.0f}%")

        line("CLOSE: locked at the close (backtest)", X.held_close)
        line("DECISION: locked at decision time (live)", X.locked_decision)
        line("TOUCH: touched at any time (worst case)", pd.Series(True, index=X.index))
        l = X[X.locked_decision]
        if len(l):
            print(f"  of stocks locked at decision time, {1 - l.held_close.mean():.1%} broke before the close "
                  f"(they averaged {100 * l[~l.held_close].ret.mean() if (~l.held_close).any() else float('nan'):+.2f}%)")


if __name__ == "__main__":
    main()
