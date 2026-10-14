"""Measure the timing leak directly with 5-minute bars (China A-shares, Eastmoney, ~7 weeks).

For every WLS A-share day that touched its limit:
  locked_1415  = the 14:15 bar closed at the limit (what you see when you buy at ~12:15 IST)
  held_close   = closed the day at the limit
  ret          = next day's opening price / limit price - 1
Compares three selections:
  CLOSE   locked at the close           (what the original backtest assumed)
  1415    locked at 14:15                (what you can actually act on)
  TOUCH   touched the limit at any time  (worst case used in the honest backtest)
Output: results/intraday_lock_check.csv
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import requests

from data import RESULTS, load_wls

HOSTS = ["33.push2his", "push2his", "63.push2his", "7.push2his", "91.push2his", "18.push2his"]
URL = ("https://{host}.eastmoney.com/api/qt/stock/kline/get?secid={secid}&fields1=f1,f2,f3"
       "&fields2=f51,f52,f53,f54,f55,f56&klt=5&fqt=0&beg=20200101&end=20991231&lmt=100000")
HDR = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
CACHE = RESULTS / "intraday_5m"


SINA = ("https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_x=/CN_MarketDataService.getKLineData"
        "?symbol={sym}&scale=5&ma=no&datalen=1023")


def fetch(secid: str) -> pd.DataFrame | None:
    """5-minute bars from Sina (about the last 20 trading days). secid like '1.600519' / '0.300413'."""
    sym = ("sh" if secid.startswith("1.") else "sz") + secid[2:]
    f = CACHE / f"sina_{sym}.json"
    if f.exists():
        rows = json.loads(f.read_text(encoding="utf-8"))
    else:
        for attempt in range(4):
            try:
                t = requests.get(SINA.format(sym=sym), headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
                rows = json.loads(t[t.index("(") + 1:t.rindex(")")])
                break
            except Exception:
                time.sleep(2 + 2 * attempt)
        else:
            return None
        f.write_text(json.dumps(rows), encoding="utf-8")
        time.sleep(0.4)
    if not rows:
        return None
    df = pd.DataFrame(rows).rename(columns={"day": "ts"})
    df["ts"] = pd.to_datetime(df.ts)
    for c in ("open", "close", "high", "low"):
        df[c] = df[c].astype(float)
    return df


def lim_price(pc: float, lim: float) -> float:
    return math.floor(pc * (1 + lim) * 100 + 0.5 + 1e-9) / 100


def main():
    CACHE.mkdir(exist_ok=True)
    w = load_wls()
    cn = w[w.exch.isin(["C1", "C2"])]
    # only stocks that touched their limit since 24 Aug 2026 in the daily data
    from data import DATA
    C = pd.read_parquet(DATA / "intl_close.parquet").loc["2026-08-01":]
    H = pd.read_parquet(DATA / "intl_high.parquet").reindex(index=C.index, columns=C.columns)
    keep = []
    for s_, y_ in zip(cn.sym, cn.yahoo):
        if y_ not in C:
            continue
        c = C[y_].dropna()
        h = H[y_].reindex(c.index)
        lim = 0.20 if s_.startswith(("688", "300", "301")) else 0.10
        hit = (h >= c.shift(1) * (1 + lim - 0.003)).loc["2026-08-24":]
        keep.append(bool(hit.any()))
    cn = cn[[y in C for y in cn.yahoo]][keep]
    print(f"{len(cn)} WLS A-shares touched their limit since 24 Aug; downloading their 5-minute bars", flush=True)
    events = []
    for i, (s, e, b) in enumerate(zip(cn.sym, cn.exch, cn.bbg)):
        secid = ("1." if e == "C1" else "0.") + s
        df = fetch(secid)
        if df is None:
            continue
        df["day"] = df.ts.dt.normalize()
        days = sorted(df.day.unique())
        lim = 0.20 if s.startswith(("688", "300", "301")) else 0.10
        g = {d: x for d, x in df.groupby("day")}
        for k in range(1, len(days) - 1):
            prev, cur, nxt = g[days[k - 1]], g[days[k]], g[days[k + 1]]
            pc = prev.close.iloc[-1]
            L = lim_price(pc, lim)
            if cur.high.max() < L - 0.005:
                continue
            at = cur.set_index(cur.ts.dt.strftime("%H:%M"))
            b1415 = at.loc["14:15"] if "14:15" in at.index else None
            b1400 = at.loc["14:00"] if "14:00" in at.index else None
            events.append({
                "bbg": b, "date": days[k], "board": "CN20" if lim == 0.2 else "CN10", "limit": L,
                "opened_locked": cur.open.iloc[0] >= L - 0.005,
                "locked_1400": b1400 is not None and b1400.close >= L - 0.005,
                "locked_1415": b1415 is not None and b1415.close >= L - 0.005 and b1415.low >= L - 0.005,
                "held_close": cur.close.iloc[-1] >= L - 0.005,
                "next_open": nxt.open.iloc[0], "ret": nxt.open.iloc[0] / L - 1,
            })
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(cn)} stocks, {len(events)} limit events", flush=True)
    E = pd.DataFrame(events)
    E = E[E.ret.abs() < 0.6]
    E.to_csv(RESULTS / "intraday_lock_check.csv", index=False)
    print(f"\nperiod {E.date.min().date()} -> {E.date.max().date()}, limit-touch events: {len(E)}")

    def line(lab, s):
        x = E[s]
        net = x.ret - 0.006
        print(f"  {lab:46s} n={len(x):5d}  held to close {x.held_close.mean():6.1%}  avg {100 * x.ret.mean():+.2f}%  "
              f"after costs {100 * net.mean():+.2f}%  win {100 * (net > 0).mean():.0f}%")

    print("\nWhich selection, and what it earned (buy at the limit price, sell at the next open):")
    line("CLOSE: locked at the close (original backtest)", E.held_close)
    line("1415: locked at 14:15 (what you can act on)", E.locked_1415)
    line("TOUCH: touched at any time (worst case)", pd.Series(True, index=E.index))
    line("1415 and opened locked", E.locked_1415 & E.opened_locked)
    line("1415 and locked at 14:00 too", E.locked_1415 & E.locked_1400)
    l = E[E.locked_1415]
    print(f"\nOf stocks locked at 14:15, {1 - l.held_close.mean():.1%} broke before the close "
          f"(those averaged {100 * l[~l.held_close].ret.mean():+.2f}%, the rest {100 * l[l.held_close].ret.mean():+.2f}%).")


if __name__ == "__main__":
    main()
