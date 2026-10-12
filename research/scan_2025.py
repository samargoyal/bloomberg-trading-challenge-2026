"""What could explain the 2025 winner's +407% (13 Oct - 14 Nov 2025)?

1. Limit-up chase in that window: candidates per day and the day-by-day result.
2. Ceiling with daily rotation: perfect hindsight, best 5 stocks each day at 20%, compounding.
3. Corporate actions: splits and share consolidations (reverse splits) of WLS members in the
   window, from Yahoo. A simulator that does not adjust a 10:1 consolidation would show a
   holder a fake +900%.
4. Biggest single-day jumps (binary events such as drug-trial results).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import yfinance as yf

from data import DATA, RESULTS, load_wls
from limitup_test import limit_for
from reverse_engineer import usd_prices

START, END = "2025-10-13", "2025-11-14"


def limitup_window():
    wls = load_wls()
    cn = wls[wls.exch.isin(["C1", "C2"])].yahoo.dropna().tolist()
    px = pd.read_parquet(DATA / "intl_close.parquet")
    px = px[[c for c in cn if c in px.columns]].loc["2025-08-01":"2025-11-20"].dropna(how="all")
    r = px.pct_change(fill_method=None)
    r = r.where((r > -0.25) & (r < 0.25))
    lim = pd.DataFrame({c: [limit_for(c, d) for d in r.index] for c in r.columns}, index=r.index)
    up = (r >= lim - 0.003).values
    s = np.zeros(up.shape, int)
    for i in range(1, len(up)):
        s[i] = np.where(up[i], s[i - 1] + 1, 0)
    streak = pd.DataFrame(s, index=r.index, columns=r.columns)
    w = streak.loc[START:END]
    print("1) Limit-up chase, 13 Oct - 14 Nov 2025")
    print("   A-shares at the limit 2+ days running, per day:",
          w.ge(2).sum(axis=1).tolist())
    print("   days with 5+ candidates: %d of %d; days with none: %d"
          % ((w.ge(2).sum(axis=1) >= 5).sum(), len(w), (w.ge(2).sum(axis=1) == 0).sum()))
    sim = pd.read_csv(RESULTS / "limitup_contest_sim.csv", index_col=0, parse_dates=True)
    row = sim.loc["2025-10-13"]
    print("   result: strategy %+.1f%%, global index %+.1f%%, relative %+.1f%%"
          % (100 * row.port, 100 * row.global_index, 100 * row.rel_global))
    allw = sim.rel_global
    print("   2025 vs other years: this window ranks at the %.0fth percentile of all 711 windows"
          % (100 * (allw < row.rel_global).mean()))


def daily_ceiling():
    px = usd_prices("2025-10-10", END)
    px = px.dropna(axis=1, thresh=int(0.8 * len(px)))
    r = px.pct_change(fill_method=None).loc[START:END].iloc[1:]
    r = r.where(r < 5)
    v = 1.0
    best = []
    for d, row in r.iterrows():
        top = row.dropna().sort_values(ascending=False).head(5)
        v *= 1 + top.mean()
        best.append((d.date(), top.mean()))
    print("\n2) Ceiling with perfect hindsight, best 5 stocks re-picked every DAY: %+.0f%%" % (100 * (v - 1)))
    print("   (best 5 re-picked every week: +1,638%; best 5 held all five weeks: +178%)")


def corporate_actions():
    wls = load_wls()
    tick = wls.yahoo.dropna().unique().tolist()
    rows = []
    for i in range(0, len(tick), 200):
        batch = tick[i:i + 200]
        for attempt in range(3):
            try:
                d = yf.download(batch, start="2025-10-01", end="2025-11-20", actions=True,
                                auto_adjust=False, progress=False, threads=True)
                break
            except Exception as exc:  # rate limits
                print("   retry", exc)
                time.sleep(15)
        else:
            continue
        if "Stock Splits" not in d.columns.get_level_values(0):
            continue
        sp = d["Stock Splits"].loc[START:END]
        for t in sp.columns:
            ev = sp[t][sp[t].fillna(0) > 0]
            for day, ratio in ev.items():
                rows.append({"yahoo": t, "date": day.date(), "split_ratio": float(ratio)})
        time.sleep(1)
    ev = pd.DataFrame(rows)
    meta = wls.dropna(subset=["yahoo"]).drop_duplicates("yahoo").set_index("yahoo")[["bbg", "name", "weight"]]
    if len(ev):
        ev = ev.join(meta, on="yahoo")
        ev["type"] = np.where(ev.split_ratio < 1, "CONSOLIDATION (reverse split)", "split / bonus issue")
        ev["fake_move_if_unadjusted"] = np.where(ev.split_ratio < 1, 1 / ev.split_ratio - 1, 1 / ev.split_ratio - 1)
        ev = ev.sort_values("split_ratio")
        ev.to_csv(RESULTS / "corporate_actions_2025_window.csv", index=False)
    print("\n3) Splits / consolidations of WLS members, 13 Oct - 14 Nov 2025: %d events" % len(ev))
    if len(ev):
        cons = ev[ev.split_ratio < 1]
        print("   consolidations: %d" % len(cons))
        print(ev.head(25).to_string(index=False))


def single_day_jumps():
    px = usd_prices("2025-10-10", END)
    r = px.pct_change(fill_method=None).loc[START:END]
    s = r.stack()
    s = s[(s > 0.5) & (s < 20)].sort_values(ascending=False)
    meta = load_wls().dropna(subset=["yahoo"]).drop_duplicates("yahoo").set_index("yahoo")["name"]
    print("\n4) Single-day jumps above +50%% in the window: %d" % len(s))
    for (d, t), v in s.head(15).items():
        print(f"   {d.date()}  {t:12s} {str(meta.get(t, ''))[:30]:30s} {100 * v:+.0f}%")


if __name__ == "__main__":
    limitup_window()
    daily_ceiling()
    single_day_jumps()
    corporate_actions()
