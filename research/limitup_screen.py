"""Daily limit-up screen for WLS China A-shares.

Downloads the last ~20 trading days of closes and volumes for every WLS A-share (Yahoo),
then lists:
  - BUY LIST:  stocks on a limit-up streak of 2+ days at the latest close (the strategy holds
               these; if they hit the limit again today, keep holding)
  - WATCH:     stocks that closed limit-up exactly once at the latest close. If they are
               at the limit again near today's close, they become 2-day streaks: buy.
Use the Bloomberg ticker exactly as printed (the WLS listing) in TMSG.

Usage: python research/limitup_screen.py
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

from data import RESULTS, load_wls
from limitup_test import limit_for


def main():
    wls = load_wls()
    cn = wls[wls.exch.isin(["C1", "C2"]) & wls.yahoo.notna()].drop_duplicates("yahoo").set_index("yahoo")
    d = yf.download(list(cn.index), period="1mo", auto_adjust=False, progress=False, threads=True)
    px, vol = d["Close"].dropna(how="all"), d["Volume"]
    r = px.pct_change(fill_method=None)
    lim = pd.DataFrame({c: [limit_for(c, x) for x in r.index] for c in r.columns}, index=r.index)
    up = (r >= lim - 0.003).fillna(False).values
    s = np.zeros(up.shape, int)
    for i in range(1, len(up)):
        s[i] = np.where(up[i], s[i - 1] + 1, 0)
    streak = pd.Series(s[-1], index=r.columns)
    last = r.index[-1].date()
    adv = (px * vol).iloc[-20:].median() / 7.1 / 1e6          # CNY -> USD millions (approx.)
    out = pd.DataFrame({
        "bbg": cn["bbg"].reindex(streak.index), "name": cn["name"].reindex(streak.index),
        "streak_days": streak, "limit": [f"{int(100 * limit_for(c, r.index[-1]))}%" for c in streak.index],
        "last_close_cny": px.iloc[-1], "ret_today": r.iloc[-1], "ret_5d": px.iloc[-1] / px.iloc[-6] - 1,
        "adv_usd_m": adv,
    })
    buy = out[out.streak_days >= 2].sort_values(["streak_days", "adv_usd_m"], ascending=False)
    watch = out[out.streak_days == 1].sort_values("adv_usd_m", ascending=False)
    pd.set_option("display.width", 200)
    print(f"WLS A-shares checked: {len(out)} | latest close in data: {last} | run on {date.today()}")
    print(f"\nON A 2+ DAY STREAK at the {last} close ({len(buy)}): buy if still at the limit near the close")
    print(buy.round(3).to_string(index=False) if len(buy) else "   none")
    print(f"\nWATCH ({len(watch)}): limit-up once at the {last} close; buy if at the limit again near today's close")
    print(watch.head(40).round(3).to_string(index=False) if len(watch) else "   none")
    out.sort_values(["streak_days", "adv_usd_m"], ascending=False).to_csv(RESULTS / f"limitup_screen_{last}.csv", index=False)


if __name__ == "__main__":
    main()
