"""What produced the big moves in each contest window, and what is moving now?

For each window (Monday nearest 12 Oct -> 25 trading days):
  - single-day jumps >= +30% and their sectors
  - top 40 movers over the whole window and their sectors
  - perfect-hindsight ceilings (best 5 held; best 5 re-picked weekly)
  - "catch every >= +50% one-day jump at 20%" ceiling
  - limit-up chase result (from limitup_contest_sim.csv)
Plus "now": the same sector breakdown for the last 3 months to 9 Oct 2026.

Sectors come from Yahoo (yfinance .info), cached in data/sectors.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import yfinance as yf

from data import DATA, RESULTS, load_wls
from reverse_engineer import usd_prices

WINDOWS = {2023: ("2023-10-16", "2023-11-17"), 2024: ("2024-10-14", "2024-11-15"), 2025: ("2025-10-13", "2025-11-14")}
NOW = ("2026-07-09", "2026-10-09")
SECTOR_FILE = DATA / "sectors.csv"


def sectors(tickers: list[str]) -> pd.DataFrame:
    cache = pd.read_csv(SECTOR_FILE, index_col=0) if SECTOR_FILE.exists() else pd.DataFrame(columns=["sector", "industry"])
    need = [t for t in tickers if t not in cache.index]
    rows = {}
    for t in need:
        try:
            info = yf.Ticker(t).info
            rows[t] = {"sector": info.get("sector"), "industry": info.get("industry")}
        except Exception:
            rows[t] = {"sector": None, "industry": None}
        time.sleep(0.25)
    if rows:
        cache = pd.concat([cache, pd.DataFrame(rows).T])
        cache.to_csv(SECTOR_FILE)
    return cache.reindex(tickers)


def theme(sector, industry) -> str:
    ind = str(industry or "")
    if "Biotech" in ind or "Drug" in ind or "Diagnostics" in ind or "Medical" in ind:
        return "Biotech / pharma / medtech"
    if "Semiconductor" in ind:
        return "Semiconductors"
    if any(k in ind for k in ("Computer Hardware", "Electronic Components", "Communication Equipment", "Scientific")):
        return "Tech hardware / optics"
    if "Software" in ind or "Information Technology" in ind or "Internet" in ind:
        return "Software / internet"
    if "Capital Markets" in ind or "Financial Data" in ind or "Banks" in ind or "Insurance" in ind:
        return "Financials (incl. crypto, brokers)"
    if any(k in ind for k in ("Uranium", "Utilities", "Solar", "Oil", "Gas", "Coal", "Electrical Equipment")):
        return "Energy / power / nuclear"
    if any(k in ind for k in ("Gold", "Silver", "Copper", "Metals", "Mining", "Steel", "Aluminum", "Chemicals", "Lithium")):
        return "Metals / mining / materials"
    if "Aerospace" in ind:
        return "Aerospace / defense / space"
    return str(sector) if sector else "Unknown"


def jumps_and_movers(px: pd.DataFrame, names: pd.Series):
    r = px.pct_change(fill_method=None).iloc[1:]
    r = r.where(r < 5)
    s = r.stack()
    big = s[s >= 0.30].sort_values(ascending=False)
    ret = (px.ffill().iloc[-1] / px.ffill().iloc[0] - 1).dropna().sort_values(ascending=False)
    return big, ret, r


def describe(label: str, start: str, end: str, names: pd.Series, sim: pd.DataFrame | None):
    px = usd_prices(start, end)
    px = px.dropna(axis=1, thresh=int(0.8 * len(px)))
    big, ret, r = jumps_and_movers(px, names)
    jt = sorted(set(t for _, t in big.index))
    top = list(ret.head(40).index)
    sec = sectors(sorted(set(jt) | set(top)))
    sec["theme"] = [theme(a, b) for a, b in zip(sec.sector, sec.industry)]
    print(f"\n==================== {label}: {px.index[0].date()} -> {px.index[-1].date()} ({px.shape[1]} stocks)")
    b1 = ret.head(5).mean()
    v = 1.0
    for a in range(0, len(px) - 1, 5):
        b = min(a + 5, len(px) - 1)
        v *= 1 + (px.iloc[b] / px.iloc[a] - 1).dropna().sort_values(ascending=False).head(5).mean()
    j50 = big[big >= 0.5]
    catch_all = float(np.prod(1 + 0.2 * j50.values) - 1)
    print(f"Ceilings: best 5 held {b1:+.0%} | best 5 re-picked weekly {v - 1:+.0%} | every 1-day jump >= +50% at 20%: {catch_all:+.0%}")
    print(f"One-day jumps >= +30%: {len(big)} | >= +50%: {len(j50)} | >= +100%: {(big >= 1).sum()}")
    if sim is not None:
        row = sim.iloc[sim.index.searchsorted(pd.Timestamp(start)) - 1] if pd.Timestamp(start) not in sim.index else sim.loc[pd.Timestamp(start)]
        print(f"Limit-up chase in the nearest window: {row.rel_global:+.0%} vs global index")
    jt_theme = pd.Series([sec.loc[t, "theme"] for _, t in big.index]).value_counts()
    top_theme = sec.loc[top, "theme"].value_counts()
    print("\nThemes of the one-day jumps >= +30%:")
    print(jt_theme.to_string())
    print("\nThemes of the 40 best stocks over the window:")
    print(top_theme.to_string())
    print("\nBiggest one-day jumps:")
    for (d, t), x in big.head(12).items():
        print(f"   {d.date()}  {str(names.get(t, t))[:32]:32s} {sec.loc[t, 'theme']:34s} {x:+.0%}")
    print("\nBest stocks over the window:")
    for t in top[:12]:
        print(f"   {str(names.get(t, t))[:32]:32s} {sec.loc[t, 'theme']:34s} {ret[t]:+.0%}")
    out = pd.DataFrame({"theme": sec["theme"], "industry": sec["industry"], "window_return": ret.reindex(sec.index)})
    out["name"] = [names.get(t, t) for t in out.index]
    out.to_csv(RESULTS / f"movers_{label.replace(' ', '_')}.csv")
    return jt_theme, top_theme


def main():
    names = load_wls().dropna(subset=["yahoo"]).drop_duplicates("yahoo").set_index("yahoo")["name"]
    sim = pd.read_csv(RESULTS / "limitup_contest_sim.csv", index_col=0, parse_dates=True)
    summary = {}
    for y, (a, b) in WINDOWS.items():
        summary[y] = describe(f"contest {y}", a, b, names, sim)
    summary["now"] = describe("last 3 months 2026", *NOW, names, None)
    rows = []
    for k, (jt, tt) in summary.items():
        for th in set(jt.index) | set(tt.index):
            rows.append({"period": k, "theme": th, "one_day_jumps_30pct": int(jt.get(th, 0)), "in_top40_movers": int(tt.get(th, 0))})
    T = pd.DataFrame(rows).pivot_table(index="theme", columns="period", values=["one_day_jumps_30pct", "in_top40_movers"], fill_value=0)
    T.to_csv(RESULTS / "themes_by_year.csv")
    pd.set_option("display.width", 250)
    print("\n\nTHEMES BY PERIOD (one-day jumps >= +30% | stocks in the top 40 movers):")
    print(T.to_string())


if __name__ == "__main__":
    main()
