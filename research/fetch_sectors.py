"""Fetch Yahoo sector / industry / market cap for every WLS stock (resumable cache in data/sectors.csv)."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yfinance as yf

from data import DATA, load_wls

CACHE = DATA / "sectors.csv"


def one(t: str) -> tuple[str, dict]:
    for attempt in range(4):
        try:
            info = yf.Ticker(t).info or {}
            return t, {"sector": info.get("sector"), "industry": info.get("industry"),
                       "market_cap": info.get("marketCap"), "country": info.get("country")}
        except Exception as exc:
            if "Rate" in type(exc).__name__ or "Too Many" in str(exc):
                time.sleep(60 * (attempt + 1))
            else:
                time.sleep(2)
    return t, {"sector": None, "industry": None, "market_cap": None, "country": None}


def main():
    wls = load_wls()
    tick = wls.yahoo.dropna().unique().tolist()
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    tick += [a for a in alt.index if a not in tick]
    cache = pd.read_csv(CACHE, index_col=0) if CACHE.exists() else pd.DataFrame()
    have = set(cache.index[cache["industry"].notna()]) if len(cache) and "industry" in cache else set()
    todo = [t for t in tick if t not in have]
    print(f"{len(tick)} tickers, {len(have)} cached, {len(todo)} to fetch", flush=True)
    rows = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for i, (t, rec) in enumerate(ex.map(one, todo)):
            rows[t] = rec
            if (i + 1) % 250 == 0 or i + 1 == len(todo):
                new = pd.DataFrame(rows).T
                cache = pd.concat([cache.drop(index=[x for x in new.index if x in cache.index]), new])
                cache.to_csv(CACHE)
                rows = {}
                print(f"  {i + 1}/{len(todo)}  with industry: {cache['industry'].notna().sum()}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
