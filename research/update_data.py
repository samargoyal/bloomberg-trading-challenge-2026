"""Morning refresh: download the last month of daily OHLCV for every stock and merge it into the
data files (newer values win). Run once a day before Asia opens (about 06:00 IST).

Usage: python research/update_data.py
"""
from __future__ import annotations

import time

import pandas as pd
import yfinance as yf

from data import DATA

FIELDS = {"Close": "close", "Volume": "volume", "Open": "open", "High": "high", "Low": "low"}


def refresh(src: str) -> None:
    close = pd.read_parquet(DATA / f"{src}_close.parquet")
    tick = list(close.columns)
    new = {k: [] for k in FIELDS}
    for i in range(0, len(tick), 200):
        for attempt in range(4):
            try:
                d = yf.download(tick[i:i + 200], period="1mo", auto_adjust=False, actions=False,
                                threads=True, progress=False, group_by="column")
                break
            except Exception as exc:
                print("  retry", exc, flush=True)
                time.sleep(15 * (attempt + 1))
        else:
            continue
        for k in FIELDS:
            if k in d.columns.get_level_values(0):
                new[k].append(d[k])
        print(f"  {src}: {min(i + 200, len(tick))}/{len(tick)}", flush=True)
    for k, name in FIELDS.items():
        f = DATA / f"{src}_{name}.parquet"
        if not f.exists() or not new[k]:
            continue
        old = pd.read_parquet(f)
        add = pd.concat(new[k], axis=1)
        add = add.loc[:, ~add.columns.duplicated()].reindex(columns=old.columns)
        add.index = pd.DatetimeIndex(add.index).tz_localize(None).normalize()
        merged = add.combine_first(old).sort_index()
        merged.to_parquet(f)
    print(f"{src}: updated through {pd.read_parquet(DATA / f'{src}_close.parquet').index.max().date()}", flush=True)


def main():
    for src in ("missing", "intl", "us"):
        if (DATA / f"{src}_close.parquet").exists():
            refresh(src)
    b = yf.download(["VT", "ACWI", "SPY", "VTI", "EFA", "EEM", "IWM"], period="1mo", auto_adjust=False, progress=False)["Close"]
    b.index = pd.DatetimeIndex(b.index).tz_localize(None).normalize()
    old = pd.read_parquet(DATA / "bench_close.parquet")
    b.reindex(columns=old.columns).combine_first(old).sort_index().to_parquet(DATA / "bench_close.parquet")
    fx_old = pd.read_parquet(DATA / "fx.parquet")
    syms = [f"{c}=X" for c in fx_old.columns if c != "SAR"]
    fx = yf.download(syms, period="1mo", auto_adjust=False, progress=False)["Close"]
    fx.columns = [c.replace("=X", "") for c in fx.columns]
    fx.index = pd.DatetimeIndex(fx.index).tz_localize(None).normalize()
    fx = fx.reindex(columns=fx_old.columns).combine_first(fx_old).sort_index()
    fx["SAR"] = 3.75
    fx.to_parquet(DATA / "fx.parquet")
    print("benchmarks and FX updated", flush=True)


if __name__ == "__main__":
    main()
