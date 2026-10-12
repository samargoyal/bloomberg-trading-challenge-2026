"""Download Open / High / Low for every non-US WLS stock (2011 ->), resumable.
Saves data/intl_open.parquet, data/intl_high.parquet, data/intl_low.parquet (local currency)."""
from __future__ import annotations

import time

import pandas as pd
import yfinance as yf

from data import DATA

import sys
WHICH = sys.argv[1] if len(sys.argv) > 1 else "intl"
RAW = DATA / f"raw_ohlc_{WHICH}" if WHICH != "intl" else DATA / "raw_ohlc"


def main():
    close = pd.read_parquet(DATA / f"{WHICH}_close.parquet")
    tick = sorted(close.columns)
    RAW.mkdir(exist_ok=True)
    for i in range(0, len(tick), 150):
        f = RAW / f"chunk_{i // 150:03d}.parquet"
        if f.exists():
            continue
        batch = tick[i:i + 150]
        for attempt in range(4):
            try:
                d = yf.download(batch, start="2011-01-01", auto_adjust=False, actions=False,
                                threads=True, progress=False, group_by="column")
                break
            except Exception as exc:
                print("  retry", exc, flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            continue
        pd.concat({k: d[k] for k in ("Open", "High", "Low")}, axis=1).to_parquet(f)
        print(f"  {min(i + 150, len(tick))}/{len(tick)}", flush=True)
        time.sleep(1)
    parts = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("chunk_*.parquet"))], axis=1).sort_index()
    for k in ("Open", "High", "Low"):
        parts[k].to_parquet(DATA / f"{WHICH}_{k.lower()}.parquet")
    print("saved", parts["Open"].shape, flush=True)


if __name__ == "__main__":
    main()
