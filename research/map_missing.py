"""Map WLS stocks in India (IS, IB) and Saudi Arabia (AB) to Yahoo symbols by company-name search,
then download daily OHLCV (2011 ->). Saves data/missing_map.csv and data/missing_{close,open,high,low,volume}.parquet.
"""
from __future__ import annotations

import re
import time

import pandas as pd
import yfinance as yf

from data import DATA, load_wls

SUFFIX = {"IS": (".NS", ".BO"), "IB": (".BO", ".NS"), "AB": (".SR",)}


def clean(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).replace(" ltd", "").replace(" limited", "").strip()


def search(name: str, exch: str) -> str | None:
    for attempt in range(3):
        try:
            q = yf.Search(name, max_results=10).quotes
            break
        except Exception:
            time.sleep(5 * (attempt + 1))
    else:
        return None
    for suf in SUFFIX[exch]:
        for item in q:
            sym = item.get("symbol", "")
            if sym.endswith(suf):
                return sym
    return None


def main():
    wls = load_wls()
    miss = wls[wls.exch.isin(list(SUFFIX))].copy()
    out = DATA / "missing_map.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["bbg", "yahoo"])
    todo = miss[~miss.bbg.isin(done.bbg)]
    rows = []
    for i, (bbg, name, exch) in enumerate(zip(todo.bbg, todo.name, todo.exch)):
        sym = search(name, exch) or search(clean(name)[:25], exch)
        rows.append({"bbg": bbg, "name": name, "exch": exch, "yahoo": sym})
        if (i + 1) % 100 == 0:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(out, index=False)
            rows = []
            print(f"  mapped {i + 1}/{len(todo)}  found {done.yahoo.notna().sum()}", flush=True)
        time.sleep(0.2)
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("bbg")
    done.to_csv(out, index=False)
    syms = sorted(done.yahoo.dropna().unique())
    print(f"mapped {len(syms)} of {len(miss)}; downloading prices ...", flush=True)
    parts = []
    for i in range(0, len(syms), 150):
        for attempt in range(4):
            try:
                d = yf.download(syms[i:i + 150], start="2011-01-01", auto_adjust=False, actions=False,
                                threads=True, progress=False, group_by="column")
                break
            except Exception:
                time.sleep(20 * (attempt + 1))
        parts.append(d)
        print(f"  prices {min(i + 150, len(syms))}/{len(syms)}", flush=True)
    allp = pd.concat(parts, axis=1)
    for k in ("Close", "Open", "High", "Low", "Volume"):
        allp[k].dropna(axis=1, how="all").to_parquet(DATA / f"missing_{k.lower()}.parquet")
    print("saved", allp["Close"].dropna(axis=1, how="all").shape, flush=True)


if __name__ == "__main__":
    main()
