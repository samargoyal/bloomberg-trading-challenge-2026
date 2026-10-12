"""Data layer for the Bloomberg Global Trading Challenge research.

- Loads the WLS constituent export (it is both the investable universe and the benchmark).
- Maps Bloomberg tickers to Yahoo Finance symbols.
- Downloads and caches daily closes/volumes. Closes are split-adjusted but NOT
  dividend-adjusted: the challenge ranks price P&L against a *price-return* index.

Usage:
    python research/data.py bench     # benchmark ETFs (VT = WLS proxy)
    python research/data.py us        # ~2,200 US-listed WLS members, 2000->today
    python research/data.py intl      # mapped non-US WLS members + FX, 2005->today
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WLS_FILE = ROOT / "WLS as of Oct 05 2026.xlsx"

US_CODES = {"UN", "UW", "UQ", "UR", "UA", "UF"}

# Bloomberg exchange code -> (Yahoo suffix, currency). Only markets where Bloomberg and
# Yahoo symbols line up. India, Saudi, Singapore, Malaysia, Chile and the Gulf use
# different local codes on Yahoo, so those are screened directly on the Terminal (EQS).
INTL = {
    "JT": (".T", "JPY"), "TT": (".TW", "TWD"), "LN": (".L", "GBP"), "CT": (".TO", "CAD"),
    "KP": (".KS", "KRW"), "KQ": (".KQ", "KRW"), "HK": (".HK", "HKD"), "FP": (".PA", "EUR"),
    "SE": (".SW", "CHF"), "GY": (".DE", "EUR"), "AT": (".AX", "AUD"), "C1": (".SS", "CNY"),
    "C2": (".SZ", "CNY"), "NA": (".AS", "EUR"), "SQ": (".MC", "EUR"), "SS": (".ST", "SEK"),
    "IM": (".MI", "EUR"), "BS": (".SA", "BRL"), "SJ": (".JO", "ZAR"), "DC": (".CO", "DKK"),
    "IT": (".TA", "ILS"), "FH": (".HE", "EUR"), "BB": (".BR", "EUR"), "NO": (".OL", "NOK"),
    "TB": (".BK", "THB"), "PW": (".WA", "PLN"), "AV": (".VI", "EUR"), "IJ": (".JK", "IDR"),
    "TI": (".IS", "TRY"), "GA": (".AT", "EUR"), "PL": (".LS", "EUR"), "NZ": (".NZ", "NZD"),
    "MF": (".MX", "MXN"), "HB": (".BD", "HUF"), "CK": (".PR", "CZK"),
}

BENCHMARKS = ["VT", "ACWI", "SPY", "VTI", "EFA", "EEM", "IWM"]


def load_wls() -> pd.DataFrame:
    df = pd.read_excel(WLS_FILE)
    df.columns = ["bbg", "name", "weight", "shares", "price"]
    parts = df["bbg"].str.split()
    df["sym"] = parts.str[0]
    df["exch"] = parts.str[1]
    df["region"] = np.where(df["exch"].isin(US_CODES), "US", "INTL")
    df["ccy"] = [("USD" if e in US_CODES else INTL.get(e, (None, None))[1]) for e in df["exch"]]
    df["yahoo"] = [to_yahoo(s, e) for s, e in zip(df["sym"], df["exch"])]
    return df


def to_yahoo(sym: str, exch: str) -> str | None:
    if exch in US_CODES:
        return sym.replace("/", "-")
    if exch not in INTL:
        return None
    s = sym.rstrip("/").replace("/", "-").replace("*", "")
    if exch == "HK":
        s = s.zfill(4)
    # Nordic share classes: Bloomberg NOVOB / VOLVB -> Yahoo NOVO-B / VOLV-B
    if exch in ("SS", "DC") and len(s) > 3 and s[-1] in "ABC" and "-" not in s:
        s = s[:-1] + "-" + s[-1]
    return s + INTL[exch][0]


def alt_yahoo(sym: str, exch: str) -> str | None:
    """Second guess for symbols that fail: TPEx listings, Nordic names without a class suffix."""
    if exch == "TT":
        return sym + ".TWO"
    if exch in ("SS", "DC"):
        return sym.rstrip("/").replace("/", "-") + INTL[exch][0]
    return None


def _download_chunk(tickers: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    for attempt in range(4):
        try:
            d = yf.download(tickers, start=start, auto_adjust=False, actions=False,
                            threads=True, progress=False, group_by="column")
            close = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].set_axis(tickers, axis=1)
            vol = d["Volume"] if isinstance(d.columns, pd.MultiIndex) else d[["Volume"]].set_axis(tickers, axis=1)
            return close, vol
        except Exception as exc:  # network hiccups / rate limits
            print(f"  retry {attempt + 1}: {exc}", flush=True)
            time.sleep(10 * (attempt + 1))
    return pd.DataFrame(), pd.DataFrame()


def download(tickers: list[str], start: str, tag: str, chunk: int = 150) -> None:
    """Chunked, resumable download -> data/{tag}_close.parquet and data/{tag}_volume.parquet."""
    raw = DATA / f"raw_{tag}"
    raw.mkdir(parents=True, exist_ok=True)
    tickers = sorted(set(tickers))
    for i in range(0, len(tickers), chunk):
        f = raw / f"chunk_{i // chunk:03d}.parquet"
        if f.exists():
            continue
        batch = tickers[i:i + chunk]
        close, vol = _download_chunk(batch, start)
        if close.empty:
            print(f"  chunk {i // chunk} failed", flush=True)
            continue
        pd.concat({"close": close, "volume": vol}, axis=1).to_parquet(f)
        print(f"  {tag}: {min(i + chunk, len(tickers))}/{len(tickers)}", flush=True)
        time.sleep(1.0)
    parts = [pd.read_parquet(p) for p in sorted(raw.glob("chunk_*.parquet"))]
    allp = pd.concat(parts, axis=1).sort_index()
    close = allp["close"].dropna(axis=1, how="all")
    vol = allp["volume"].reindex(columns=close.columns)
    close.to_parquet(DATA / f"{tag}_close.parquet")
    vol.to_parquet(DATA / f"{tag}_volume.parquet")
    print(f"{tag}: saved {close.shape[1]} tickers x {close.shape[0]} days", flush=True)


def download_bench() -> None:
    close, _ = _download_chunk(BENCHMARKS, "2000-01-01")
    close.to_parquet(DATA / "bench_close.parquet")
    print("bench saved", close.shape)


def download_fx(start: str = "2005-01-01") -> None:
    ccys = sorted({c for _, c in INTL.values()})
    syms = [f"{c}=X" for c in ccys]  # units of currency per 1 USD
    close, _ = _download_chunk(syms, start)
    close.columns = [c.replace("=X", "") for c in close.columns]
    close.to_parquet(DATA / "fx.parquet")
    print("fx saved", close.shape, "missing:", sorted(set(ccys) - set(close.dropna(axis=1, how="all").columns)))


def download_intl(start: str = "2005-01-01") -> None:
    wls = load_wls()
    intl = wls[(wls.region == "INTL") & wls.yahoo.notna()]
    download(intl.yahoo.tolist(), start, "intl")
    # retry failures with the alternate symbol
    got = set(pd.read_parquet(DATA / "intl_close.parquet").columns)
    miss = intl[~intl.yahoo.isin(got)]
    alts = {a: y for a, y in ((alt_yahoo(s, e), y) for s, e, y in zip(miss.sym, miss.exch, miss.yahoo)) if a}
    if alts:
        print(f"retrying {len(alts)} with alternate symbols", flush=True)
        download(list(alts), start, "intl_alt")
        alt_close = pd.read_parquet(DATA / "intl_alt_close.parquet")
        alt_vol = pd.read_parquet(DATA / "intl_alt_volume.parquet")
        mapping = pd.Series(alts)
        mapping.to_csv(DATA / "intl_alt_map.csv")
        close = pd.read_parquet(DATA / "intl_close.parquet").join(alt_close, how="outer")
        vol = pd.read_parquet(DATA / "intl_volume.parquet").join(alt_vol, how="outer")
        close.to_parquet(DATA / "intl_close.parquet")
        vol.to_parquet(DATA / "intl_volume.parquet")
    download_fx(start)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "us"
    if what == "bench":
        download_bench()
    elif what == "us":
        wls = load_wls()
        download(wls.loc[wls.region == "US", "yahoo"].tolist(), "2000-01-01", "us")
    elif what == "intl":
        download_intl()
