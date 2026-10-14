"""Fill recent daily bars for Taiwan, Korea and China from official / exchange-grade free sources,
because Yahoo often lags these markets by days.

    Taiwan  TWSE all-stock daily report (listed) + TPEx daily quotes (OTC)   one request per day
    Korea   Naver daily chart, per stock
    China   Sina daily K-line, per stock (only stocks still missing a day)
Values are written into data/intl_{close,open,high,low,volume}.parquet (official values win).

Usage: python research/update_asia.py            (fills the last 8 calendar days)
       python research/update_asia.py --days 15
Run every morning after research/update_data.py.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from data import DATA, load_wls

UA = {"User-Agent": "Mozilla/5.0"}
FIELDS = ("close", "open", "high", "low", "volume")


def num(x) -> float:
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return np.nan


def get(url: str, headers: dict = UA, tries: int = 4) -> requests.Response | None:
    for k in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(2 + 2 * k)
    return None


def weekdays(n_days: int) -> list[date]:
    today = date.today()
    return [today - timedelta(days=k) for k in range(n_days, -1, -1) if (today - timedelta(days=k)).weekday() < 5]


# ------------------------------------------------------------------ Taiwan
def taiwan(days: list[date]) -> list[dict]:
    rows = []
    for d in days:
        r = get(f"https://www.twse.com.tw/exchangeReport/MI_INDEX?response=json&date={d:%Y%m%d}&type=ALLBUT0999")
        if r is not None:
            js = r.json()
            if js.get("stat") == "OK":
                for t in js.get("tables", []):
                    if t.get("data") and len(t["data"]) > 500 and len(t.get("fields", [])) >= 9:
                        for x in t["data"]:
                            rows.append({"yahoo": f"{x[0].strip()}.TW", "date": d, "volume": num(x[2]),
                                         "open": num(x[5]), "high": num(x[6]), "low": num(x[7]), "close": num(x[8])})
        roc = f"{d.year - 1911}/{d:%m/%d}"
        r = get(f"https://www.tpex.org.tw/web/stock/aftertrading/daily_close_quotes/stk_quote_result.php?l=zh-tw&d={roc}&o=json")
        if r is not None:
            js = r.json()
            if str(js.get("date", "")) == f"{d:%Y%m%d}":
                for t in js.get("tables", []):
                    for x in t.get("data", []):
                        if len(x) > 8:
                            rows.append({"yahoo": f"{str(x[0]).strip()}.TWO", "date": d, "close": num(x[2]),
                                         "open": num(x[4]), "high": num(x[5]), "low": num(x[6]), "volume": num(x[8])})
        time.sleep(1.5)
    print(f"  Taiwan: {len(rows):,} stock-days", flush=True)
    return rows


# ------------------------------------------------------------------ Korea
def korea(codes: dict[str, str], days: list[date]) -> list[dict]:
    rows = []
    a, b = days[0], days[-1]
    for i, (yahoo, code) in enumerate(codes.items()):
        r = get(f"https://api.stock.naver.com/chart/domestic/item/{code}/day?startDateTime={a:%Y%m%d}0000&endDateTime={b:%Y%m%d}2359")
        if r is None:
            continue
        try:
            for x in r.json():
                rows.append({"yahoo": yahoo, "date": pd.Timestamp(x["localDate"]).date(), "close": x["closePrice"],
                             "open": x["openPrice"], "high": x["highPrice"], "low": x["lowPrice"],
                             "volume": x["accumulatedTradingVolume"]})
        except (ValueError, KeyError, TypeError):
            continue
        time.sleep(0.15)
        if (i + 1) % 100 == 0:
            print(f"  Korea: {i + 1}/{len(codes)}", flush=True)
    print(f"  Korea: {len(rows):,} stock-days", flush=True)
    return rows


# ------------------------------------------------------------------ China
def china(codes: dict[str, str], days: list[date]) -> list[dict]:
    rows = []
    n = len(days) + 3
    for i, (yahoo, code) in enumerate(codes.items()):
        r = get("https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_x=/CN_MarketDataService.getKLineData"
                f"?symbol={code}&scale=240&ma=no&datalen={n}")
        if r is None:
            continue
        t = r.text
        try:
            for x in json.loads(t[t.index("(") + 1:t.rindex(")")]):
                rows.append({"yahoo": yahoo, "date": pd.Timestamp(x["day"]).date(), "close": num(x["close"]),
                             "open": num(x["open"]), "high": num(x["high"]), "low": num(x["low"]), "volume": num(x["volume"])})
        except (ValueError, KeyError):
            continue
        time.sleep(0.2)
        if (i + 1) % 200 == 0:
            print(f"  China: {i + 1}/{len(codes)}", flush=True)
    print(f"  China: {len(rows):,} stock-days", flush=True)
    return rows


def merge(rows: list[dict]) -> None:
    if not rows:
        return
    R = pd.DataFrame(rows)
    R["date"] = pd.to_datetime(R.date)
    R = R[R.close > 0].drop_duplicates(["yahoo", "date"], keep="last")
    for k in FIELDS:
        f = DATA / f"intl_{k}.parquet"
        old = pd.read_parquet(f)
        new = R.pivot(index="date", columns="yahoo", values=k)
        new = new.loc[:, [c for c in new.columns if c in old.columns]]
        merged = new.combine_first(old).sort_index()
        merged.to_parquet(f)
    print(f"merged {len(R):,} stock-days into the data files", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=8)
    a = ap.parse_args()
    days = weekdays(a.days)
    w = load_wls()
    old = pd.read_parquet(DATA / "intl_close.parquet")
    recent = old.loc[pd.Timestamp(days[0]):]
    tw_rows = taiwan(days)
    merge(tw_rows)
    kr = {y: s for y, s, e in zip(w.yahoo, w.sym, w.exch) if e in ("KP", "KQ") and isinstance(y, str)}
    merge(korea(kr, days))
    # China: only stocks missing at least one recent weekday that most of the market traded
    cn_all = {y: ("sh" if e == "C1" else "sz") + s for y, s, e in zip(w.yahoo, w.sym, w.exch) if e in ("C1", "C2") and isinstance(y, str)}
    cn_cols = [y for y in cn_all if y in old.columns]
    full = old[cn_cols].loc[pd.Timestamp(days[0]):]
    traded = full.notna().mean(1)
    open_days = traded.index[traded > 0.5]
    need = {y: cn_all[y] for y in cn_cols if full.loc[open_days, y].isna().any() or full.index.max() < pd.Timestamp(days[-1])}
    print(f"  China: {len(need)} of {len(cn_cols)} stocks need recent days", flush=True)
    merge(china(need, days))
    c = pd.read_parquet(DATA / "intl_close.parquet")
    for t in ("2330.TW", "005930.KS", "600519.SS"):
        if t in c:
            print(f"  {t}: last date {c[t].dropna().index.max().date()}")


if __name__ == "__main__":
    main()
