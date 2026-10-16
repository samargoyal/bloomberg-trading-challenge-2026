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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests

from data import DATA, load_wls

UA = {"User-Agent": "Mozilla/5.0"}
FIELDS = ("close", "open", "high", "low", "volume")
DEADLINE = [0.0]        # wall-clock time after which per-stock downloads stop


def log(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


def parallel(fn, items: dict, label: str, workers: int = 8) -> list[dict]:
    """Run fn(yahoo, code) for many stocks at once, stopping at the time limit."""
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, y, c) for y, c in items.items()]
        for f in as_completed(futs):
            done += 1
            try:
                rows += f.result()
            except Exception:
                pass
            if done % 100 == 0:
                log(f"{label}: {done}/{len(items)}")
            if time.time() > DEADLINE[0]:
                log(f"{label}: time limit reached after {done}/{len(items)} stocks; keeping what was downloaded")
                for g in futs:
                    g.cancel()
                break
    return rows


def num(x) -> float:
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return np.nan


def get(url: str, headers: dict = UA, tries: int = 2, timeout: int = 12) -> requests.Response | None:
    for k in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(1 + k)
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
    a, b = days[0], days[-1]

    def one(yahoo: str, code: str) -> list[dict]:
        r = get(f"https://api.stock.naver.com/chart/domestic/item/{code}/day?startDateTime={a:%Y%m%d}0000&endDateTime={b:%Y%m%d}2359")
        if r is None:
            return []
        try:
            return [{"yahoo": yahoo, "date": pd.Timestamp(x["localDate"]).date(), "close": x["closePrice"],
                     "open": x["openPrice"], "high": x["highPrice"], "low": x["lowPrice"],
                     "volume": x["accumulatedTradingVolume"]} for x in r.json()]
        except (ValueError, KeyError, TypeError):
            return []

    rows = parallel(one, codes, "Korea")
    log(f"Korea: {len(rows):,} stock-days")
    return rows


# ------------------------------------------------------------------ China
def china(codes: dict[str, str], days: list[date]) -> list[dict]:
    n = len(days) + 3

    def one(yahoo: str, code: str) -> list[dict]:
        r = get("https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_x=/CN_MarketDataService.getKLineData"
                f"?symbol={code}&scale=240&ma=no&datalen={n}")
        if r is None:
            return []
        t = r.text
        try:
            return [{"yahoo": yahoo, "date": pd.Timestamp(x["day"]).date(), "close": num(x["close"]),
                     "open": num(x["open"]), "high": num(x["high"]), "low": num(x["low"]), "volume": num(x["volume"])}
                    for x in json.loads(t[t.index("(") + 1:t.rindex(")")])]
        except (ValueError, KeyError):
            return []

    rows = parallel(one, codes, "China", workers=6)
    log(f"China: {len(rows):,} stock-days")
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


def needs(old: pd.DataFrame, cols: list[str], days: list[date]) -> list[str]:
    """Stocks missing at least one recent weekday on which most of their market traded."""
    full = old.reindex(columns=cols).loc[pd.Timestamp(days[0]):]
    if full.empty:
        return cols
    traded = full.notna().mean(1)
    open_days = traded.index[traded > 0.5]
    latest = pd.Timestamp(days[-1])
    return [c for c in cols if full.loc[open_days, c].isna().any() or full[c].last_valid_index() is None
            or full[c].last_valid_index() < min(latest, open_days.max() if len(open_days) else latest)]


def report() -> None:
    c = pd.read_parquet(DATA / "intl_close.parquet")
    w = load_wls()
    for lab, ex in (("Taiwan", ("TT",)), ("Korea", ("KP", "KQ")), ("China", ("C1", "C2"))):
        cols = [y for y, e in zip(w.yahoo, w.exch) if e in ex and isinstance(y, str) and y in c]
        last = c[cols].apply(lambda s: s.last_valid_index())
        top = last.mode().iloc[0]
        log(f"{lab}: latest day {top.date()} for {(last == top).mean():.0%} of {len(cols)} stocks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=15, help="hard time limit for the whole run")
    a = ap.parse_args()
    DEADLINE[0] = time.time() + 60 * a.max_minutes
    days = weekdays(a.days)
    w = load_wls()
    log("Taiwan: exchange daily reports")
    merge(taiwan(days))
    old = pd.read_parquet(DATA / "intl_close.parquet")
    kr_all = {y: s for y, s, e in zip(w.yahoo, w.sym, w.exch) if e in ("KP", "KQ") and isinstance(y, str)}
    kr = {y: kr_all[y] for y in needs(old, [y for y in kr_all if y in old.columns], days)}
    log(f"Korea: {len(kr)} of {len(kr_all)} stocks need recent days")
    if kr and time.time() < DEADLINE[0]:
        merge(korea(kr, days))
    old = pd.read_parquet(DATA / "intl_close.parquet")
    cn_all = {y: ("sh" if e == "C1" else "sz") + s for y, s, e in zip(w.yahoo, w.sym, w.exch) if e in ("C1", "C2") and isinstance(y, str)}
    cn = {y: cn_all[y] for y in needs(old, [y for y in cn_all if y in old.columns], days)}
    log(f"China: {len(cn)} of {len(cn_all)} stocks need recent days")
    if cn and time.time() < DEADLINE[0]:
        merge(china(cn, days))
    report()


if __name__ == "__main__":
    main()
