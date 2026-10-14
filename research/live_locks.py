"""Live limit-lock screener (real-time prices) for Taiwan, Korea and China.

Run about 5-10 minutes before each market's closing auction (IST):
    Taiwan  TW  ~10:45   (closing auction from 10:55, close 11:00)
    Korea   KR  ~11:40   (closing auction from 11:50, close 12:00)
    China   CN  ~12:15   (closing auction from 12:27, close 12:30)
It pulls LIVE quotes (TWSE for Taiwan, Naver for Korea, Sina for China), keeps WLS stocks locked at
their daily limit right now, scores them with the timing-honest model (history to yesterday + today's
open only), and prints what to BUY, up to the day's free slots (5 per day, 20% of portfolio each).
Sell every position at the next opening: enter the sell after that market has closed.

Usage:
    python research/live_locks.py CN --value 1050000
    python research/live_locks.py TW --value 1050000 --dry      (show only, do not use slots)
Each run also saves a snapshot of all locked stocks to results/live_snapshots/ for later checks.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import requests

from data import DATA, RESULTS, load_wls
from run_jump_engine import limit_size

IST = timezone(timedelta(hours=5, minutes=30))
UA = {"User-Agent": "Mozilla/5.0"}
SNAP = RESULTS / "live_snapshots"
MIN_ADV_USD = 1e6
SUBMIT_BY = {"TW": "10:55", "KR": "11:50", "CN": "12:25"}


# ---------------------------------------------------------------- universe
def universe(market: str) -> pd.DataFrame:
    w = load_wls()
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    rows = []
    if market == "TW":
        alt_inv = {v: k for k, v in alt.items()}
        for b, n, s, y in zip(w.bbg, w.name, w.sym, w.yahoo):
            if not isinstance(y, str) or not y.endswith(".TW"):
                continue
            yy = alt_inv.get(y, y)                         # TPEx listings live under .TWO
            feed = ("otc_" if yy.endswith(".TWO") else "tse_") + s + ".tw"
            rows.append((b, n, yy, feed, "TW"))
    elif market == "KR":
        for b, n, s, y, e in zip(w.bbg, w.name, w.sym, w.yahoo, w.exch):
            if e in ("KP", "KQ") and isinstance(y, str):
                rows.append((b, n, y, s, "KR"))
    elif market == "CN":
        for b, n, s, y, e in zip(w.bbg, w.name, w.sym, w.yahoo, w.exch):
            if e in ("C1", "C2") and isinstance(y, str):
                board = "CN20" if s.startswith(("688", "300", "301")) else "CN10"
                rows.append((b, n, y, ("sh" if e == "C1" else "sz") + s, board))
    U = pd.DataFrame(rows, columns=["bbg", "name", "yahoo", "feed", "board"]).drop_duplicates("yahoo")
    return U


# ---------------------------------------------------------------- live quotes
def get(url: str, headers: dict, tries: int = 4, timeout: int = 30) -> requests.Response:
    """GET with retries: slow or flaky connections are common at the busiest minutes."""
    for k in range(tries):
        try:
            return requests.get(url, headers=headers, timeout=timeout)
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(2 + 2 * k)


def fnum(x) -> float:
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return math.nan


def quotes_cn(codes: list[str]) -> pd.DataFrame:
    out = []
    for i in range(0, len(codes), 300):
        r = get("https://hq.sinajs.cn/list=" + ",".join(codes[i:i + 300]),
                headers={**UA, "Referer": "https://finance.sina.com.cn"})
        r.encoding = "gbk"
        for line in r.text.strip().split("\n"):
            if '="' not in line:
                continue
            code = line.split("hq_str_")[1].split("=")[0]
            f = line.split('="')[1].rstrip('";').split(",")
            if len(f) < 32 or fnum(f[2]) != fnum(f[2]):
                continue
            out.append({"feed": code, "open": fnum(f[1]), "prev_close": fnum(f[2]), "price": fnum(f[3]),
                        "high": fnum(f[4]), "low": fnum(f[5]), "bid1": fnum(f[11]), "bid1_size": fnum(f[10]),
                        "ask1": fnum(f[21]), "ask1_size": fnum(f[20]), "volume": fnum(f[8]), "time": f[31], "date": f[30]})
        time.sleep(0.3)
    return pd.DataFrame(out)


def quotes_tw(chans: list[str]) -> pd.DataFrame:
    out = []
    hdr = {**UA, "Referer": "https://mis.twse.com.tw/stock/index.jsp"}
    for i in range(0, len(chans), 80):
        url = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp?json=1&delay=0&ex_ch=" + "|".join(chans[i:i + 80])
        try:
            js = get(url, headers=hdr).json()
        except ValueError:
            time.sleep(2)
            continue
        for m in js.get("msgArray", []):
            first = lambda s: fnum(str(s).split("_")[0]) if s else math.nan
            price = fnum(m.get("z"))
            if price != price:
                price = fnum(m.get("pz"))
            out.append({"feed": f"{m.get('ex')}_{m.get('c')}.tw", "open": fnum(m.get("o")), "prev_close": fnum(m.get("y")),
                        "price": price, "high": fnum(m.get("h")), "low": fnum(m.get("l")),
                        "limit_up": fnum(m.get("u")), "bid1": first(m.get("b")), "bid1_size": first(m.get("g")) * 1000,
                        "ask1": first(m.get("a")), "ask1_size": first(m.get("f")) * 1000,
                        "volume": fnum(m.get("v")) * 1000, "time": m.get("t"), "date": m.get("d")})
        time.sleep(0.5)
    return pd.DataFrame(out)


def quotes_kr(codes: list[str]) -> pd.DataFrame:
    out = []
    for i in range(0, len(codes), 60):
        js = get("https://polling.finance.naver.com/api/realtime/domestic/stock/" + ",".join(codes[i:i + 60]),
                 headers=UA).json()
        for d in js.get("datas", []):
            price = fnum(d.get("closePriceRaw"))
            chg = fnum(d.get("compareToPreviousClosePriceRaw"))
            code = (d.get("compareToPreviousPrice") or {}).get("code")
            sign = -1 if code in ("4", "5") else 1
            out.append({"feed": d.get("itemCode"), "open": fnum(d.get("openPriceRaw")), "prev_close": price - sign * chg,
                        "price": price, "high": fnum(d.get("highPriceRaw")), "low": fnum(d.get("lowPriceRaw")),
                        "naver_upper_limit": code == "1", "bid1": math.nan, "bid1_size": math.nan,
                        "volume": fnum(d.get("accumulatedTradingVolumeRaw")),
                        "ask1": math.nan, "ask1_size": math.nan, "time": d.get("localTradedAt", "")[11:19],
                        "date": d.get("localTradedAt", "")[:10]})
        time.sleep(0.3)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- limit prices
def kr_tick(p: float) -> float:
    for hi, t in ((2000, 1), (5000, 5), (20000, 10), (50000, 50), (200000, 100), (500000, 500)):
        if p < hi:
            return t
    return 1000


def limit_price(board: str, sym: str, pc: float, today: pd.Timestamp, tw_official: float = math.nan) -> float:
    lim = limit_size(board, sym, today)
    if board == "TW" and tw_official == tw_official:
        return tw_official
    if board in ("CN10", "CN20"):
        return math.floor(pc * (1 + lim) * 100 + 0.5 + 1e-9) / 100
    if board == "KR":
        raw = pc * (1 + lim)
        t = kr_tick(raw)
        return math.floor(raw / t + 1e-9) * t
    return pc * (1 + lim)


# ---------------------------------------------------------------- features (must match honest_engine.build)
def history(cols: list[str]):
    load = lambda k: pd.read_parquet(DATA / f"intl_{k}.parquet", columns=None).reindex(columns=cols)
    C, V = load("close"), load("volume")
    return C.iloc[-400:], V.iloc[-400:]


def features(U: pd.DataFrame, Q: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    w = load_wls()
    ccy = dict(zip(w.yahoo, w.ccy))
    fx = pd.read_parquet(DATA / "fx.parquet").ffill().iloc[-1]
    C, V = history(list(U.yahoo))
    X = U.merge(Q, on="feed", how="inner")
    rows, locked_yday = [], {}
    for _, r in X.iterrows():
        t, b, sym = r.yahoo, r.board, r.yahoo.split(".")[0]
        c = C[t].dropna() if t in C else pd.Series(dtype=float)
        v = V[t].reindex(c.index) if t in V else pd.Series(dtype=float)
        c = c[c.index < today]
        v = v[v.index < today]
        if len(c) and abs(c.iloc[-1] / r.prev_close - 1) > 0.002 and r.prev_close > 0:
            c.loc[today - pd.Timedelta(days=1)] = r.prev_close          # history lags: use the live previous close
            v.loc[today - pd.Timedelta(days=1)] = np.nan
            c, v = c.sort_index(), v.sort_index()
        if len(c) < 70:
            continue
        lim = np.array([limit_size(b, sym, d) for d in c.index])
        tol = 0.005 if b == "KR" else 0.003
        lockd = (c >= c.shift(1) * (1 + lim - tol)).values
        s = 0
        for x in lockd[::-1]:
            if not x:
                break
            s += 1
        locked_yday[t] = bool(lockd[-1])
        rr = c.pct_change(fill_method=None)
        lv = np.log(v.where(v > 0))
        fxr = fx.get(ccy.get(t), np.nan) if ccy.get(t) else np.nan
        dv = (c * v / fxr)
        adv = float(np.exp(np.log(dv.where(dv > 0)).tail(63).mean()))
        lp = limit_price(b, sym, r.prev_close, today, r.get("limit_up", math.nan))
        tick = 0.01 if b.startswith("CN") else (kr_tick(lp) if b == "KR" else 0.0)
        locked_now = (r.price >= lp - tick / 2 - 1e-9) if b != "KR" else (r.naver_upper_limit or r.price >= lp - 1e-9)
        if b.startswith("CN") or b == "TW":
            locked_now = locked_now and (r.ask1_size == 0 or r.ask1 != r.ask1 or r.ask1 <= 0 or r.ask1 >= lp)
        rows.append({
            "bbg": r.bbg, "name": r["name"], "yahoo": t, "market": b, "board": {"TW": 0, "KR": 1, "CN10": 2, "CN20": 3}[b],
            "price": r.price, "limit_price": lp, "locked_now": bool(locked_now),
            "queue_shares": r.bid1_size if r.bid1 == r.bid1 and abs(r.bid1 - lp) < max(tick, 1e-6) else np.nan,
            "opened_at_limit": float(r.open >= r.prev_close * (1 + limit_size(b, sym, today) - tol)),
            "gap": r.open / r.prev_close - 1, "streak_before": s,
            "ret5": c.iloc[-1] / c.iloc[-6] - 1, "ret21": c.iloc[-1] / c.iloc[-22] - 1, "ret63": c.iloc[-1] / c.iloc[-64] - 1,
            "vol20": rr.tail(20).std(), "volratio_prev": float(lv.iloc[-1] - lv.tail(20).mean()) if len(lv.dropna()) else np.nan,
            "logpx": math.log(c.iloc[-1]), "logadv": math.log(adv) if adv == adv and adv > 0 else np.nan, "adv_usd": adv,
            "high52": c.iloc[-1] / c.tail(252).max(), "dow": today.dayofweek, "fx": fxr, "quote_time": r.time,
        })
    F = pd.DataFrame(rows)
    if F.empty:
        return F
    for b in F.market.unique():
        names = [t for t in locked_yday if t in set(F.loc[F.market == b, "yahoo"])]
        F.loc[F.market == b, "heat_prev"] = np.mean([locked_yday[t] for t in names]) if names else np.nan
    F["queue_usd"] = F.queue_shares * F.limit_price / F.fx
    return F


# ---------------------------------------------------------------- slots
def slots_file(day: str):
    return RESULTS / f"live_slots_{day}.json"


def previous_buys(day: str) -> tuple[str | None, list]:
    files = sorted(p for p in RESULTS.glob("live_slots_*.json") if p.stem[-10:] < day)
    if not files:
        return None, []
    return files[-1].stem[-10:], json.load(open(files[-1]))["bought"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["TW", "KR", "CN"])
    ap.add_argument("--value", type=float, default=1_000_000, help="current portfolio value, USD")
    ap.add_argument("--dry", action="store_true", help="show picks without using today's slots")
    a = ap.parse_args()
    now = datetime.now(IST)
    day = now.strftime("%Y-%m-%d")
    today = pd.Timestamp(day)
    M = joblib.load(RESULTS / "honest_model.joblib")
    U = universe(a.market)
    fetch = {"CN": quotes_cn, "TW": quotes_tw, "KR": quotes_kr}[a.market]
    print(f"{now:%Y-%m-%d %H:%M} IST  {a.market}: fetching live quotes for {len(U)} WLS stocks ...", flush=True)
    Q = fetch(list(U.feed))
    if Q.empty:
        print("No live quotes returned. Check the internet connection, or use the Terminal manually.")
        return
    qdate = str(Q["date"].mode().iloc[0]).replace("/", "-")
    if len(qdate) == 8 and qdate.isdigit():
        qdate = f"{qdate[:4]}-{qdate[4:6]}-{qdate[6:]}"
    if qdate != day:
        print(f"WARNING: quotes are dated {qdate}, not today ({day}). The market may be closed today.")
    F = features(U, Q, today)
    if F.empty or not F.locked_now.any():
        print("No WLS stock is locked at its limit right now.")
        return
    L = F[F.locked_now & (F.adv_usd >= MIN_ADV_USD)].copy()
    L["expected_gain"] = M["reg"].predict(L[M["features"]].values)
    L["p_hold"] = M["clf"].predict_proba(L[M["features"]].values)[:, 1]
    L = L.sort_values("expected_gain", ascending=False)
    ok = L.expected_gain >= M["threshold"]
    if M.get("need_hold"):
        ok &= L.p_hold >= M["need_hold"]
    L["qualifies"] = ok
    SNAP.mkdir(exist_ok=True)
    F.merge(L[["yahoo", "expected_gain", "p_hold", "qualifies"]], on="yahoo", how="left") \
        .to_csv(SNAP / f"{day}_{a.market}_{now:%H%M}.csv", index=False)

    state = json.load(open(slots_file(day))) if slots_file(day).exists() else {"bought": []}
    free = 5 - len(state["bought"])
    size = 0.2 * a.value
    picks = L[L.qualifies & ~L.bbg.isin([b["bbg"] for b in state["bought"]])].head(max(free, 0))
    pd.set_option("display.width", 230)
    show = L[["bbg", "name", "market", "streak_before", "opened_at_limit", "queue_usd", "p_hold", "expected_gain", "qualifies"]].head(20).copy()
    show["queue_usd"] = (show.queue_usd / 1e6).round(1)
    show["p_hold"] = (100 * show.p_hold).round(0)
    show["expected_gain"] = (100 * show.expected_gain).round(2)
    print(f"\nLocked now: {len(F[F.locked_now])} stocks ({len(L)} liquid). Cutoff {100 * M['threshold']:.2f}%"
          + (f", lock-hold >= {100 * M['need_hold']:.0f}%" if M.get("need_hold") else "") + f". Free slots today: {free}")
    print(show.rename(columns={"streak_before": "days_locked_before", "opened_at_limit": "opened_locked",
                               "queue_usd": "queue_$M", "p_hold": "hold_%", "expected_gain": "exp_gain_%"}).to_string(index=False))
    if len(picks):
        print(f"\nBUY NOW in TMSG, before {SUBMIT_BY[a.market]} IST (ticker exactly as shown, ${size:,.0f} each):")
        for _, r in picks.iterrows():
            q = f"queue ${r.queue_usd / 1e6:.1f}M" if r.queue_usd == r.queue_usd else "queue n/a"
            warn = "  <- small queue, check it is still locked" if r.queue_usd == r.queue_usd and r.queue_usd < size else ""
            print(f"   {r.bbg:20s} {str(r['name'])[:30]:30s} expected {100 * r.expected_gain:+.1f}%  hold {100 * r.p_hold:.0f}%  {q}{warn}")
        if not a.dry:
            state["bought"] += [{"bbg": r.bbg, "market": a.market, "time": f"{now:%H:%M}"} for _, r in picks.iterrows()]
            json.dump(state, open(slots_file(day), "w"), indent=1)
        print("\nAfter this market closes, enter SELL orders for these: they fill at the next opening price.")
    else:
        print("\nNo buy: nothing qualifies right now" + (" (no free slots)." if free <= 0 else "."))
    pday, pbuys = previous_buys(day)
    if pbuys:
        print(f"\nReminder: positions bought on {pday} should already have sell orders: "
              + ", ".join(b["bbg"] for b in pbuys))


if __name__ == "__main__":
    main()
