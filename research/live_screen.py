"""Live near-close screen for the Jump Engine.

Run about 20-30 minutes before a market closes (times in IST):
    Taiwan TW ~10:30 | Korea KR, Japan JP ~11:30 | China CN ~12:00 | Hong Kong HK ~13:00
    India IN ~15:00 | Saudi SA ~17:00 | Europe EU ~20:30 (21:30 from 26 Oct)
It downloads today's prices for that market, computes the same features as the backtest, scores
every stock up >= 5% with the final model, and lists the stocks to BUY (score >= threshold), up to
the slots still free today (5 per day, 20% each). Sell everything at the next morning's open.

Usage:  python research/live_screen.py CN --value 1050000
        python research/live_screen.py TW KR JP --value 1050000
Run research/update_data.py first each morning.
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

import run_jump_engine as rje
import run_jump_engine_v5 as v5
from data import DATA, RESULTS, load_wls
from engine import Panel

AFTER_CN = {"HK", "IN", "SA", "EU", "OTHER"}
CODES = {"CN": ["CN10", "CN20"]}
HIST = 420


def ticker_markets() -> pd.DataFrame:
    wls = load_wls()
    rows = [(y, b, n, e) for y, b, n, e in zip(wls.yahoo, wls.bbg, wls.name, wls.exch) if isinstance(y, str)]
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    meta = {y: (b, n, e) for y, b, n, e in rows}
    for a, y in alt.items():
        if y in meta:
            rows.append((a, *meta[y]))
    mm = pd.read_csv(DATA / "missing_map.csv").dropna(subset=["yahoo"])
    rows += list(zip(mm.yahoo, mm.bbg, mm.name, mm.exch))
    T = pd.DataFrame(rows, columns=["yahoo", "bbg", "name", "exch"]).drop_duplicates("yahoo").set_index("yahoo")
    T["market"] = [rje.market_of(e, y.split(".")[0]) for y, e in zip(T.index, T.exch)]
    return T


def load_frames():
    out = {}
    for k in ("close", "volume", "open", "high", "low"):
        parts = []
        for src in ("us", "intl", "missing"):
            f = DATA / f"{src}_{k}.parquet"
            if f.exists():
                x = pd.read_parquet(f)
                parts.append(x.iloc[-HIST:])
        f = pd.concat(parts, axis=1)
        out[k] = f.loc[:, ~f.columns.duplicated()]
    return out


def live_bars(tickers: list[str], today: pd.Timestamp) -> dict:
    got = {k: {} for k in ("close", "volume", "open", "high", "low")}
    for i in range(0, len(tickers), 200):
        d = yf.download(tickers[i:i + 200], period="5d", interval="1d", auto_adjust=False, progress=False,
                        threads=True, group_by="column")
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        if today not in d.index:
            continue
        row = d.loc[today]
        for k, K in (("close", "Close"), ("volume", "Volume"), ("open", "Open"), ("high", "High"), ("low", "Low")):
            got[k].update(row[K].dropna().to_dict())
    return got


def terminal_bars(path: str, T: pd.DataFrame) -> dict:
    """Read a Bloomberg export. Ticker column must hold WLS tickers like '600519 C1 Equity'."""
    X = pd.read_excel(path) if str(path).lower().endswith(("xlsx", "xls")) else pd.read_csv(path)
    X.columns = [str(c).strip().lower() for c in X.columns]
    pick = lambda *names: next(c for c in X.columns if any(n in c for n in names))
    tk, op, hi, lo, la, vo = (pick("ticker"), pick("open"), pick("high"), pick("low"),
                              pick("last", "px_last", "price"), pick("volume"))
    by_bbg = {b.upper(): y for y, b in zip(T.index, T.bbg)}
    out = {k: {} for k in ("close", "volume", "open", "high", "low")}
    for _, r in X.iterrows():
        b = str(r[tk]).strip().upper()
        b = b if b.endswith(" EQUITY") else b + " EQUITY"
        y = by_bbg.get(b)
        if y is None:
            continue
        for k, c in (("close", la), ("open", op), ("high", hi), ("low", lo), ("volume", vo)):
            v = pd.to_numeric(r[c], errors="coerce")
            if pd.notna(v):
                out[k][y] = float(v)
    return out


def print_fillers(a, spent: float, size: float) -> None:
    """Invest leftover cash in the largest Hong Kong WLS stocks (open until ~13:30 IST, sold at the
    next Hong Kong open), so the portfolio is fully invested, e.g. for the 16 Oct deadline."""
    if a.cash is None:
        print("\n--fill needs --cash <uninvested cash in TMSG now>")
        return
    left = a.cash - spent
    print(f"\nCash now ${a.cash:,.0f}; after the buys above ${left:,.0f}.")
    if left < 0.01 * a.value:
        print("Nothing to fill: the portfolio is (almost) fully invested.")
        return
    wls = load_wls()
    hk = wls[wls.exch == "HK"].sort_values("weight", ascending=False).head(8)
    orders = []
    for bbg, name in zip(hk.bbg, hk.name):
        if left < 0.01 * a.value:
            break
        amt = min(size, left - 2000)
        if amt <= 0:
            break
        orders.append((bbg, name, amt))
        left -= amt
    print("FILLER ORDERS: buy in TMSG before 13:20 IST (Hong Kong closes ~13:30 IST); "
          "sell them at the next Hong Kong open like every other position:")
    for bbg, name, amt in orders:
        print(f"   {bbg:18s} {str(name)[:30]:30s} ${amt:,.0f}")
    print(f"Cash left after fillers: about ${left:,.0f} (TMSG buys whole shares and needs cash >= 0).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="+", help="TW KR JP CN HK IN SA EU OTHER IN_OTHER_ASIA")
    ap.add_argument("--value", type=float, default=1_000_000, help="current portfolio value in USD")
    ap.add_argument("--date", default=str(date.today()))
    ap.add_argument("--file", help="Terminal export (xlsx/csv) with Ticker, Open, High, Low, Last Price, Volume")
    ap.add_argument("--offline", action="store_true", help="use stored data only (testing a past date)")
    ap.add_argument("--live", action="store_true", help="real-time prices from the exchange feeds (TW, KR, CN); buy locked stocks only")
    ap.add_argument("--dry", action="store_true", help="show picks without using today's slots")
    ap.add_argument("--fill", action="store_true",
                    help="after the picks, print Hong Kong mega-cap orders that invest the remaining cash (needs --cash)")
    ap.add_argument("--cash", type=float, help="uninvested cash in TMSG right now, USD (for --fill)")
    a = ap.parse_args()
    today = pd.Timestamp(a.date)
    want = sum((CODES.get(m, [m]) for m in a.markets), [])
    T = ticker_markets()
    need = list(T.index[T.market.isin(want)])
    if any(m in AFTER_CN for m in want):
        need += list(T.index[T.market.isin(["CN10", "CN20"])])
    need = sorted(set(need))
    quotes = pd.DataFrame()
    if a.live:
        import live_locks as LL
        bars = {k: {} for k in ("close", "volume", "open", "high", "low")}
        for m in a.markets:
            if m not in ("TW", "KR", "CN"):
                print(f"--live supports TW, KR, CN only; skipping {m}")
                continue
            U = LL.universe(m)
            print(f"fetching live quotes for {len(U)} {m} stocks ...", flush=True)
            Q = {"CN": LL.quotes_cn, "TW": LL.quotes_tw, "KR": LL.quotes_kr}[m](list(U.feed))
            Q = U[["yahoo", "feed", "board"]].merge(Q, on="feed")
            quotes = pd.concat([quotes, Q], ignore_index=True)
        for _, q in quotes.iterrows():
            if q.price == q.price and q.price > 0:
                bars["close"][q.yahoo], bars["open"][q.yahoo] = q.price, q.open
                bars["high"][q.yahoo], bars["low"][q.yahoo] = q.high, q.low
                bars["volume"][q.yahoo] = q.volume
    elif a.offline:
        bars = {k: {} for k in ("close", "volume", "open", "high", "low")}
    elif a.file:
        bars = terminal_bars(a.file, T)
    else:
        print(f"downloading today's prices for {len(need)} stocks ...", flush=True)
        bars = live_bars(need, today)
    print(f"today's bars supplied for {len(bars['close'])} stocks", flush=True)

    F = load_frames()
    if len(quotes):                                  # history may lag a day: use the live previous close
        prev_rows = F["close"].index[F["close"].index < today]
        if len(prev_rows):
            prevd = prev_rows[-1]
            fixed = 0
            for _, q in quotes.iterrows():
                if q.yahoo in F["close"].columns and q.prev_close == q.prev_close and q.prev_close > 0:
                    old_c = F["close"].at[prevd, q.yahoo]
                    if not (old_c == old_c) or abs(old_c / q.prev_close - 1) > 0.002:
                        F["close"].at[prevd, q.yahoo] = q.prev_close
                        fixed += 1
            if fixed:
                print(f"filled yesterday's close from the live feed for {fixed} stocks", flush=True)
    for k in F:
        F[k] = F[k].reindex(F[k].index.union([today]))
        s = pd.Series(bars[k])
        F[k].loc[today, s.index.intersection(F[k].columns)] = s.reindex(s.index.intersection(F[k].columns)).values
    bench = pd.read_parquet(DATA / "bench_close.parquet")["SPY"]
    cal = bench.dropna().index[-HIST:].union([today])
    market = bench.reindex(bench.index.union(cal)).ffill().reindex(cal)
    fx = pd.read_parquet(DATA / "fx.parquet")
    wls = load_wls()
    ccy = dict(zip(wls.yahoo, wls.ccy))
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    for x, y in alt.items():
        ccy[x] = ccy.get(y)
    mm = pd.read_csv(DATA / "missing_map.csv").dropna(subset=["yahoo"])
    for y, e in zip(mm.yahoo, mm.exch):
        ccy[y] = "SAR" if e == "AB" else "INR"
    us_cols = set(pd.read_parquet(DATA / "us_close.parquet").columns)
    cols = [c for c in F["close"].columns if c in us_cols or ccy.get(c) in fx.columns]
    cc = pd.Series({c: ("USD" if c in us_cols else ccy[c]) for c in cols})
    C = F["close"][cols].reindex(F["close"].index.union(cal)).ffill(limit=3).reindex(cal)
    p = Panel(C, F["volume"][cols].reindex(cal), market, fx=fx, ccy=cc)
    p.is_us = (cc.reindex(p.tickers) == "USD").values

    rje.LOCAL_CLOSE = F["close"]                     # limit detection on the same (live) local prices
    D, _ = rje.build_dataset(p)
    D = D[(D.date == today) & D.market.isin(want)].reset_index(drop=True)
    if D.empty:
        print("no stock in these markets is up >= 5% today (or today's prices are not available yet).")
        return
    v5.OVERRIDE = {k: F[k] for k in ("close", "open", "high", "low")}
    D = v5.add_features_targets(D, p.dates)
    bundle = joblib.load(RESULTS / "final_model.joblib")
    D["score"] = bundle["model"].predict(D[bundle["features"]].values)
    cfg = json.load(open(RESULTS / "final_threshold.json"))
    state_f = RESULTS / f"live_slots_{today.date()}.json"
    state = json.load(open(state_f)) if state_f.exists() else {"bought": []}
    held = [b["bbg"] if isinstance(b, dict) else b for b in state["bought"]]
    free = cfg["slots"] - len(held)
    D = D.join(T[["bbg", "name"]], on="ticker").sort_values("score", ascending=False)
    D["buy"] = False
    ok = (D.score >= cfg["threshold"]) & ~D.bbg.isin(held)
    if a.live:                                       # backtested live rule: locked at the limit right now
        ok &= D.at_limit == 1
        q = quotes.set_index("yahoo")
        fxl = pd.read_parquet(DATA / "fx.parquet").ffill().iloc[-1]
        cur = {"TW": "TWD", "KR": "KRW", "CN10": "CNY", "CN20": "CNY"}
        D["queue_$M"] = [
            (q.at[t, "bid1_size"] * q.at[t, "bid1"] / fxl[cur[m]] / 1e6) if t in q.index and m in cur and q.at[t, "bid1"] >= q.at[t, "price"] - 1e-9 else np.nan
            for t, m in zip(D.ticker, D.market)]
    picks = D[ok].head(max(free, 0))
    D.loc[picks.index, "buy"] = True
    size = cfg["weight"] * a.value
    pd.set_option("display.width", 220)
    cols_show = ["bbg", "name", "market", "r0", "at_limit", "oneword", "score", "buy"] + (["queue_$M"] if a.live else [])
    show = D[cols_show].head(25).copy()
    if a.live:
        show["queue_$M"] = show["queue_$M"].round(1)
    show["r0"] = (100 * show.r0).round(1)
    show["score"] = (100 * show.score).round(2)
    print(f"\n{today.date()}  markets {a.markets}  threshold {100 * cfg['threshold']:.2f}%  free slots {free}")
    print(show.rename(columns={"r0": "today_%", "score": "expected_%"}).to_string(index=False))
    if len(picks):
        print(f"\nBUY NOW (each ${size:,.0f}, ticker exactly as in WLS), then SELL at the next open:")
        for _, r in picks.iterrows():
            print(f"   {r.bbg:22s} {str(r['name'])[:32]:32s} expected next-open gain {100 * r.score:+.1f}%")
        if not a.dry:
            state["bought"] += [{"bbg": b, "market": "/".join(a.markets)} for b in picks.bbg]
            json.dump(state, open(state_f, "w"), indent=1)
        print("After this market closes, enter SELL orders for these: they fill at the next opening price.")
    else:
        print("\nNo buy: nothing clears the threshold (or no free slots).")
    if a.fill:
        print_fillers(a, len(picks) * size, size)


if __name__ == "__main__":
    main()
