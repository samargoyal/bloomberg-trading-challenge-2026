"""Fill tracker: compare our real TMSG fills with the limit prices the backtest assumes.

Keep one row per Jump Engine trade in results/my_trades.csv (the file is created on first run):
    date        trading day you bought (YYYY-MM-DD, the exchange's local date)
    ticker      WLS ticker exactly as in TMSG, e.g. 6269 TT Equity
    amount_usd  dollars invested
    buy_price   fill price shown in TMSG (local currency)
    sell_price  price you sold at, at the next open (local currency; leave empty until sold)

Run:  python research/fill_tracker.py
It prints, per trade and overall: the limit price that day, how far our fill was from it
(slippage; the stress tests show the edge disappears at about +2%), the realised return,
and what the backtest would have earned (limit price -> next open).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from data import DATA, RESULTS, load_wls
from live_locks import kr_tick
from run_jump_engine import limit_size, market_of

LOG = RESULTS / "my_trades.csv"
COST = 0.003


def tw_tick(p: float) -> float:
    for hi, t in ((10, 0.01), (50, 0.05), (100, 0.1), (500, 0.5), (1000, 1.0)):
        if p < hi:
            return t
    return 5.0


def limit_px(market: str, sym: str, pc: float, d: pd.Timestamp) -> float:
    raw = pc * (1 + limit_size(market, sym, d))
    if market.startswith("CN"):
        return math.floor(raw * 100 + 0.5 + 1e-9) / 100
    if market == "TW":
        t = tw_tick(raw)
        return math.floor(raw / t + 1e-9) * t
    if market == "KR":
        t = kr_tick(raw)
        return math.floor(raw / t + 1e-9) * t
    return raw


def main():
    if not LOG.exists():
        pd.DataFrame(columns=["date", "ticker", "amount_usd", "buy_price", "sell_price"]).to_csv(LOG, index=False)
        print(f"Created {LOG}. Add one row per trade, then run this again.")
        return
    T = pd.read_csv(LOG)
    if T.empty:
        print(f"{LOG} has no trades yet.")
        return
    w = load_wls()
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    inv = {v: k for k, v in alt.items()}
    yahoo = {b.upper(): inv.get(y, y) for b, y in zip(w.bbg, w.yahoo) if isinstance(y, str)}
    exch = {b.upper(): e for b, e in zip(w.bbg, w.exch)}
    C = pd.read_parquet(DATA / "intl_close.parquet")
    O = pd.read_parquet(DATA / "intl_open.parquet")
    rows = []
    for _, r in T.iterrows():
        b = str(r.ticker).strip().upper()
        b = b if b.endswith(" EQUITY") else b + " EQUITY"
        y, e = yahoo.get(b), exch.get(b, "")
        d = pd.Timestamp(r.date)
        rec = {"date": d.date(), "ticker": b, "amount_usd": r.amount_usd, "buy_price": r.buy_price, "sell_price": r.sell_price}
        if y and y in C:
            c = C[y].dropna()
            o = O[y].reindex(c.index)
            prev = c[c.index < d]
            nxt = o[o.index > d].dropna()
            if len(prev):
                mkt = market_of(e, y.split(".")[0])
                lp = limit_px(mkt, y.split(".")[0], prev.iloc[-1], d)
                rec["limit_price"] = lp
                rec["slippage_%"] = 100 * (r.buy_price / lp - 1)
                if len(nxt):
                    rec["backtest_trade_%"] = 100 * (nxt.iloc[0] / lp - 1 - 2 * COST)
                    rec["next_open"] = nxt.iloc[0]
        if pd.notna(r.sell_price) and r.buy_price > 0:
            rec["realised_trade_%"] = 100 * (r.sell_price / r.buy_price - 1 - 2 * COST)
            rec["realised_usd"] = r.amount_usd * (r.sell_price / r.buy_price - 1 - 2 * COST)
        rows.append(rec)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(R.round(3).to_string(index=False))
    done = R.dropna(subset=["realised_trade_%"]) if "realised_trade_%" in R else R.iloc[0:0]
    print(f"\nTrades logged: {len(R)}, closed: {len(done)}")
    if "slippage_%" in R:
        s = R["slippage_%"].dropna()
        print(f"Average slippage vs limit price: {s.mean():+.2f}%  (0% expected; the edge is gone at about +2%)")
    if len(done):
        print(f"Realised: win rate {(done['realised_trade_%'] > 0).mean():.0%}, average {done['realised_trade_%'].mean():+.2f}% per trade, "
              f"total ${done['realised_usd'].sum():,.0f}")
        if "backtest_trade_%" in done:
            print(f"Backtest on the same trades: average {done['backtest_trade_%'].mean():+.2f}% per trade (backtest overall: +2.1%)")


if __name__ == "__main__":
    main()
