"""Record live quotes for every WLS stock in a market every few minutes until its close.
Builds our own intraday history to keep measuring the timing risk (locks breaking before the close).

Default windows (IST):  TW 10:00-11:05 | KR 11:00-12:05 | CN 11:30-12:35
Saves one CSV per snapshot under results/intraday_live/<market>/<date>/<HHMM>.csv

Usage:  python research/record_intraday.py TW KR CN          (runs until the last close, then exits)
        python research/record_intraday.py CN --every 120
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone

from data import RESULTS
import live_locks as LL

IST = timezone(timedelta(hours=5, minutes=30))
WINDOW = {"TW": ("10:00", "11:05"), "KR": ("11:00", "12:05"), "CN": ("11:30", "12:35")}
FETCH = {"CN": LL.quotes_cn, "TW": LL.quotes_tw, "KR": LL.quotes_kr}


def hm(s: str, now: datetime) -> datetime:
    h, m = map(int, s.split(":"))
    return now.replace(hour=h, minute=m, second=0, microsecond=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="+", choices=list(WINDOW))
    ap.add_argument("--every", type=int, default=300, help="seconds between snapshots")
    a = ap.parse_args()
    feeds = {m: list(LL.universe(m).feed) for m in a.markets}
    while True:
        now = datetime.now(IST)
        active = [m for m in a.markets if hm(WINDOW[m][0], now) <= now <= hm(WINDOW[m][1], now)]
        if not active and now > max(hm(WINDOW[m][1], now) for m in a.markets):
            print("all windows over; done")
            return
        for m in active:
            try:
                Q = FETCH[m](feeds[m])
            except Exception as exc:                 # keep recording even if one round fails
                print(f"{now:%H:%M} {m}: fetch failed ({exc})", flush=True)
                continue
            d = RESULTS / "intraday_live" / m / f"{now:%Y-%m-%d}"
            d.mkdir(parents=True, exist_ok=True)
            Q.assign(snapshot_ist=f"{now:%H:%M:%S}").to_csv(d / f"{now:%H%M}.csv", index=False)
            print(f"{now:%H:%M} {m}: saved {len(Q)} quotes", flush=True)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
