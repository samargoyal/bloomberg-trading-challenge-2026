"""Live screen: apply the tested signals to the latest close across the global WLS universe
(US + mapped international, all in USD) and list candidates for the challenge book.

Primary rank = 12-1 momentum (H1, the signal that survived the tests). Earnings-reaction
(EAR), seasonality and volatility are shown beside it for the team's judgement.

Output: results/screen_<date>.csv (every eligible stock, ranked) and screen_top.json.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import yfinance as yf

from data import DATA, RESULTS, load_wls
from engine import composite, load_panel, validated_mask

MIN_DV = 2e6
N_DETAIL = 40


def ear_detail(p, t, lookback=21, vr_min=3.0):
    days = list(range(t - lookback + 1, t + 1))
    vr = np.vstack([p.V[d] / p.geo_mean_volume(d - 126, d) for d in days])
    ar = p.r[t - lookback + 1:t + 1] - p.rm[t - lookback + 1:t + 1, None]
    vr_f = np.where(np.isfinite(vr), vr, -np.inf)
    j = vr_f.argmax(0)
    cols = np.arange(vr.shape[1])
    best = vr_f[j, cols]
    date = np.array([str(p.dates[days[k]].date()) for k in j], dtype=object)
    hit = best >= vr_min
    return np.where(hit, best, np.nan), np.where(hit, ar[j, cols], np.nan), np.where(hit, date, None)


def details(symbols: list[str]) -> pd.DataFrame:
    rows = []
    for s in symbols:
        rec = {"yahoo": s, "sector": None, "industry": None, "next_earnings": None}
        try:
            tk = yf.Ticker(s)
            info = tk.info
            rec["sector"], rec["industry"] = info.get("sector"), info.get("industry")
            ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            if ts:
                rec["next_earnings"] = str(pd.Timestamp(ts, unit="s").date())
        except Exception as exc:  # rate limits / missing fields: leave blank
            rec["sector"] = None
            print("  detail failed", s, type(exc).__name__)
        rows.append(rec)
        time.sleep(0.3)
    return pd.DataFrame(rows).set_index("yahoo")


def main():
    p = load_panel("global")
    t = p.last
    asof = p.dates[t].date()
    s = p.signals(t, horizon=25)
    m = validated_mask(p, t) & (p.dollar_volume(t) >= MIN_DV)
    vr, ar, edate = ear_detail(p, t)

    wls = load_wls()
    meta = wls.dropna(subset=["yahoo"]).set_index("yahoo")[["bbg", "name", "exch", "weight", "region"]]
    meta = meta[~meta.index.duplicated()]
    alt_f = DATA / "intl_alt_map.csv"
    if alt_f.exists():
        alt = pd.read_csv(alt_f, index_col=0).iloc[:, 0]
        meta = pd.concat([meta, meta.reindex(alt.values).set_axis(alt.index)])
    meta = meta[~meta.index.duplicated()]
    df = pd.DataFrame({
        "yahoo": p.tickers, "eligible": m, "price_usd": p.px[t],
        "adv_usd_m": p.dollar_volume(t) / 1e6,
        "ret_5d": p.P[t] / p.P[t - 5] - 1, "ret_1m": p.P[t] / p.P[t - 21] - 1,
        "mom12_1": s["MOM12_1"], "high52": s["HIGH52"], "ear": s["EAR"], "ear_date": edate, "ear_volx": vr,
        "seas": s["SEAS"], "vol63": s["VOL63"], "beta": s["BETA"],
        "me_blend": composite(s, m, names=("MOM12_1", "EAR")), "composite": composite(s, m),
    }).join(meta, on="yahoo")
    el = df[df.eligible & df.mom12_1.notna()].copy()
    el["mom_rank"] = el["mom12_1"].rank(ascending=False).astype(int)
    el["me_rank"] = el["me_blend"].rank(ascending=False)
    el["comp_rank"] = el["composite"].rank(ascending=False)
    el["vol_pctile"] = el["vol63"].rank(pct=True)
    el = el.sort_values("mom_rank")
    el.drop(columns=["eligible"]).to_csv(RESULTS / f"screen_{asof}.csv", index=False)

    top = el.head(N_DETAIL).copy()
    det = details(top.yahoo.tolist())
    top = top.join(det, on="yahoo")
    top["country"] = top["exch"].map(lambda e: "US" if e in ("UN", "UW", "UQ", "UR", "UA", "UF") else e)
    keep = ["mom_rank", "bbg", "name", "country", "sector", "industry", "price_usd", "adv_usd_m", "mom12_1",
            "ret_1m", "ret_5d", "high52", "ear", "ear_date", "vol63", "beta", "seas", "me_rank", "comp_rank",
            "next_earnings", "weight"]
    out = top[keep].replace({np.nan: None})
    with open(RESULTS / "screen_top.json", "w") as f:
        json.dump({"as_of": str(asof), "eligible": int(len(el)), "rows": out.to_dict("records")}, f, indent=1, default=str)
    pd.set_option("display.width", 250)
    print(f"as of {asof}: {len(el)} eligible ({int((el.region == 'US').sum())} US, {int((el.region == 'INTL').sum())} intl)")
    print(top[["mom_rank", "bbg", "name", "sector", "price_usd", "adv_usd_m", "mom12_1", "ret_1m", "high52", "ear", "ear_date", "vol63", "next_earnings"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
