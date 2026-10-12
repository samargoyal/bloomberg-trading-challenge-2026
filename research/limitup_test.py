"""Hypothesis: the 2025 winners chased Chinese A-share limit-up streaks.

Daily price limits: main board +/-10%, ChiNext (300/301) since 24 Aug 2020 and STAR (688)
+/-20%. A "limit-up close" is a close within 0.3pp of the limit (local currency).

Tests (each trading day t, buy at the close of t, sell at the close of t+1):
  S1  every stock that closed limit-up on t
  S2  stocks with >= 2 consecutive limit-up closes (t-1 and t)
  S3  stocks with >= 3 consecutive limit-up closes
Next-day return minus the equal-weighted A-share return (H0: mean = 0), Newey-West p-values,
and a random-stock null (same number of random A-shares each day).
Contest simulation: 25-day windows, each day hold up to 5 of the S2 names (20% each, the rest
of the book in the index), compounding.

Caveat that matters most: in the real market a stock locked at limit-up usually cannot be
bought at the close (no sellers). Results assume the simulator fills at the close price.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import inference as inf
from data import DATA, load_wls


def limit_for(sym: str, d: pd.Timestamp) -> float:
    code = sym.split(".")[0]
    if code.startswith("688"):
        return 0.20
    if code.startswith(("300", "301")) and d >= pd.Timestamp("2020-08-24"):
        return 0.20
    return 0.10


def main():
    wls = load_wls()
    cn = wls[wls.exch.isin(["C1", "C2"])].yahoo.dropna().tolist()
    px = pd.read_parquet(DATA / "intl_close.parquet", columns=None)
    px = px[[c for c in cn if c in px.columns]].loc["2012-01-01":]
    px = px.dropna(how="all")
    r = px.pct_change(fill_method=None)
    r = r.where((r > -0.25) & (r < 0.25))                         # beyond any limit = data issue
    lim = pd.DataFrame({c: [limit_for(c, d) for d in r.index] for c in r.columns}, index=r.index)
    up = r >= (lim - 0.003)
    streak = up.astype(int).groupby((~up).cumsum()).cumsum() if False else None
    s = np.zeros(up.shape, dtype=int)
    U = up.values
    for i in range(1, len(U)):
        s[i] = np.where(U[i], s[i - 1] + 1, 0)
    s[0] = U[0].astype(int)
    streak = pd.DataFrame(s, index=up.index, columns=up.columns)
    nxt = r.shift(-1)
    mkt = nxt.mean(axis=1)                                        # equal-weighted A-share next-day return
    rng = np.random.default_rng(0)
    out = []
    daily = {}
    for name, k in (("S1 limit-up today", 1), ("S2 2+ in a row", 2), ("S3 3+ in a row", 3)):
        sel = (streak >= k) & nxt.notna()
        cnt = sel.sum(axis=1)
        ret = nxt.where(sel).mean(axis=1)
        act = (ret - mkt)[cnt > 0].dropna()
        daily[k] = (ret, sel)
        t = inf.nw_test(act.values, lags=2)
        # random null: same count of random A-shares each day
        null = []
        valid = nxt.notna().values
        N = nxt.values
        days = np.where(cnt.values > 0)[0]
        for _ in range(200):
            vals = []
            for i in days[:-1]:
                pool = np.where(valid[i])[0]
                if len(pool) == 0:
                    continue
                pick = rng.choice(pool, size=min(int(cnt.iloc[i]), len(pool)), replace=False)
                vals.append(np.nanmean(N[i, pick]) - mkt.iloc[i])
            null.append(np.nanmean(vals))
        p_rand = (1 + (np.array(null) >= act.mean()).sum()) / (1 + len(null))
        out.append({"strategy": name, "days_with_signal": len(act), "avg_names_per_day": float(cnt[cnt > 0].mean()),
                    "next_day_ret": float(ret[cnt > 0].mean()), "next_day_active": float(act.mean()),
                    "hit_rate": float((act > 0).mean()), "t_NW": t["t"], "p_NW": t["p"], "p_random": p_rand,
                    "since_2021_active": float(act.loc["2021":].mean()),
                    "p_since_2021": inf.nw_test(act.loc["2021":].values, lags=2)["p"]})
    T = pd.DataFrame(out).set_index("strategy")

    # contest simulation with S2: each day hold up to 5 streak names at 20%, rest in the A-share index
    ret2, sel2 = daily[2]
    days = r.index
    sims = []
    for a in range(0, len(days) - 26, 5):
        v = 1.0
        mk = 1.0
        for i in range(a, a + 25):
            row = sel2.iloc[i]
            names = row[row].index
            if len(names):
                # longest streak first, ties alphabetical (deterministic, same rule as a live screen)
                pick = list(streak.iloc[i][names].sort_index().sort_values(ascending=False, kind="stable").index[:5])
                w = len(pick) * 0.2
                day_r = w * np.nanmean(nxt.iloc[i][pick]) + (1 - w) * mkt.iloc[i]
            else:
                day_r = mkt.iloc[i]
            v *= 1 + np.nan_to_num(day_r)
            mk *= 1 + np.nan_to_num(mkt.iloc[i])
        sims.append({"start": days[a], "end": days[a + 25], "port": v - 1, "rel": v - mk})
    S = pd.DataFrame(sims).set_index("start")
    # contest benchmark: global index proxy (VT, price return) over the same days
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    S["global_index"] = [vt.loc[:e].iloc[-1] / vt.loc[:d].iloc[-1] - 1 for d, e in zip(S.index, S["end"])]
    S["rel_global"] = S["port"] - S["global_index"]
    pd.set_option("display.width", 250)
    print(T.round(4).to_string())
    g = S.rel_global
    print("\nContest simulation vs GLOBAL index (25 days, windows every week since 2012):")
    print("  windows %d, beat index %.0f%%, mean %.1f%%, median %.1f%%, P(>=+20%%) %.1f%%, P(>=+60%%) %.1f%%, "
          "P(>=+100%%) %.1f%%, P(>=+300%%) %.1f%%, worst %.1f%%, best %.1f%%"
          % (len(g), 100 * (g > 0).mean(), 100 * g.mean(), 100 * g.median(), 100 * (g >= .2).mean(), 100 * (g >= .6).mean(),
             100 * (g >= 1).mean(), 100 * (g >= 3).mean(), 100 * g.min(), 100 * g.max()))
    oct_ = S[[d.month == 10 and d.day <= 18 for d in S.index]]
    print("  October-start windows (strategy, global index, relative):")
    print((100 * oct_[["port", "global_index", "rel_global"]]).round(1).to_string())
    T.to_csv(DATA.parent / "results" / "limitup_tests.csv")
    S.to_csv(DATA.parent / "results" / "limitup_contest_sim.csv")


if __name__ == "__main__":
    main()
