"""Win rates for H1 (12-1 momentum): how often it beats the equal-weighted universe.

- portfolio level: share of months the top-decile / top-10 / top-5 portfolio beat the universe,
  with the average size of winning and losing months (payoff ratio)
- stock level: share of individual picks that beat the universe in their holding month

Output: results/{tag}_h1_winrates.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import inference as inf
from data import RESULTS
from engine import load_panel, top_k
from run_study import UNIVERSES, compute_cross_sections, formations


def portfolio_rows(m: pd.DataFrame, label: str, since: str | None = None) -> list[dict]:
    rows = []
    for k in ("D", "K10", "K5"):
        a = (m[("MOM12_1", k)] - m[("MOM12_1", "EW")]).dropna()
        if since:
            a = a.loc[since:]
        win, loss = a[a > 0], a[a <= 0]
        rows.append({"sample": label, "portfolio": {"D": "top decile", "K10": "top 10", "K5": "top 5"}[k],
                     "level": "month", "periods": len(a), "win_rate": float((a > 0).mean()),
                     "avg_win": float(win.mean()), "avg_loss": float(loss.mean()),
                     "payoff_ratio": float(win.mean() / -loss.mean()), "mean_active": float(a.mean())})
    return rows


def cross_sections(tag: str):
    start, min_price, min_dv, top_n = UNIVERSES[tag]
    p = load_panel("intl" if tag == "intl" else "us")
    forms, ends = formations(p, start)
    sig, elig, H = compute_cross_sections(p, forms, ends, min_price, min_dv, top_n)
    return sig, elig, H, p.dates[forms]


def crash_filter_rows(cs, label: str, cut: float = -0.40) -> list[dict]:
    """Top-5 momentum with vs without skipping names whose last-month return < cut."""
    sig, elig, H, dates = cs
    rng = np.random.default_rng(2)
    act = {"plain": [], "filtered": []}
    for i in range(len(dates)):
        mask = elig[i] & np.isfinite(sig["MOM12_1"][i])
        if mask.sum() < 100:
            continue
        ew = H[i][mask].mean()
        ret_1m = -sig["STREV"][i]
        for key, m in (("plain", mask), ("filtered", mask & (ret_1m >= cut))):
            sel = top_k(sig["MOM12_1"][i], m, 5, rng)
            act[key].append(H[i][sel].mean() - ew)
    rows = []
    for key, a in act.items():
        a = np.array(a)
        t = inf.nw_test(a)
        rows.append({"sample": label, "portfolio": f"top 5, {'skip last-month crashes' if key == 'filtered' else 'plain'}",
                     "level": "month", "periods": len(a), "win_rate": float((a > 0).mean()),
                     "avg_win": float(a[a > 0].mean()), "avg_loss": float(a[a <= 0].mean()),
                     "payoff_ratio": float(a[a > 0].mean() / -a[a <= 0].mean()), "mean_active": float(a.mean()),
                     "t_nw": t["t"], "p_nw": t["p"]})
    d = np.array(act["filtered"]) - np.array(act["plain"])
    t = inf.nw_test(d)
    rows.append({"sample": label, "portfolio": "difference (filtered - plain)", "level": "month", "periods": len(d),
                 "mean_active": float(d.mean()), "t_nw": t["t"], "p_nw": t["p"]})
    return rows


def stock_rows(cs, label_all: str, label_recent: str | None) -> list[dict]:
    sig, elig, H, dates = cs
    rng = np.random.default_rng(1)
    rows = []
    for label, since in ((label_all, None), (label_recent, "2017-01-01")):
        if label is None:
            continue
        for k, name in ((5, "top 5"), (10, "top 10"), (None, "top decile")):
            act = []
            for i in range(len(dates)):
                if since and dates[i] < pd.Timestamp(since):
                    continue
                mask = elig[i] & np.isfinite(sig["MOM12_1"][i])
                if mask.sum() < 100:
                    continue
                kk = k or int(np.ceil(mask.sum() / 10))
                sel = top_k(sig["MOM12_1"][i], mask, kk, rng)
                act.extend(H[i][sel] - H[i][mask].mean())
            act = np.array(act)
            rows.append({"sample": label, "portfolio": name, "level": "stock", "periods": len(act),
                         "win_rate": float((act > 0).mean()), "avg_win": float(act[act > 0].mean()),
                         "avg_loss": float(act[act <= 0].mean()),
                         "payoff_ratio": float(act[act > 0].mean() / -act[act <= 0].mean()),
                         "mean_active": float(act.mean()), "median_active": float(np.median(act))})
    return rows


def main(tag: str = "us"):
    m = pd.read_parquet(RESULTS / f"{tag}_monthly.parquet")
    cs = cross_sections(tag)
    if tag == "us":
        rows = portfolio_rows(m, "US all caps 2001-26") + portfolio_rows(m, "US 2017-26", "2017-01-01")
        rows += stock_rows(cs, "US all caps 2001-26", "US 2017-26")
        rows += crash_filter_rows(cs, "US all caps 2001-26")
    else:
        rows = portfolio_rows(m, "International 2006-26") + stock_rows(cs, "International 2006-26", None)
        rows += crash_filter_rows(cs, "International 2006-26")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{tag}_h1_winrates.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "us")
