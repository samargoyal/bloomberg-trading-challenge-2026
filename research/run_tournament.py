"""Tournament analysis for a 25-trading-day, ~2,600-team, rank-on-relative-return contest.

Q1  What has it taken to finish top-N?  2,600 random 5-stock (20% each) teams per window,
    200 simulated tournaments per window -> distribution of the winning / top-5 / top-1% score.
Q2  For each portfolio construction: mean relative return and P(relative >= leaderboard
    levels seen in 2023-2025), over every 25-day window starting at a month-end since 2001.
Q3  Exact competition window (close before Oct 12 -> +25 trading days) for 2001-2025.

Relative return = portfolio return - equal-weighted universe return over the same window
(survivorship-neutral stand-in for the WLS price index; see engine.py).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from data import RESULTS
from engine import SIGNALS, Panel, composite, load_panel, pct_rank, top_k, validated_mask

HOLD = 25
N_TEAMS, N_TOURN = 2600, 200
LEVELS = {"+20%": 0.20, "+36% (#7 2025)": 0.36, "+50% (#5 2025)": 0.50, "+64% (#1 2023)": 0.64,
          "+100%": 1.00, "+168% (#1 2024)": 1.68}
STOP = -0.15


def competitor_mask(p: Panel, t: int) -> np.ndarray:
    """Anything a student team could realistically buy: price >= $1, >= $0.5M daily value."""
    return p.eligible(t, min_price=1.0, min_dv=5e5)


def strategy_mask(p: Panel, t: int) -> np.ndarray:
    return validated_mask(p, t)                             # the universe the signals were tested on


_CACHE: dict = {}


def scores_at(p: Panel, t: int, icw: pd.DataFrame | None):
    if t in _CACHE:
        return _CACHE[t]
    s = p.signals(t, horizon=HOLD)
    m = strategy_mask(p, t)
    out = {"COMP": composite(s, m), "MOM": np.where(m, s["MOM12_1"], np.nan),
           "EAR": np.where(m, s["EAR"], np.nan), "SEAS": np.where(m, s["SEAS"], np.nan),
           "BETA": np.where(m, s["BETA"], np.nan), "MAX": np.where(m, s["MAX"], np.nan),
           "VOL": np.where(m, s["VOL63"], np.nan),
           "MS": composite(s, m, names=("MOM12_1", "SEAS")), "ME": composite(s, m, names=("MOM12_1", "EAR"))}
    out["ICW"] = np.full(len(m), np.nan)
    if icw is not None:
        known = icw[icw.index < p.dates[t] - pd.Timedelta(days=27)].tail(60)
        if known.notna().sum().min() >= 24:                # same burn-in as the monthly study
            w = known.mean()
            sc = np.zeros(len(m))
            for n in SIGNALS:
                sc += w[n] * np.nan_to_num(pct_rank(s[n], m) - 0.5)
            out["ICW"] = np.where(m, sc, np.nan)
    vol_cut = np.nanpercentile(s["VOL63"][m], 75)
    out["_hv"] = m & (s["VOL63"] >= vol_cut)
    out["_m"] = m
    _CACHE[t] = out
    return out


def pct_of(ref: np.ndarray, r: float) -> float:
    return float(np.searchsorted(ref, r) / len(ref)) if np.isfinite(r) else np.nan


def pick(sc: dict, name: str, k: int, rng, exclude=()) -> np.ndarray:
    base, hv = name.split("|") if "|" in name else (name, None)
    mask = sc["_hv"] if hv else sc["_m"]
    if exclude:
        mask = mask.copy()
        mask[list(exclude)] = False
    return top_k(sc[base], mask, k, rng)


def path_return(p: Panel, t: int, names: np.ndarray) -> float:
    return float(np.nanmean(p.P[t + HOLD, names] / p.P[t, names] - 1))


def weekly_return(p: Panel, t: int, name: str, k: int, rng, icw) -> float:
    v = 1.0
    for j in range(0, HOLD, 5):
        a, b = t + j, min(t + j + 5, t + HOLD)
        sc = scores_at(p, a, icw)
        sel = pick(sc, name, k, rng)
        v *= 1 + np.nanmean(p.P[b, sel] / p.P[a, sel] - 1)
    return v - 1


def stop_return(p: Panel, t: int, name: str, k: int, rng, icw) -> float:
    """Equal-weight buy-and-hold; a position down 15% from entry is sold at that close and
    replaced by the best-ranked name not held (signals recomputed that day)."""
    sc = scores_at(p, t, icw)
    held = list(pick(sc, name, k, rng))
    entry = {j: p.P[t, j] for j in held}
    val = {j: 1.0 / k for j in held}
    for d in range(t + 1, t + HOLD + 1):
        for j in list(held):
            val[j] *= p.P[d, j] / p.P[d - 1, j] if np.isfinite(p.P[d, j] / p.P[d - 1, j]) else 1.0
        for j in [j for j in held if p.P[d, j] / entry[j] - 1 <= STOP]:
            cash = val.pop(j)
            held.remove(j)
            if d < t + HOLD:
                sc_d = scores_at(p, d, icw)
                new = pick(sc_d, name, 1, rng, exclude=held + [j])
                if len(new):
                    n_ = int(new[0])
                    held.append(n_)
                    entry[n_] = p.P[d, n_]
                    val[n_] = cash
                    continue
            val[f"cash{j}{d}"] = cash
    return sum(val.values()) - 1


VARIANTS = ["MOM:5", "MOM:7", "MOM:10", "MOM:20", "MOM|hv:5", "EAR:5", "EAR|hv:5", "SEAS:5",
            "MS:5", "ME:5", "ME|hv:5", "BETA:5", "VOL:5", "MAX:5", "COMP:5"]
PATH_VARIANTS = ["MOM:5:weekly", "MOM:5:stop", "MOM|hv:5:weekly", "ME:5:weekly", "EAR:5:weekly"]


def run(universe: str = "us"):
    p = load_panel(universe)
    icw = pd.read_parquet(RESULTS / "us_ic.parquet")[SIGNALS]
    rng = np.random.default_rng(2026)
    first = 300                                           # >= 1 year of history before any window
    starts = [r for r in p.me_rows if p.dates[r] >= pd.Timestamp("2001-01-31") and first <= r and r + HOLD <= p.last]
    comp = [t for t in (p.rows_on_or_after(f"{y}-10-12") - 1 for y in range(2001, 2026)) if t >= first]
    allstarts = sorted(set(starts) | set(comp))
    rows = []
    for t in allstarts:
        _CACHE.clear()
        h = p.P[t + HOLD] / p.P[t] - 1
        cm = competitor_mask(p, t) & np.isfinite(h)
        sm = strategy_mask(p, t) & np.isfinite(h)
        ew = float(np.mean(h[sm]))
        hc = h[cm] - ew
        teams = hc[rng.integers(0, len(hc), size=(N_TEAMS * N_TOURN, 5))].mean(1).reshape(N_TOURN, N_TEAMS)
        teams.sort(axis=1)
        rec = {"date": p.dates[t], "is_comp_window": t in comp, "ew": ew, "n_comp": int(cm.sum()),
               "win": float(np.median(teams[:, -1])), "top5": float(np.median(teams[:, -5])),
               "top1pct": float(np.median(teams[:, -26])), "top10pct": float(np.median(teams[:, -260])),
               "median_team": float(np.median(teams[:, N_TEAMS // 2]))}
        ref = np.sort(teams.ravel())
        sc = scores_at(p, t, icw)
        for v in VARIANTS:
            name, k = v.rsplit(":", 1)
            sel = pick(sc, name, int(k), rng)
            r = path_return(p, t, sel) - ew if len(sel) else np.nan
            rec[v] = r
            rec[v + "_pct"] = pct_of(ref, r)
        for v in PATH_VARIANTS:
            name, k, mode = v.split(":")
            if not np.isfinite(sc[name.split("|")[0]]).any():
                rec[v], rec[v + "_pct"] = np.nan, np.nan
                continue
            fn = weekly_return if mode == "weekly" else stop_return
            r = fn(p, t, name, int(k), rng, icw) - ew
            rec[v] = r
            rec[v + "_pct"] = pct_of(ref, r)
        rows.append(rec)
        if len(rows) % 25 == 0:
            print(f"  {len(rows)}/{len(allstarts)} windows", flush=True)
    df = pd.DataFrame(rows).set_index("date")
    df.to_parquet(RESULTS / f"tournament_{universe}.parquet")

    allv = VARIANTS + PATH_VARIANTS
    regular = df[df.index.isin([p.dates[s] for s in starts])]
    summ = []
    for v in allv:
        x = regular[v].dropna()
        pc = regular[v + "_pct"].dropna()
        row = {"variant": v, "windows": len(x), "mean_rel_%": 100 * x.mean(), "median_rel_%": 100 * x.median(),
               "sd_%": 100 * x.std(), "avg_percentile": pc.mean(),
               "P(top10%)": (pc >= 0.90).mean(), "P(top1%)": (pc >= 0.99).mean()}
        for lab, lv in LEVELS.items():
            row[f"P(>= {lab})"] = (x >= lv).mean()
        cw = df[df.is_comp_window][v].dropna()
        row["compwin_n"] = len(cw)
        row["compwin_mean_%"] = 100 * cw.mean()
        row["compwin_hit"] = (cw > 0).mean()
        row["compwin_avg_pct"] = df[df.is_comp_window][v + "_pct"].dropna().mean()
        summ.append(row)
    summ = pd.DataFrame(summ).set_index("variant")
    summ.to_csv(RESULTS / f"tournament_{universe}_summary.csv")
    thr = regular[["win", "top5", "top1pct", "top10pct", "median_team"]].describe(percentiles=[.25, .5, .75, .9]).T
    thr.to_csv(RESULTS / f"tournament_{universe}_thresholds.csv")
    cwt = df[df.is_comp_window][["win", "top5", "top1pct", "top10pct", "MOM:5", "MOM|hv:5", "ME:5", "MOM:5:weekly", "EAR:5:weekly"]]
    cwt.to_csv(RESULTS / f"tournament_{universe}_compwindows.csv")
    pd.set_option("display.width", 250)
    print(thr.round(3).to_string())
    print(summ.round(3).to_string())
    print((100 * cwt).round(1).to_string())


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "us")
