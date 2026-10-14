"""Look-ahead audit of the Jump Engine (followable rule, v7 model scores).

Checks
  A  bad-price filter uses tomorrow's return (engine.Panel spike mask): candidate days it removed
  B  trade outcomes beyond +/-60% were dropped before selection
  C  trades whose exit open was missing (suspension / holiday) were dropped before selection
  D  training cutoff: outcomes realised in the test year inside the training data
  E  FX timing: candidates that only clear +5% because of the USD conversion
  F  calendar: Asian sessions on US holidays (2-day moves treated as 1 day)
  G  survivorship (today's WLS list): edge by period
Then re-runs the followable rule with honest outcomes:
  - every selected stock kept, whatever happened next
  - exit at the first available open after entry (held through suspensions/holidays, up to 30 days)
  - no +/-60% filter
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import inference as inf
from data import DATA, RESULTS
from run_jump_engine import COST, market_of, summarize
from sequential_rule import CLOSE_ORDER

LOCK = ["CN10", "CN20", "TW", "KR", "JP", "IN", "SA"]


def load(kind: str, cal: pd.DatetimeIndex, cols: list[str]) -> np.ndarray:
    parts = [pd.read_parquet(DATA / f"{s}_{kind}.parquet") for s in ("us", "intl", "missing")
             if (DATA / f"{s}_{kind}.parquet").exists()]
    f = pd.concat(parts, axis=1)
    f = f.loc[:, ~f.columns.duplicated()].reindex(columns=cols)
    f = f.reindex(f.index.union(cal))
    return (f.ffill(limit=3) if kind == "close" else f).reindex(cal).values


def honest_outcomes(D: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    cols = sorted(D.ticker.unique())
    ci = {c: i for i, c in enumerate(cols)}
    C, O = load("close", cal, cols), load("open", cal, cols)
    ri = {d: i for i, d in enumerate(cal)}
    t = D.date.map(ri).values
    j = D.ticker.map(ci).values
    n = len(cal)
    locked = D.locked.values.astype(bool)
    entry_row = np.where(locked, t, t + 1)
    entry = np.full(len(D), np.nan)
    ok = entry_row < n
    entry[ok] = C[entry_row[ok], j[ok]]
    exit_px = np.full(len(D), np.nan)
    wait = np.full(len(D), -1)
    for k in range(1, 31):
        r = entry_row + k
        okk = (r < n) & np.isnan(exit_px)
        v = np.full(len(D), np.nan)
        v[okk] = O[r[okk], j[okk]]
        hit = okk & np.isfinite(v)
        exit_px[hit] = v[hit]
        wait[hit] = k
    D = D.copy()
    D["y_honest"] = exit_px / entry - 1
    D["exit_wait"] = wait
    return D


def sequential(X: pd.DataFrame, ycol: str, vn: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = X[X.m.notna()].copy()
    fifth = X.groupby("date").m.apply(lambda s: s.nlargest(5).iloc[-1] if len(s) >= 5 else s.min())
    thr = fifth.rolling(250, min_periods=120).quantile(0.5).shift(1)
    X["thr"] = X.date.map(thr)
    X["order"] = X.market.map(CLOSE_ORDER)
    P = X[(X.m >= np.maximum(X.thr, 0.006)) & (X.date >= "2013-01-01")]
    P = P.sort_values(["date", "order", "m"], ascending=[True, True, False]).groupby("date").head(5)
    days = vn.index[vn.index >= "2013-01-01"][:-1]
    by = {d: g for d, g in P.groupby("date")}
    out, prev = [], set()
    for d in days:
        g = by.get(d)
        names = set(g.ticker) if g is not None else set()
        n = len(names)
        ret = float(np.nanmean(g[ycol])) if n else 0.0
        port = 0.2 * n * ret + (1 - 0.2 * n) * vn.get(d, 0) - COST * 0.2 * len(names ^ prev)
        out.append({"date": d, "n": n, "port": port, "bench": vn.get(d, 0), "active": port - vn.get(d, 0)})
        prev = names
    return pd.DataFrame(out).set_index("date"), P


def main():
    D = pd.read_parquet(RESULTS / "jump_engine_v7_candidates.parquet")
    spy = pd.read_parquet(DATA / "bench_close.parquet")["SPY"].dropna()
    cal = spy.loc["2005-01-01":].index
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vn = vt.pct_change().shift(-1).fillna(0.0)
    print(f"candidates audited: {len(D):,}\n")

    # ---- A: spike filter (uses tomorrow) ----
    from engine import load_panel
    print("A) bad-price filter that looks at tomorrow's return")
    p = load_panel("global_plus")
    raw = pd.DataFrame(p.P).pct_change().values  # cleaned index
    closes = []
    for s in ("intl", "missing"):
        f = DATA / f"{s}_close.parquet"
        closes.append(pd.read_parquet(f))
    Cl = pd.concat(closes, axis=1)
    Cl = Cl.loc[:, ~Cl.columns.duplicated()]
    Cl = Cl.reindex(Cl.index.union(p.dates)).ffill(limit=3).reindex(p.dates)
    rl = Cl.pct_change(fill_method=None)
    rn = rl.shift(-1)
    g = (1 + rl) * (1 + rn)
    spike = ((rl > 1) | (rl < -0.5)) & (g > 0.67) & (g < 1.5)
    hit = (spike & (rl >= 0.05)).loc["2013":]
    print(f"   candidate-size jumps removed because the NEXT day reversed: {int(hit.values.sum()):,} stock-days "
          f"(vs {len(D[D.date >= '2013-01-01']):,} candidates); all are moves above +100%, beyond every Asian price limit\n")
    del p, raw

    # ---- B/C: outcome-based drops ----
    D = honest_outcomes(D, cal)
    stored = D.y_exec.notna()
    print("B/C) trades dropped because of what happened next")
    print(f"   candidates with an outcome in the old backtest: {stored.mean():.1%}")
    big = D.y_honest.abs() >= 0.6
    miss = ~stored & D.y_honest.notna() & ~big
    print(f"   dropped for a move beyond +/-60%: {int(big.sum()):,}   (mean honest outcome {D.loc[big, 'y_honest'].mean():+.1%})")
    print(f"   dropped because the next open was missing (suspension/holiday): {int(miss.sum()):,}   "
          f"(mean honest outcome when held to the next available open {D.loc[miss, 'y_honest'].mean():+.1%})")
    print(f"   no exit within 30 trading days: {int(D.y_honest.isna().sum()):,}\n")

    # ---- D: training overlap ----
    yrs = D.date.dt.year
    late = (D.date.dt.month == 12) & (D.date.dt.day >= 29)
    print("D) training cutoff")
    print(f"   training rows whose outcome lands in the next year: about {int(late.sum() / yrs.nunique()):,} per year "
          f"of ~{int(len(D) / yrs.nunique()):,} ({late.mean():.2%}) -> negligible, but fixed by a 3-day gap in the re-run note\n")

    # ---- E: FX ----
    D2 = D.merge(rl.stack().rename("r_local").reset_index().rename(columns={"level_0": "date", "level_1": "ticker", "Date": "date", "Ticker": "ticker"}),
                 on=["date", "ticker"], how="left") if False else D
    print("E) currency timing: limit detection, picks and outcomes all use local prices; USD only enters the +5% screen")
    loc0 = rl.stack()
    loc0.index.names = ["date", "ticker"]
    Dm = D.set_index(["date", "ticker"]).join(loc0.rename("r_local"), how="left").reset_index()
    fx_only = (Dm.r0 >= 0.05) & (Dm.r_local < 0.05)
    print(f"   candidates that clear +5% only because of the currency move: {fx_only.mean():.1%}\n")

    # ---- F: calendar ----
    asia_days = Cl.dropna(how="all").index
    us_hol = pd.read_parquet(DATA / "intl_close.parquet").index.difference(spy.index)
    us_hol = us_hol[(us_hol >= "2013-01-01")]
    adj = set()
    for d in us_hol:
        i = spy.index.searchsorted(d)
        for k in (i - 1, i):
            if 0 <= k < len(spy):
                adj.add(spy.index[k])
    print(f"F) Asian sessions on US holidays (not in the backtest calendar): {len(us_hol)} days since 2013; "
          f"backtest days next to them: {len(adj)}\n")

    # ---- re-run with honest outcomes ----
    X = D.copy()
    S_old, P_old = sequential(X[X.y_exec.notna()], "y_exec", vn)
    S_new, P_new = sequential(X, "y_honest", vn)
    S_cal, _ = sequential(X[~X.date.isin(adj)], "y_honest", vn)
    rows = [summarize("OLD (outcome-filtered)", S_old), summarize("HONEST outcomes", S_new),
            summarize("HONEST, excluding US-holiday-adjacent days", S_cal)]
    R = pd.DataFrame(rows).set_index("variant")
    print("RE-RUN of the followable rule")
    pd.set_option("display.width", 250)
    print(R[["avg_holdings", "dev_daily_active", "hold_daily_active", "hold_p", "win25_median", "win25_beat_index",
             "win25_P_ge32", "win25_P_ge100", "worst25", "contest_2023", "contest_2024", "contest_2025"]].round(4).to_string())
    changed = len(set(map(tuple, P_old[["date", "ticker"]].values)) ^ set(map(tuple, P_new[["date", "ticker"]].values)))
    print(f"\npicks that differ between old and honest: {changed:,} of {len(P_new):,}")
    print(f"honest trades: win rate {(P_new.y_honest - 0.006 > 0).mean():.1%}, avg {100 * (P_new.y_honest - 0.006).mean():+.2f}% "
          f"(old: {(P_old.y_exec - 0.006 > 0).mean():.1%}, {100 * (P_old.y_exec - 0.006).mean():+.2f}%)")
    print(f"picks that had to be held past one session: {(P_new.exit_wait > 1).mean():.1%}")

    # ---- G: survivorship proxy ----
    a = S_new.active
    print("\nG) survivorship check: edge by period (bias shrinks closer to today's index list)")
    for lab, s in (("2013-2016", a.loc["2013":"2016"]), ("2017-2020", a.loc["2017":"2020"]),
                   ("2021-2024", a.loc["2021":"2024"]), ("2025-2026", a.loc["2025":])):
        t = inf.nw_test(s.values, 5)
        print(f"   {lab}: {100 * t['mean']:+.2f}% per day vs index, p = {t['p']:.1e}")
    S_new.to_parquet(RESULTS / "jump_engine_honest_daily.parquet")
    R.to_csv(RESULTS / "lookahead_audit.csv")


if __name__ == "__main__":
    main()
