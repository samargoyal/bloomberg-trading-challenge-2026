"""Jump engine v3: adds intraday (open/high/low) features and Japan's daily limits.

New features for non-US candidates (local currency):
  clv          close location in the day's range, (C-L)/(H-L): 1 = closed at the high
  gap          opening gap, O / prev close - 1
  range        H / L - 1
  low_from_prev, touched   day low and day high vs previous close
  oneword      at the limit AND the day's low was at the limit (locked all day)
  broken       touched the limit intraday but closed below it
Japan: TSE daily price limits by price band ("stop high"); at_limit / streak / limit_size.

Protocol unchanged: walk-forward yearly models, US excluded (decided in v2), decisions on
2013-2022, holdout 2023-2026. Compares v3 against v2 (E1) on the same candidate rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from data import DATA, RESULTS
from engine import load_panel
from run_jump_engine import FEATS, FIRST_TEST, build_dataset, contest_results, simulate, summarize, windows

NEW = ["clv", "gap", "range", "low_from_prev", "touched", "oneword", "broken"]
FEATS3 = FEATS + NEW
JP_BANDS = [(100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500),
            (5000, 700), (7000, 1000), (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000),
            (50000, 7000), (70000, 10000), (100000, 15000), (150000, 30000), (200000, 40000),
            (300000, 50000), (500000, 70000), (700000, 100000), (1000000, 150000), (np.inf, 300000)]


def jp_limit_yen(prev: np.ndarray) -> np.ndarray:
    out = np.full(prev.shape, np.nan)
    lo = -np.inf
    for hi, lim in JP_BANDS:
        out[(prev >= lo) & (prev < hi)] = lim
        lo = hi
    return out


def aligned(name: str, cols: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.read_parquet(DATA / name)
    f = f.reindex(columns=cols)
    return f.reindex(f.index.union(dates)).reindex(dates)


def add_ohlc(D: pd.DataFrame, p) -> pd.DataFrame:
    dates = p.dates
    cols = sorted(set(D.loc[D.market != "US", "ticker"]))
    C = pd.read_parquet(DATA / "intl_close.parquet").reindex(columns=cols)
    C = C.reindex(C.index.union(dates)).ffill(limit=3).reindex(dates)
    O, H, L = (aligned(f"intl_{k}.parquet", cols, dates) for k in ("open", "high", "low"))
    prevC = C.shift(1)
    ci = {c: i for i, c in enumerate(cols)}
    m = D.market != "US"
    t = D.loc[m, "t"].values
    j = D.loc[m, "ticker"].map(ci).values
    Cv, Ov, Hv, Lv, Pv = (x.values for x in (C, O, H, L, prevC))
    c, o, h, l, pc = Cv[t, j], Ov[t, j], Hv[t, j], Lv[t, j], Pv[t, j]
    with np.errstate(divide="ignore", invalid="ignore"):
        feat = {
            "clv": (c - l) / (h - l), "gap": o / pc - 1, "range": h / l - 1,
            "low_from_prev": l / pc - 1, "touched": h / pc - 1,
        }
    for k in NEW:
        D[k] = np.float32(np.nan)
    for k, v in feat.items():
        D.loc[m, k] = np.where(np.isfinite(v), v, np.nan).astype(np.float32)

    # Japan: limit flags and streaks on the full JP close history
    jp_cols = sorted(set(D.loc[D.market == "JP", "ticker"]))
    if jp_cols:
        CJ = pd.read_parquet(DATA / "intl_close.parquet").reindex(columns=jp_cols)
        CJ = CJ.reindex(CJ.index.union(dates)).ffill(limit=3).reindex(dates)
        pj = CJ.shift(1).values
        lim = jp_limit_yen(pj)
        atl = np.nan_to_num(CJ.values - pj) >= (lim - 0.5)
        stk = np.zeros(atl.shape, dtype=np.int16)
        for i in range(1, len(atl)):
            stk[i] = np.where(atl[i], stk[i - 1] + 1, 0)
        jci = {c: i for i, c in enumerate(jp_cols)}
        mj = D.market == "JP"
        tj, jj = D.loc[mj, "t"].values, D.loc[mj, "ticker"].map(jci).values
        D.loc[mj, "at_limit"] = atl[tj, jj].astype(np.float32)
        D.loc[mj, "streak"] = stk[tj, jj].astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            D.loc[mj, "limit_size"] = (lim[tj, jj] / pj[tj, jj]).astype(np.float32)
    lim_mk = D.market.isin(["CN10", "CN20", "TW", "KR", "JP"])
    tol = np.where(D.market == "KR", 0.005, 0.003)
    D["oneword"] = ((D.at_limit == 1) & lim_mk & (D.low_from_prev >= D.limit_size - tol)).astype(np.float32)
    D["broken"] = ((D.at_limit == 0) & lim_mk & (D.touched >= D.limit_size - tol) & (D.limit_size > 0)).astype(np.float32)
    return D


def fit(D: pd.DataFrame, feats: list[str]) -> pd.Series:
    pred = pd.Series(np.nan, index=D.index)
    yrs = D.date.dt.year
    for Y in sorted(y for y in yrs.unique() if y >= FIRST_TEST):
        tr = D[(D.date < pd.Timestamp(f"{Y}-01-01")) & D.y.notna()]
        te = yrs == Y
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                                            l2_regularization=1.0, categorical_features=[0], random_state=0)
        mdl.fit(tr[feats].values, tr.y.clip(-0.3, 0.5).values)
        pred[te] = mdl.predict(D.loc[te, feats].values)
        print(f"  v3 model {Y}: {len(tr):,} training rows", flush=True)
    return pred


def main():
    p = load_panel("global")
    print("building base dataset ...", flush=True)
    D, _ = build_dataset(p)
    D = D[D.market != "US"].reset_index(drop=True)            # US excluded (v2 decision)
    D = add_ohlc(D, p)
    ti, ji = D.t.values, D.j.values
    ok = ti + 2 < len(p.dates)
    y2 = np.full(len(D), np.nan, dtype=np.float32)
    y2[ok] = p.r[ti[ok] + 2, ji[ok]]
    D["y2"] = y2
    del p
    old = pd.read_parquet(RESULTS / "jump_engine_candidates.parquet")[["date", "ticker", "pred"]]
    D = D.merge(old, on=["date", "ticker"], how="left")
    print(f"non-US candidates: {len(D):,}; JP at limit: {int(D.loc[D.market == 'JP', 'at_limit'].sum()):,}; "
          f"locked all day: {int(D.oneword.sum()):,}", flush=True)
    D["pred3"] = fit(D, FEATS3)
    keep = ["date", "ticker", "market", "r0", "at_limit", "streak", "oneword", "broken", "clv", "y", "y2", "pred", "pred3"]
    D[keep].to_parquet(RESULTS / "jump_engine_v3_candidates.parquet")

    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vn = vt.pct_change().shift(-1).fillna(0.0)
    locked = (D.at_limit == 1) & D.market.isin(["CN10", "CN20", "TW", "KR", "JP"])
    Hy = D.copy()
    Hy["y"] = np.where(locked, Hy.y, Hy.y2)
    rows, series = [], {}
    for name, score in (("v2 (E1)", "pred"), ("v3 intraday + Japan", "pred3")):
        for ex, data in (("BASE", D), ("HYBRID", Hy)):
            S = simulate(data, score, vn)
            series[(name, ex)] = S
            rows.append(summarize(f"{name} | {ex}", S))
    R = pd.DataFrame(rows).set_index("variant")
    R.to_csv(RESULTS / "jump_engine_v3.csv")
    pd.set_option("display.width", 260)
    cols = ["avg_holdings", "dev_daily_active", "dev_p", "hold_daily_active", "hold_p", "win25_median",
            "win25_P_ge32", "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]
    print(R[cols].round(4).to_string())
    imp = D[D.pred3 > 0.006].groupby("oneword").y.agg(["size", "mean"])
    print("\nnext-day return of picks-eligible candidates, locked all day (1) vs not (0):\n", imp.round(4).to_string())
    series[("v3 intraday + Japan", "HYBRID")].to_parquet(RESULTS / "jump_engine_v3_hybrid_daily.parquet")


if __name__ == "__main__":
    main()
