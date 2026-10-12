"""Jump engine v5: execution-aligned model, open exits, US re-tested.

Execution (fixed from earlier rounds): buy limit-locked stocks (China, Taiwan, Korea, Japan) at the
close of the signal day t, everything else at the close of t+1 (conservative); sell at the NEXT
OPEN. Realised trade return:
    locked:  open(t+1) / close(t)   - 1
    others:  open(t+2) / close(t+1) - 1
Models (walk-forward by year, same settings as before):
    M1  trained on close-to-close next-day return (as v3)
    M2  trained on the realised trade return above (execution-aligned)
Universe: all markets vs ex-US. The variant is chosen on 2013-2022; holdout and contests reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from data import DATA, RESULTS
from engine import load_panel
from run_jump_engine import FIRST_TEST, build_dataset, contest_results, simulate, summarize, windows
from run_jump_engine_v3 import FEATS3, NEW, jp_limit_yen

LOCK_MKTS = ["CN10", "CN20", "TW", "KR", "JP", "IN", "SA"]


OVERRIDE: dict | None = None      # live use: {"close"|"open"|"high"|"low": DataFrame} instead of files


def frames(cols, cal):
    out = {}
    for k in ("close", "open", "high", "low"):
        if OVERRIDE is not None:
            f = OVERRIDE[k].reindex(columns=cols)
            f = f.reindex(f.index.union(cal))
            out[k] = (f.ffill(limit=3).reindex(cal) if k == "close" else f.reindex(cal)).values
            continue
        srcs = ("us", "intl", "missing") if (DATA / f"missing_{k}.parquet").exists() else ("us", "intl")
        parts = [pd.read_parquet(DATA / f"{src}_{k}.parquet") for src in srcs]
        f = pd.concat(parts, axis=1)
        f = f.loc[:, ~f.columns.duplicated()].reindex(columns=cols)
        f = f.reindex(f.index.union(cal))
        f = f.ffill(limit=3).reindex(cal) if k == "close" else f.reindex(cal)
        out[k] = f.values
    return out


def add_features_targets(D: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    cols = sorted(D.ticker.unique())
    F = frames(cols, cal)
    ci = {c: i for i, c in enumerate(cols)}
    t, j = D.t.values, D.ticker.map(ci).values
    n = len(cal)

    def at(M, k):
        out = np.full(len(D), np.nan)
        ok = (t + k < n) & (t + k >= 0)
        out[ok] = M[t[ok] + k, j[ok]]
        return out

    c0, cm1, c1 = at(F["close"], 0), at(F["close"], -1), at(F["close"], 1)
    o0, h0, l0 = at(F["open"], 0), at(F["high"], 0), at(F["low"], 0)
    o1, o2 = at(F["open"], 1), at(F["open"], 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        D["clv"] = ((c0 - l0) / (h0 - l0)).astype(np.float32)
        D["gap"] = (o0 / cm1 - 1).astype(np.float32)
        D["range"] = (h0 / l0 - 1).astype(np.float32)
        D["low_from_prev"] = (l0 / cm1 - 1).astype(np.float32)
        D["touched"] = (h0 / cm1 - 1).astype(np.float32)
        y_open = o1 / c0 - 1
        y2_open = o2 / c1 - 1
    for k in ("clv", "gap", "range", "low_from_prev", "touched"):
        D[k] = D[k].where(np.isfinite(D[k]))
    # Japan limits
    jp = D.market == "JP"
    if jp.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            lim = jp_limit_yen(cm1[jp.values])
            D.loc[jp, "at_limit"] = ((c0[jp.values] - cm1[jp.values]) >= (lim - 0.5)).astype(np.float32)
            D.loc[jp, "limit_size"] = (lim / cm1[jp.values]).astype(np.float32)
    # India: upper circuit = close at a 2/5/10/20% band AND at the day's high; Saudi: +10% at the high
    for mkt, bands in (("IN", (0.02, 0.05, 0.10, 0.20)), ("SA", (0.10,))):
        mm = (D.market == mkt).values
        if mm.any():
            with np.errstate(divide="ignore", invalid="ignore"):
                rl = c0[mm] / cm1[mm] - 1
                at_high = c0[mm] >= h0[mm] * 0.999
            b = np.array(bands)
            near = np.abs(rl[:, None] - b[None, :]) <= 0.003
            hit = near.any(1) & at_high
            D.loc[mm, "at_limit"] = hit.astype(np.float32)
            D.loc[mm, "limit_size"] = np.where(hit, b[near.argmax(1)], 0).astype(np.float32)
    lim_mk = D.market.isin(LOCK_MKTS)
    tol = np.where(D.market == "KR", 0.005, 0.003)
    D["oneword"] = ((D.at_limit == 1) & lim_mk & (D.low_from_prev >= D.limit_size - tol)).astype(np.float32)
    D["broken"] = ((D.at_limit == 0) & lim_mk & (D.touched >= D.limit_size - tol) & (D.limit_size > 0)).astype(np.float32)
    locked = ((D.at_limit == 1) & lim_mk).values
    y_open = np.where(np.abs(y_open) < 0.6, y_open, np.nan)
    y2_open = np.where(np.abs(y2_open) < 0.6, y2_open, np.nan)
    D["y_exec"] = np.where(locked, y_open, y2_open).astype(np.float32)
    D["locked"] = locked
    return D


def fit(D: pd.DataFrame, target: str) -> pd.Series:
    pred = pd.Series(np.nan, index=D.index)
    yrs = D.date.dt.year
    for Y in sorted(y for y in yrs.unique() if y >= FIRST_TEST):
        tr = D[(D.date < pd.Timestamp(f"{Y}-01-01")) & D[target].notna()]
        te = yrs == Y
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                                            l2_regularization=1.0, categorical_features=[0], random_state=0)
        mdl.fit(tr[FEATS3].values, tr[target].clip(-0.3, 0.5).values)
        pred[te] = mdl.predict(D.loc[te, FEATS3].values)
    print(f"  fitted models on target {target}", flush=True)
    return pred


def main():
    p = load_panel("global")
    cal = p.dates
    print("building dataset (all markets) ...", flush=True)
    D, _ = build_dataset(p)
    del p
    D = add_features_targets(D, cal)
    D["m1"] = fit(D, "y")
    D["m2"] = fit(D, "y_exec")
    keep = ["date", "ticker", "market", "r0", "at_limit", "streak", "oneword", "locked", "y", "y_exec", "m1", "m2"]
    D[keep].to_parquet(RESULTS / "jump_engine_v5_candidates.parquet")

    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vn = vt.pct_change().shift(-1).fillna(0.0)
    X = D.copy()
    X["y"] = X["y_exec"]
    X = X[X.y.notna()]
    exUS = X.market != "US"
    rows, series = [], {}
    for mname in ("m1", "m2"):
        for uname, mask in (("all markets", None), ("ex-US", exUS)):
            name = f"{mname} | {uname}"
            S = simulate(X, mname, vn, mask=mask)
            series[name] = S
            rows.append(summarize(name, S))
    R = pd.DataFrame(rows).set_index("variant")
    R.to_csv(RESULTS / "jump_engine_v5.csv")
    pd.set_option("display.width", 260)
    cols = ["avg_holdings", "dev_daily_active", "dev_p", "hold_daily_active", "hold_p", "win25_median",
            "win25_P_ge32", "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]
    print(R[cols].round(4).to_string())
    best = R.dev_daily_active.idxmax()
    print(f"\nPre-specified choice (best 2013-2022 result): {best}")
    series[best].to_parquet(RESULTS / "jump_engine_v5_best_daily.parquet")
    us = X[(X.market == "US") & (X.m2 > 0.006)]
    print(f"US candidates the execution-aligned model likes: {len(us):,}, mean realised trade return {us.y.mean():+.4f}")


if __name__ == "__main__":
    main()
