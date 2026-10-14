"""Timing-honest Jump Engine for China, Taiwan and Korea.

Decision time: ~20 minutes before each close, on LIVE prices. Known then: history to yesterday,
today's open, and whether the stock is at its limit right now. Unknown: whether the lock holds
to the close, the final volume, the final low.

Backtest (worst case for the timing problem): every stock that TOUCHED its daily limit is treated
as bought at the limit price (the day's high), whether or not the lock later broke. Exit at the
next available open (held through holidays / suspensions). Each stock uses its own trading days.

Model (walk-forward by year): gradient boosting predicting ret = next open / limit price - 1 from
pre-close features only. A classifier for "lock holds to the close" is also reported.

Portfolio: markets in closing order (Taiwan 11:00 IST, Korea 12:00, China 12:30). Buy when the
predicted gain clears a threshold (median 5th-best score of the previous 250 days, lagged), up to
5 per day at 20% each, 0.3% cost per buy and per sell; idle money tracks the index (VT).
Pre-registered variants, chosen on 2013-2022:
  H1  threshold rule
  H2  threshold rule + lock-hold probability >= 70%
Outputs: results/honest_*.{csv,parquet,json}, results/honest_model.joblib
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

import inference as inf
from data import DATA, RESULTS, load_wls
from full_stats import drawdown
from run_jump_engine import COST, contest_results, limit_size, market_of, summarize, windows

BOARDS = {"TW": 0, "KR": 1, "CN10": 2, "CN20": 3}
ORDER = {"TW": 1, "KR": 2, "CN10": 3, "CN20": 3}
FEATS = ["board", "opened_at_limit", "gap", "streak_before", "ret5", "ret21", "ret63", "vol20",
         "volratio_prev", "logpx", "logadv", "high52", "heat_prev", "dow"]
MIN_ADV_USD = 1e6


def board_of(exch: str, t: str) -> str | None:
    m = market_of(exch or "", t.split(".")[0])
    return m if m in BOARDS else None


def build() -> pd.DataFrame:
    w = load_wls()
    ex = dict(zip(w.yahoo, w.exch))
    ccy = dict(zip(w.yahoo, w.ccy))
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    for a, y in alt.items():
        ex[a], ccy[a] = ex.get(y), ccy.get(y)
    C = pd.read_parquet(DATA / "intl_close.parquet")
    cols = [t for t in C.columns if board_of(ex.get(t), t)]
    C = C[cols]
    O = pd.read_parquet(DATA / "intl_open.parquet").reindex(columns=cols)
    H = pd.read_parquet(DATA / "intl_high.parquet").reindex(columns=cols)
    V = pd.read_parquet(DATA / "intl_volume.parquet").reindex(columns=cols)
    fx = pd.read_parquet(DATA / "fx.parquet")
    # board heat: share of the board closing locked, by date
    lockflag = {}
    for t in cols:
        b = board_of(ex.get(t), t)
        c = C[t].dropna()
        pc = c.shift(1)
        lim = np.array([limit_size(b, t.split(".")[0], d) for d in c.index])
        tol = 0.005 if b == "KR" else 0.003
        lockflag[t] = (c >= pc * (1 + lim - tol)).where(pc.notna())
    LF = pd.DataFrame(lockflag)
    heat = {b: LF[[t for t in cols if board_of(ex.get(t), t) == b]].mean(1) for b in BOARDS}
    rows = []
    for t in cols:
        b = board_of(ex.get(t), t)
        c = C[t].dropna()
        if len(c) < 300:
            continue
        idx = c.index
        o, h, v = O[t].reindex(idx), H[t].reindex(idx), V[t].reindex(idx)
        pc = c.shift(1)
        lim = np.array([limit_size(b, t.split(".")[0], d) for d in idx])
        tol = 0.005 if b == "KR" else 0.003
        edge = pc * (1 + lim - tol)
        touched = h >= edge
        locked = c >= edge
        s = np.zeros(len(c), dtype=np.int16)
        L = locked.fillna(False).values
        for i in range(1, len(L)):
            s[i] = s[i - 1] + 1 if L[i] else 0
        # next available open after today (own calendar, up to 30 sessions)
        ov = o.values
        nxt = np.full(len(c), np.nan)
        for k in range(1, 31):
            cand = np.r_[ov[k:], np.full(k, np.nan)]
            fill = np.isnan(nxt) & np.isfinite(cand)
            nxt[fill] = cand[fill]
        r = c.pct_change(fill_method=None)
        lv = np.log(v.where(v > 0))
        fxv = fx[ccy.get(t)].reindex(fx.index.union(idx)).ffill().reindex(idx) if ccy.get(t) in fx else pd.Series(1.0, index=idx)
        dv_usd = (c * v / fxv).shift(1)
        adv = np.exp(np.log(dv_usd.where(dv_usd > 0)).rolling(63, min_periods=40).mean())
        hp = heat[b].reindex(heat[b].index.union(idx)).shift(1).reindex(idx)
        d = pd.DataFrame({
            "date": idx, "ticker": t, "market": b, "board": BOARDS[b],
            "touched": touched.values, "locked": locked.values,
            "opened_at_limit": (o >= edge).astype(float).values, "gap": (o / pc - 1).values,
            "streak_before": pd.Series(s, index=idx).shift(1).values,
            "ret5": (c.shift(1) / c.shift(6) - 1).values, "ret21": (c.shift(1) / c.shift(22) - 1).values,
            "ret63": (c.shift(1) / c.shift(64) - 1).values,
            "vol20": r.shift(1).rolling(20, min_periods=15).std().values,
            "volratio_prev": (lv - lv.rolling(20, min_periods=10).mean()).shift(1).values,
            "logpx": np.log(c.shift(1)).values, "logadv": np.log(adv).values,
            "high52": (c.shift(1) / c.shift(1).rolling(252, min_periods=120).max()).values,
            "heat_prev": hp.values, "dow": idx.dayofweek,
            "entry": h.values, "ret": nxt / h.values - 1,
        })
        rows.append(d[d.touched.fillna(False) & (adv.values >= MIN_ADV_USD)])
    D = pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    D = D[D.ret.notna() & (D.date >= "2011-01-01")]
    D["hold"] = D.locked.astype(int)
    return D


def walk_forward(D: pd.DataFrame) -> pd.DataFrame:
    D = D.copy()
    D["pred"], D["p_hold"] = np.nan, np.nan
    for Y in range(2013, D.date.dt.year.max() + 1):
        tr = D[D.date < pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=7)]      # 1-week gap, no overlap
        te = D.date.dt.year == Y
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.03, min_samples_leaf=200,
                                            l2_regularization=1.0, categorical_features=[0], random_state=0)
        reg.fit(tr[FEATS].values, tr.ret.clip(-0.3, 0.3).values)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=200,
                                             categorical_features=[0], random_state=0)
        clf.fit(tr[FEATS].values, tr.hold.values)
        D.loc[te, "pred"] = reg.predict(D.loc[te, FEATS].values)
        D.loc[te, "p_hold"] = clf.predict_proba(D.loc[te, FEATS].values)[:, 1]
        print(f"  model {Y}: {len(tr):,} training events", flush=True)
    return D


def portfolio(D: pd.DataFrame, vn: pd.Series, need_hold: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = D[D.pred.notna()].copy()
    fifth = X.groupby("date").pred.apply(lambda s: s.nlargest(5).iloc[-1] if len(s) >= 5 else s.min())
    thr = fifth.rolling(250, min_periods=120).median().shift(1)
    X["thr"] = X.date.map(thr)
    ok = X.pred >= np.maximum(X.thr, 2 * COST)
    if need_hold is not None:
        ok &= X.p_hold >= need_hold
    X["order"] = X.market.map(ORDER)
    P = X[ok].sort_values(["date", "order", "pred"], ascending=[True, True, False]).groupby("date").head(5)
    days = vn.index[(vn.index >= "2013-01-01")][:-1]
    by = {d: g for d, g in P.groupby("date")}
    out, prev = [], set()
    for d in days:
        g = by.get(d)
        names = set(g.ticker) if g is not None else set()
        n = len(names)
        port = 0.2 * n * (float(g.ret.mean()) if n else 0.0) + (1 - 0.2 * n) * vn.get(d, 0.0) - COST * 0.2 * len(names ^ prev)
        out.append({"date": d, "n": n, "port": port, "bench": vn.get(d, 0.0), "active": port - vn.get(d, 0.0)})
        prev = names
    return pd.DataFrame(out).set_index("date"), P


def random_test(D: pd.DataFrame, S: pd.DataFrame, runs: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pool = D.groupby("date").ret.apply(lambda s: s.values)
    act = np.zeros((runs, len(S)))
    for i, (d, n, b) in enumerate(zip(S.index, S.n.values, S.bench.values)):
        if n == 0 or d not in pool.index:
            continue
        ys = pool[d]
        pick = rng.integers(0, len(ys), size=(runs, int(n)))
        act[:, i] = 0.2 * n * (ys[pick].mean(1) - b) - COST * 0.2 * 2 * n
    p = (1 + (act.mean(1) >= S.active.mean()).sum()) / (1 + runs)
    return {"p_random": float(p), "random_mean_daily_active_pct": float(100 * act.mean())}


def trade_table(P: pd.DataFrame) -> dict:
    n = P.ret - 2 * COST
    w, l = n[n > 0], n[n <= 0]
    return {"trades": len(P), "win_rate_%": 100 * (n > 0).mean(), "avg_trade_%": 100 * n.mean(),
            "avg_win_%": 100 * w.mean(), "avg_loss_%": 100 * l.mean(), "profit_factor": w.sum() / abs(l.sum()),
            "locks_that_broke_%": 100 * (1 - P.hold.mean()), "worst_trade_%": 100 * n.min(), "best_trade_%": 100 * n.max()}


def main():
    D = build()
    print(f"limit-touch events (liquid): {len(D):,}; held to close {D.hold.mean():.1%}; "
          f"avg next-open return from limit {100 * D.ret.mean():+.2f}%", flush=True)
    D = walk_forward(D)
    T = D[D.pred.notna()]
    print(f"lock-hold AUC {roc_auc_score(T.hold, T.p_hold):.3f}; return model rank IC "
          f"{T[['pred', 'ret']].corr(method='spearman').iloc[0, 1]:.3f}", flush=True)
    D.to_parquet(RESULTS / "honest_events.parquet")
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vn = vt.pct_change().shift(-1).fillna(0.0)
    res, ser, picks = [], {}, {}
    for name, hold in (("H1 threshold", None), ("H2 threshold + lock-hold >= 70%", 0.7)):
        S, P = portfolio(D, vn, hold)
        ser[name], picks[name] = S, P
        r = summarize(name, S)
        r.update(trade_table(P[P.date.dt.year <= 2022]) | {"_": 0})
        res.append(r)
    R = pd.DataFrame(res).set_index("variant")
    best = R.dev_daily_active.idxmax()
    S, P = ser[best], picks[best]
    print(f"\nPre-specified choice (best 2013-2022): {best}")
    eq = (1 + S.port).cumprod()
    stats = {"choice": best,
             "all": trade_table(P), "holdout_2023_2026": trade_table(P[P.date.dt.year >= 2023]),
             "daily": {"mean_vs_index_%": 100 * S.active.mean(), "p_NW_all": inf.nw_test(S.active.values, 5)["p"],
                       "holdout_mean_vs_index_%": 100 * S.active[S.index.year >= 2023].mean(),
                       "p_NW_holdout": inf.nw_test(S.active[S.index.year >= 2023].values, 5)["p"],
                       "day_win_rate_%": 100 * (S.port > 0).mean(), "max_drawdown_%": 100 * drawdown(eq)[0],
                       "sharpe": float(S.port.mean() / S.port.std() * np.sqrt(252))},
             "contests": contest_results(S), "random_test": random_test(D[D.pred.notna()], S)}
    W = windows(S)
    stats["five_weeks"] = {"median_%": 100 * W.rel.median(), "beat_index_%": 100 * (W.rel > 0).mean(),
                           "P_ge32_%": 100 * (W.rel >= 0.32).mean(), "P_ge100_%": 100 * (W.rel >= 1).mean(),
                           "worst_%": 100 * W.rel.min()}
    yearly = pd.DataFrame([{"year": y, "trades": len(g), "win_%": 100 * (g.ret - 2 * COST > 0).mean(),
                            "avg_trade_%": 100 * (g.ret - 2 * COST).mean(),
                            "daily_vs_index_%": 100 * S.active[S.index.year == y].mean()}
                           for y, g in P.groupby(P.date.dt.year)]).set_index("year")
    R.to_csv(RESULTS / "honest_variants.csv")
    yearly.to_csv(RESULTS / "honest_yearly.csv")
    S.to_parquet(RESULTS / "honest_daily.parquet")
    P.to_csv(RESULTS / "honest_trades.csv", index=False)
    json.dump(stats, open(RESULTS / "honest_stats.json", "w"), indent=1, default=float)
    # final live models trained on everything
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.03, min_samples_leaf=200, l2_regularization=1.0,
                                        categorical_features=[0], random_state=0).fit(D[FEATS].values, D.ret.clip(-0.3, 0.3).values)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=200,
                                         categorical_features=[0], random_state=0).fit(D[FEATS].values, D.hold.values)
    fifth = D[D.pred.notna()].groupby("date").pred.apply(lambda s: s.nlargest(5).iloc[-1] if len(s) >= 5 else s.min())
    joblib.dump({"reg": reg, "clf": clf, "features": FEATS, "boards": BOARDS,
                 "threshold": float(max(fifth.tail(250).median(), 2 * COST)),
                 "need_hold": 0.7 if best.startswith("H2") else None,
                 "trained_through": str(D.date.max().date())}, RESULTS / "honest_model.joblib")
    pd.set_option("display.width", 250)
    print(R[["avg_holdings", "dev_daily_active", "hold_daily_active", "hold_p", "win25_median", "win25_P_ge32",
             "win25_P_ge100", "worst25", "contest_2023", "contest_2024", "contest_2025"]].round(4).to_string())
    print(json.dumps({k: v for k, v in stats.items() if k != "contests"}, indent=1, default=float))
    print({y: round(100 * c["rel"], 1) for y, c in stats["contests"].items()})
    print(yearly.round(2).to_string())


if __name__ == "__main__":
    main()
