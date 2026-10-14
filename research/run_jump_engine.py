"""Daily cross-market "jump engine".

Each trading day t, every WLS stock that rose >= 5% (USD) and is tradeable (price >= $1,
>= $1M median daily value) is a candidate. A gradient-boosting model predicts its return over
the next day (close t -> close t+1) from information known at the close of t:
  market group, today's / recent returns, limit-up flag and streak (China, Taiwan, Korea),
  volume surge, volatility, size, price, 52-week position, and market-wide breadth
  (share of the stock's market jumping today, share of China at limit-up).
Portfolio: the top 5 predictions above a cost hurdle, 20% of current value each, re-chosen
daily; the rest tracks the global index (VT). Cost 0.3% per trade side.

Protocol
  Walk-forward: the model for year Y is trained only on days before 1 Jan Y.
  Development period 2013-2022 (any design decisions); holdout 2023-2026 (reported, not tuned).
Tests: Newey-West t-test of daily active return; random-sampling test (each day the same number
of stocks drawn at random from the same candidate pool, 1,000 runs); stationary bootstrap
confidence intervals; all 25-day windows; the three contest windows vs real leaderboards;
robustness variants; deflated Sharpe ratio across variants.

Outputs: results/jump_engine_*.{csv,parquet,json}
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import inference as inf
from data import DATA, RESULTS, load_wls
from engine import load_panel

THRESH = 0.05
COST = 0.003
K = 5
HURDLE = 2 * COST
FIRST_TEST, DEV_END = 2013, 2022
CONTESTS = {2023: ("2023-10-16", "2023-11-17"), 2024: ("2024-10-14", "2024-11-15"), 2025: ("2025-10-13", "2025-11-14")}
TOP3 = {2023: 0.321, 2024: 1.011, 2025: 1.188}
WIN = {2023: 0.637, 2024: 1.677, 2025: 4.104}
MKTS = ["US", "CN10", "CN20", "HK", "JP", "KR", "TW", "EU", "IN_OTHER_ASIA", "OTHER", "IN", "SA"]
FEATS = ["mkt", "r0", "r1", "r2", "ret5", "ret21", "ret63", "vol20", "vol63", "volratio", "logadv", "logpx",
         "high52", "at_limit", "streak", "limit_size", "mkt_r0", "mkt_breadth", "cn_breadth", "vt_r0", "dow"]
EU = {"LN", "FP", "GY", "SE", "NA", "SQ", "IM", "SS", "SF", "DC", "FH", "BB", "NO", "AV", "PW", "PL", "ID", "GA", "HB", "CK"}


def market_of(exch: str, sym: str) -> str:
    if exch in ("UN", "UW", "UQ", "UR", "UA", "UF", "CT"):
        return "US"
    if exch in ("C1", "C2"):
        return "CN20" if sym.startswith(("688", "300", "301")) else "CN10"
    if exch == "HK":
        return "HK"
    if exch == "JT":
        return "JP"
    if exch in ("KP", "KQ"):
        return "KR"
    if exch == "TT":
        return "TW"
    if exch in EU:
        return "EU"
    if exch in ("IS", "IB"):
        return "IN"
    if exch == "AB":
        return "SA"
    if exch in ("AT", "NZ", "SP", "MK", "TB", "IJ", "PM"):
        return "IN_OTHER_ASIA"
    return "OTHER"


def limit_size(m: str, sym: str, d: pd.Timestamp) -> float:
    if m == "CN10":
        return 0.10
    if m == "CN20":
        if sym.startswith("688"):
            return 0.20
        return 0.20 if d >= pd.Timestamp("2020-08-24") else 0.10
    if m == "TW":
        return 0.10 if d >= pd.Timestamp("2015-06-01") else 0.07
    if m == "KR":
        return 0.30 if d >= pd.Timestamp("2015-06-15") else 0.15
    return 0.0


LOCAL_CLOSE: pd.DataFrame | None = None   # set by live_screen to inject today's live local prices


def build_dataset(p) -> tuple[pd.DataFrame, pd.Series]:
    wls = load_wls()
    exch = dict(zip(wls.yahoo, wls.exch))
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    for a, y in alt.items():
        exch[a] = exch.get(y)
    if (DATA / "missing_map.csv").exists():
        mm = pd.read_csv(DATA / "missing_map.csv").dropna(subset=["yahoo"])
        exch.update(dict(zip(mm.yahoo, mm.exch)))
    tick = list(p.tickers)
    mk = np.array([market_of(exch.get(t, "") or "", t.split(".")[0]) for t in tick])
    mk_code = {m: i for i, m in enumerate(MKTS)}
    T, N = p.r.shape
    dates = p.dates
    r = p.r.astype(np.float64)
    r_next = np.vstack([r[1:], np.full((1, N), np.nan)])
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].reindex(dates).ffill().pct_change().values

    # local-currency returns for limit detection (China, Taiwan, Korea)
    lim_cols = [j for j in range(N) if mk[j] in ("CN10", "CN20", "TW", "KR")]
    if LOCAL_CLOSE is not None:                     # live use: local closes incl. today's live price
        ic = LOCAL_CLOSE
        loc = ic
    else:
        ic = pd.read_parquet(DATA / "intl_close.parquet")
        alt_c = pd.read_parquet(DATA / "intl_alt_close.parquet") if (DATA / "intl_alt_close.parquet").exists() else pd.DataFrame()
        loc = pd.concat([ic, alt_c.loc[:, [c for c in alt_c.columns if c not in ic.columns]]], axis=1)
    cols = [tick[j] for j in lim_cols]
    loc = loc.reindex(columns=cols)
    loc = loc.reindex(loc.index.union(dates)).ffill(limit=3).reindex(dates)
    lr = loc.pct_change(fill_method=None).values
    at_lim = np.zeros((T, N), dtype=bool)
    lim_sz = np.zeros((T, N), dtype=np.float32)
    for k, j in enumerate(lim_cols):
        sym = tick[j].split(".")[0]
        sz = np.array([limit_size(mk[j], sym, d) for d in dates], dtype=np.float32)
        tol = 0.005 if mk[j] == "KR" else 0.003
        at_lim[:, j] = np.nan_to_num(lr[:, k]) >= (sz - tol)
        lim_sz[:, j] = sz
    streak = np.zeros((T, N), dtype=np.int16)
    for t in range(1, T):
        streak[t] = np.where(at_lim[t], streak[t - 1] + 1, 0)
    del loc, lr, ic

    # market-level daily features
    mkt_r0 = np.zeros((T, N), dtype=np.float32)
    mkt_br = np.zeros((T, N), dtype=np.float32)
    for m in MKTS:
        cols_m = np.where(mk == m)[0]
        if len(cols_m) == 0:
            continue
        rm = np.nanmean(r[:, cols_m], 1)
        br = np.nanmean((r[:, cols_m] >= THRESH).astype(float), 1)
        mkt_r0[:, cols_m] = rm[:, None]
        mkt_br[:, cols_m] = br[:, None]
    cn_cols = np.where(np.isin(mk, ["CN10", "CN20"]))[0]
    cn_breadth = at_lim[:, cn_cols].mean(1)

    lag_grp = np.isin(mk, ["IN_OTHER_ASIA", "OTHER"])
    before_cn = np.isin(mk, ["TW", "KR", "JP", "IN_OTHER_ASIA"])
    rows = []
    CH = 1200
    for a in range(0, N, CH):
        cs = slice(a, min(a + CH, N))
        R = pd.DataFrame(r[:, cs])
        P = pd.DataFrame(p.P[:, cs].astype(np.float64))
        PX = p.px[:, cs].astype(np.float64)
        V = pd.DataFrame(p.V[:, cs].astype(np.float64))
        dv = pd.DataFrame(np.log(np.where((PX * V.values) > 0, PX * V.values, np.nan)))
        adv = np.exp(dv.rolling(63, min_periods=40).mean().values)
        lv = np.log(V.where(V > 0))
        vbase = np.exp(lv.shift(1).rolling(20, min_periods=10).mean().values)
        volratio = np.log(V.values / vbase)
        vol20 = R.rolling(20, min_periods=15).std().values * np.sqrt(252)
        vol63 = R.rolling(63, min_periods=40).std().values * np.sqrt(252)
        hi = P.rolling(252, min_periods=120).max().values
        Pv = P.values
        cand = (np.nan_to_num(r[:, cs]) >= THRESH) & (PX >= 1) & (np.nan_to_num(adv) >= 1e6)
        cand[:260] = False
        tt, jj = np.where(cand)
        J = jj + a
        with np.errstate(divide="ignore", invalid="ignore"):
            f = pd.DataFrame({
                "t": tt, "j": J,
                "mkt": [mk_code[mk[x]] for x in J],
                "r0": r[tt, J], "r1": r[tt - 1, J], "r2": r[tt - 2, J],
                "ret5": Pv[tt, jj] / Pv[tt - 5, jj] - 1, "ret21": Pv[tt, jj] / Pv[tt - 21, jj] - 1,
                "ret63": Pv[tt, jj] / Pv[tt - 63, jj] - 1,
                "vol20": vol20[tt, jj], "vol63": vol63[tt, jj], "volratio": volratio[tt, jj],
                "logadv": np.log(adv[tt, jj]), "logpx": np.log(PX[tt, jj]), "high52": Pv[tt, jj] / hi[tt, jj],
                "at_limit": at_lim[tt, J].astype(np.float32), "streak": streak[tt, J].astype(np.float32),
                "limit_size": lim_sz[tt, J],
                # point-in-time: groups mixing time zones use yesterday's market features; markets closing
                # before China use yesterday's China breadth; the global index (US hours) is yesterday's
                "mkt_r0": np.where(lag_grp[J], mkt_r0[tt - 1, J], mkt_r0[tt, J]),
                "mkt_breadth": np.where(lag_grp[J], mkt_br[tt - 1, J], mkt_br[tt, J]),
                "cn_breadth": np.where(before_cn[J], cn_breadth[tt - 1], cn_breadth[tt]),
                "vt_r0": np.where(mk[J] == "US", vt[tt], vt[tt - 1]), "dow": dates[tt].dayofweek,
                "y": r_next[tt, J],
            })
        rows.append(f.replace([np.inf, -np.inf], np.nan))
        print(f"  features: columns {a}-{min(a + CH, N)} -> {len(f):,} candidate rows", flush=True)
    D = pd.concat(rows, ignore_index=True)
    D["date"] = dates[D.t.values]
    D["ticker"] = np.array(tick)[D.j.values]
    D["market"] = mk[D.j.values]
    float_cols = [c for c in FEATS if c not in ("mkt", "dow")] + ["y"]
    D[float_cols] = D[float_cols].astype(np.float32)
    vt_next = pd.Series(np.r_[vt[1:], np.nan], index=dates)
    return D, vt_next


def fit_predict(D: pd.DataFrame) -> pd.Series:
    pred = pd.Series(np.nan, index=D.index)
    years = sorted(set(D.date.dt.year))
    for Y in [y for y in years if y >= FIRST_TEST]:
        tr = D[(D.date < pd.Timestamp(f"{Y}-01-01")) & D.y.notna()]
        te = D.date.dt.year == Y
        if not te.any():
            continue
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300,
                                          l2_regularization=1.0, categorical_features=[0], random_state=0)
        m.fit(tr[FEATS].values, tr.y.clip(-0.3, 0.5).values)
        pred[te] = m.predict(D.loc[te, FEATS].values)
        print(f"  model {Y}: trained on {len(tr):,} rows, predicted {int(te.sum()):,}", flush=True)
    return pred


def simulate(D: pd.DataFrame, score: str, vt_next: pd.Series, k: int = K, hurdle: float = HURDLE,
             cost: float = COST, mask: pd.Series | None = None, lag: int = 0) -> pd.DataFrame:
    """Daily portfolio. Returns per date: holdings count, portfolio return over the next day, index return."""
    X = D if mask is None else D[mask]
    X = X[X[score].notna() & X.y.notna() & (X[score] > hurdle)]
    X = X.sort_values(["date", score], ascending=[True, False])
    top = X.groupby("date").head(k)
    days = vt_next.index[(vt_next.index >= pd.Timestamp(f"{FIRST_TEST}-01-01"))]
    by_day = {d: g for d, g in top.groupby("date")}
    prev: set = set()
    out = []
    for d in days[:-1]:
        g = by_day.get(d)
        names = set(g.ticker) if g is not None else set()
        n = len(names)
        w = 0.2 * n
        ret = float(g.y.mean()) if n else 0.0
        changed = len(names ^ prev)
        c = cost * 0.2 * changed
        idx = float(np.nan_to_num(vt_next.get(d, 0.0)))
        port = w * ret + (1 - w) * idx - c
        out.append({"date": d, "n": n, "port": port, "bench": idx, "active": port - idx})
        prev = names
    S = pd.DataFrame(out).set_index("date")
    return S


def windows(S: pd.DataFrame, step: int = 5, length: int = 25) -> pd.DataFrame:
    gp = (1 + S.port).values
    gi = (1 + S.bench).values
    rows = []
    for a in range(0, len(S) - length, step):
        rows.append({"start": S.index[a], "rel": np.prod(gp[a:a + length]) - np.prod(gi[a:a + length])})
    return pd.DataFrame(rows).set_index("start")


def contest_results(S: pd.DataFrame) -> dict:
    out = {}
    for y, (a, b) in CONTESTS.items():
        s = S.loc[a:b]
        s = s.iloc[:25]
        rel = float(np.prod(1 + s.port) - np.prod(1 + s.bench))
        out[y] = {"rel": rel, "abs": float(np.prod(1 + s.port) - 1), "top3_needed": TOP3[y], "winner": WIN[y],
                  "top3": rel >= TOP3[y], "days": len(s)}
    return out


def random_test(D: pd.DataFrame, S: pd.DataFrame, vt_next: pd.Series, runs: int = 1000, seed: int = 0) -> dict:
    """Each day pick the same number of stocks as the strategy, at random from the same candidate pool."""
    rng = np.random.default_rng(seed)
    pool = D[D.y.notna()].groupby("date").y.apply(lambda s: s.values)
    days = S.index
    n = S.n.reindex(days).values
    idx = S["bench"].values
    sims = np.zeros((runs, len(days)))
    for i, d in enumerate(days):
        if n[i] == 0 or d not in pool.index:
            sims[:, i] = idx[i]
            continue
        ys = pool[d]
        pick = rng.integers(0, len(ys), size=(runs, int(n[i])))
        sims[:, i] = 0.2 * n[i] * ys[pick].mean(1) + (1 - 0.2 * n[i]) * idx[i] - COST * 0.2 * min(2 * n[i], 10)
    act = sims - idx[None, :]
    strat_mean = float(S.active.mean())
    p = (1 + (act.mean(1) >= strat_mean).sum()) / (1 + runs)
    # contest windows under random picking
    cw = {}
    for y, (a, b) in CONTESTS.items():
        m = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
        sel = np.where(m)[0][:25]
        rel = np.prod(1 + sims[:, sel], 1) - np.prod(1 + idx[sel])
        cw[y] = {"random_median": float(np.median(rel)), "random_p_top3": float((rel >= TOP3[y]).mean())}
    return {"p_random": float(p), "random_mean_daily_active": float(act.mean()), "contest": cw}


def summarize(name: str, S: pd.DataFrame) -> dict:
    a = S.active
    dev = a[a.index.year <= DEV_END]
    hold = a[a.index.year > DEV_END]
    W = windows(S)
    Wh = W[W.index.year > DEV_END]
    t_all, t_dev, t_hold = inf.nw_test(a.values, 5), inf.nw_test(dev.values, 5), inf.nw_test(hold.values, 5)
    b = inf.bootstrap_test(a.values, block=10, reps=2000)
    rec = {"variant": name, "days": len(a), "avg_holdings": float(S.n.mean()),
           "daily_active_mean": t_all["mean"], "p_NW": t_all["p"], "ci_lo": b["ci_lo"], "ci_hi": b["ci_hi"],
           "dev_daily_active": t_dev["mean"], "dev_p": t_dev["p"], "hold_daily_active": t_hold["mean"], "hold_p": t_hold["p"],
           "sharpe_daily": float(a.mean() / a.std()),
           "win25_median": float(W.rel.median()), "win25_beat_index": float((W.rel > 0).mean()),
           "win25_P_ge32": float((W.rel >= 0.32).mean()), "win25_P_ge100": float((W.rel >= 1.0).mean()),
           "win25_P_ge119": float((W.rel >= 1.19).mean()),
           "hold_win25_median": float(Wh.rel.median()), "hold_win25_P_ge100": float((Wh.rel >= 1.0).mean()),
           "worst25": float(W.rel.min()), "best25": float(W.rel.max())}
    for y, c in contest_results(S).items():
        rec[f"contest_{y}"] = c["rel"]
        rec[f"top3_{y}"] = c["top3"]
    return rec


def main():
    cache = RESULTS / "jump_engine_candidates.parquet"
    if cache.exists():                                   # reuse the walk-forward predictions
        D = pd.read_parquet(cache)
        print(f"loaded {len(D):,} candidate rows with walk-forward predictions", flush=True)
    else:
        p = load_panel("global")
        print("building candidate dataset ...", flush=True)
        D, _ = build_dataset(p)
        del p
        D["pred"] = fit_predict(D)
        D[["date", "ticker", "market", "r0", "at_limit", "streak", "y", "pred"]].to_parquet(cache)
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vt_next = vt.pct_change().shift(-1).fillna(0.0)
    print(f"candidates by market:\n{D.market.value_counts().to_string()}", flush=True)

    # baselines and variants (pre-specified)
    D["chase"] = D.r0                                    # naive: biggest gainers today
    D["cn_s2"] = np.where((D.streak >= 2) & D.market.isin(["CN10", "CN20"]), D.streak + D.r0, np.nan)
    variants = {
        "ENGINE (model, all markets)": dict(score="pred"),
        "ENGINE ex-China": dict(score="pred", mask=~D.market.isin(["CN10", "CN20"])),
        "ENGINE China only": dict(score="pred", mask=D.market.isin(["CN10", "CN20"])),
        "ENGINE top 3": dict(score="pred", k=3),
        "ENGINE no cost hurdle": dict(score="pred", hurdle=0.0),
        "ENGINE cost 0.6%": dict(score="pred", cost=0.006),
        "NAIVE chase biggest gainers": dict(score="chase", hurdle=0.0),
        "CHINA limit-up streak rule": dict(score="cn_s2", hurdle=0.0),
    }
    res, series = [], {}
    for name, kw in variants.items():
        S = simulate(D, vt_next=vt_next, **kw)
        series[name] = S
        res.append(summarize(name, S))
        print(f"  simulated {name}", flush=True)
    R = pd.DataFrame(res).set_index("variant")
    # deflated Sharpe of the main engine across the variants tried
    sr = np.array([series[n].active.mean() / series[n].active.std() for n in series])
    dsr = inf.deflated_sharpe(series["ENGINE (model, all markets)"].active.values, sr)
    rt = random_test(D, series["ENGINE (model, all markets)"], vt_next)
    R.to_csv(RESULTS / "jump_engine_summary.csv")
    pd.concat({k: v for k, v in series.items()}, axis=1).to_parquet(RESULTS / "jump_engine_daily.parquet")
    W = windows(series["ENGINE (model, all markets)"])
    W.to_csv(RESULTS / "jump_engine_windows.csv")
    with open(RESULTS / "jump_engine_tests.json", "w") as f:
        json.dump({"deflated_sharpe": dsr, "random_test": rt,
                   "contests": contest_results(series["ENGINE (model, all markets)"])}, f, indent=1, default=float)

    pd.set_option("display.width", 260)
    cols = ["avg_holdings", "daily_active_mean", "p_NW", "dev_daily_active", "dev_p", "hold_daily_active", "hold_p",
            "win25_median", "win25_beat_index", "win25_P_ge32", "win25_P_ge100", "worst25", "best25",
            "contest_2023", "contest_2024", "contest_2025", "top3_2023", "top3_2024", "top3_2025"]
    print(R[cols].round(4).to_string())
    print("\nRandom-sampling test (same candidate pool, same number of stocks per day):", json.dumps(rt, indent=1))
    print("Deflated Sharpe:", json.dumps(dsr, indent=1))
    by_mkt = D[D.pred > HURDLE].groupby("market").agg(rows=("y", "size"), mean_next=("y", "mean"), mean_pred=("pred", "mean"))
    print("\nWhere the engine finds opportunities (candidates above hurdle):\n", by_mkt.round(4).to_string())


if __name__ == "__main__":
    main()
