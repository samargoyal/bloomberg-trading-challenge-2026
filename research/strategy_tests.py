"""Stress-test battery for the live plan (Taiwan + Korea + China, locked stocks only, walk-forward
v7 model, honest outcomes: held through holidays/suspensions, no outcome filters).

T1  recent performance: month by month 2025-2026, last 20 / 60 / 120 trading days
T2  trading costs: 0.3% (base), 0.5%, 0.75%, 1.0% per side
T3  worse fills: every buy 0.5% / 1% / 2% above the price assumed
T4  failed fills: 10% / 25% / 50% of picks do not fill (cash that day)
T5  timing haircut measured with 5-minute data: 20% of Taiwan picks missed (late locks),
    2% of picks break after the buy (next-open return -4%)
T6  number of slots: 3, 4, 5 (base), 7, 10 at 20% / 1-over-slots each
T7  cutoff: 25th, 50th (base), 75th percentile of the daily 5th-best score
T8  day of week (Friday picks are held over the weekend)
T9  simple rules without the model (opened locked / 2+ day streak / any lock)
T10 contest Monte Carlo for the remaining 19 trading days (20 Oct - 13 Nov): block bootstrap
    of daily returns from 2013-2026, 2023-2026 and the last 12 months
T11 worst periods: losing streaks, longest drawdown, worst 19-day windows
Outputs: results/tests_*.csv and results/tests_summary.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import inference as inf
from data import DATA, RESULTS
from full_stats import drawdown
from lookahead_audit import honest_outcomes
from sequential_rule import CLOSE_ORDER

COST = 0.003
LIVE_MKTS = ["TW", "KR", "CN10", "CN20"]
LEVELS = {"+22% (~5th 2023)": 0.22, "+32% (3rd 2023)": 0.32, "+36% (~7th 2025)": 0.36, "+64% (1st 2023)": 0.64,
          "+70% (~6th 2024)": 0.70, "+101% (3rd 2024)": 1.01, "+119% (3rd 2025)": 1.19, "+168% (1st 2024)": 1.68}
REMAINING_DAYS = 19


def load():
    D = pd.read_parquet(RESULTS / "jump_engine_v7_candidates.parquet")
    cal = pd.read_parquet(DATA / "bench_close.parquet")["SPY"].dropna().loc["2005-01-01":].index
    D = honest_outcomes(D, cal)
    D = D[D.market.isin(LIVE_MKTS) & D.m.notna()].copy()
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vn = vt.reindex(vt.index.union(days)).ffill().reindex(days).pct_change().shift(-1).fillna(0.0)
    fifth = D.groupby("date").m.apply(lambda s: s.nlargest(5).iloc[-1] if len(s) >= 5 else s.min())
    return D, vn, fifth


def sim(D, vn, fifth, q=0.5, slots=5, w=0.2, cost=COST, extra=0.0, fail=0.0, locked_only=True,
        score="m", mask=None, ret="y_honest", seed=0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    X = D if mask is None else D[mask]
    if locked_only:
        X = X[X.locked]
    if score == "m":
        thr = fifth.rolling(250, min_periods=120).quantile(q).shift(1)
        X = X[X.m >= np.maximum(X.date.map(thr), 0.006)]
        X = X.assign(sc=X.m)
    else:
        X = X.assign(sc=X[score])
    X = X[X.date >= "2013-01-01"].assign(order=lambda x: x.market.map(CLOSE_ORDER))
    P = X.sort_values(["date", "order", "sc"], ascending=[True, True, False]).groupby("date").head(slots).copy()
    P["r"] = P[ret] - extra
    if fail > 0:
        P = P[rng.random(len(P)) >= fail]
    by = {d: g for d, g in P.groupby("date")}
    out, prev = [], set()
    for d in vn.index[(vn.index >= "2013-01-01")][:-1]:
        g = by.get(d)
        names = set(g.ticker) if g is not None else set()
        n = len(names)
        port = w * n * (float(g.r.mean()) if n else 0.0) + (1 - w * n) * vn[d] - cost * w * len(names ^ prev)
        out.append({"date": d, "n": n, "port": port, "bench": vn[d], "active": port - vn[d]})
        prev = names
    return pd.DataFrame(out).set_index("date"), P


def contest(S, start, n=25) -> float:
    s = S.loc[start:].iloc[:n]
    return float((1 + s.port).prod() - (1 + s.bench).prod())


def row(name, S, P, cost=COST) -> dict:
    eq = (1 + S.port).cumprod()
    net = P.r - 2 * cost
    W = []
    gp, gb = (1 + S.port).values, (1 + S.bench).values
    for i in range(0, len(S) - 25, 5):
        W.append(np.prod(gp[i:i + 25]) - np.prod(gb[i:i + 25]))
    W = np.array(W)
    hold = S.active[S.index.year >= 2023]
    return {"test": name, "trades": len(P), "trade_win_%": 100 * (net > 0).mean(), "avg_trade_%": 100 * net.mean(),
            "daily_vs_index_%": 100 * S.active.mean(), "p_2023_26": inf.nw_test(hold.values, 5)["p"],
            "max_dd_%": 100 * drawdown(eq)[0], "5wk_median_%": 100 * np.median(W), "5wk_beat_%": 100 * (W > 0).mean(),
            "5wk_P>=32%": 100 * (W >= 0.32).mean(), "5wk_P>=100%": 100 * (W >= 1).mean(), "5wk_worst_%": 100 * W.min(),
            "c2023_%": 100 * contest(S, "2023-10-16"), "c2024_%": 100 * contest(S, "2024-10-14"),
            "c2025_%": 100 * contest(S, "2025-10-13")}


def monte_carlo(S: pd.DataFrame, days: int, runs: int = 20000, block: int = 5, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    pr, br = S.port.values, S.bench.values
    n = len(pr)
    res = np.empty(runs)
    for k in range(runs):
        idx = []
        while len(idx) < days:
            s = rng.integers(0, n - block)
            idx.extend(range(s, s + block))
        idx = np.array(idx[:days])
        res[k] = np.prod(1 + pr[idx]) - np.prod(1 + br[idx])
    out = {"median_%": 100 * np.median(res), "p10_%": 100 * np.percentile(res, 10), "p90_%": 100 * np.percentile(res, 90),
           "P(beat index)": float((res > 0).mean())}
    for lab, lv in LEVELS.items():
        out[f"P(>= {lab})"] = float((res >= lv).mean())
    return out


def main():
    D, vn, fifth = load()
    print(f"candidates in live markets: {len(D):,}", flush=True)
    base_S, base_P = sim(D, vn, fifth)
    rows = [row("BASE live plan", base_S, base_P)]
    summary = {}

    # T1 recent performance
    m = base_S.loc["2025-01-01":]
    pm = base_P[base_P.date >= "2025-01-01"]
    monthly = pd.DataFrame({
        "trades": pm.groupby(pm.date.dt.to_period("M")).size(),
        "trade_win_%": pm.groupby(pm.date.dt.to_period("M")).apply(lambda g: 100 * ((g.r - 2 * COST) > 0).mean()),
        "avg_trade_%": pm.groupby(pm.date.dt.to_period("M")).apply(lambda g: 100 * (g.r - 2 * COST).mean()),
        "month_vs_index_%": m.groupby(m.index.to_period("M")).apply(lambda s: 100 * ((1 + s.port).prod() - (1 + s.bench).prod())),
    })
    monthly.to_csv(RESULTS / "tests_monthly.csv")
    for n in (20, 60, 120):
        s = base_S.iloc[-n:]
        p = base_P[base_P.date >= s.index[0]]
        summary[f"last_{n}_days"] = {"vs_index_%": 100 * ((1 + s.port).prod() - (1 + s.bench).prod()),
                                     "trades": len(p), "trade_win_%": 100 * ((p.r - 2 * COST) > 0).mean(),
                                     "avg_trade_%": 100 * (p.r - 2 * COST).mean(), "from": str(s.index[0].date())}
    print("T1 done", flush=True)

    # T2-T7
    for c in (0.005, 0.0075, 0.01):
        S, P = sim(D, vn, fifth, cost=c)
        rows.append(row(f"T2 cost {100 * c:.2g}% per side", S, P, cost=c))
    for e in (0.005, 0.01, 0.02):
        S, P = sim(D, vn, fifth, extra=e)
        rows.append(row(f"T3 buys {100 * e:.2g}% worse", S, P))
    for f in (0.10, 0.25, 0.50):
        S, P = sim(D, vn, fifth, fail=f)
        rows.append(row(f"T4 {100 * f:.0f}% of buys fail", S, P))
    # T5 timing haircut
    rng = np.random.default_rng(5)
    Dt = D.copy()
    tw_miss = (Dt.market == "TW") & (rng.random(len(Dt)) < 0.20)
    Dt = Dt[~tw_miss].copy()
    brk = rng.random(len(Dt)) < 0.02
    Dt.loc[brk, "y_honest"] = -0.04
    S, P = sim(Dt, vn, fifth)
    rows.append(row("T5 timing haircut (5-min data)", S, P))
    for k in (3, 4, 7, 10):
        S, P = sim(D, vn, fifth, slots=k, w=min(0.2, 1 / k))
        rows.append(row(f"T6 {k} slots x {100 * min(0.2, 1 / k):.0f}%", S, P))
    for q in (0.25, 0.75):
        S, P = sim(D, vn, fifth, q=q)
        rows.append(row(f"T7 cutoff {int(100 * q)}th pct", S, P))
    print("T2-T7 done", flush=True)

    # T8 day of week
    dow = base_P.groupby(base_P.date.dt.day_name()).apply(
        lambda g: pd.Series({"trades": len(g), "trade_win_%": 100 * ((g.r - 2 * COST) > 0).mean(),
                             "avg_trade_%": 100 * (g.r - 2 * COST).mean()}))
    dow.to_csv(RESULTS / "tests_dayofweek.csv")

    # T9 simple rules (no model): rank by streak then today's gain
    D["simple"] = D.r0
    for name, msk in (("T9 rule: any lock", None), ("T9 rule: opened locked", D.oneword == 1)):
        S, P = sim(D, vn, fifth, score="simple", mask=msk)
        rows.append(row(name, S, P))
    print("T8-T9 done", flush=True)

    R = pd.DataFrame(rows).set_index("test")
    R.to_csv(RESULTS / "tests_battery.csv")

    # T10 contest Monte Carlo (base and timing-haircut)
    mc = {}
    St, _ = sim(Dt, vn, fifth)
    for lab, s in (("2013-2026", base_S), ("2023-2026", base_S.loc["2023":]), ("last 12 months", base_S.iloc[-252:]),
                   ("last 12 months, timing haircut", St.iloc[-252:])):
        mc[lab] = monte_carlo(s, REMAINING_DAYS)
    MC = pd.DataFrame(mc).T
    MC.to_csv(RESULTS / "tests_montecarlo.csv")

    # T11 worst periods
    lose = (base_S.port < 0).astype(int).values
    run = best = 0
    for x in lose:
        run = run + 1 if x else 0
        best = max(best, run)
    W19 = []
    gp, gb = (1 + base_S.port).values, (1 + base_S.bench).values
    for i in range(0, len(base_S) - REMAINING_DAYS):
        W19.append((base_S.index[i], np.prod(gp[i:i + REMAINING_DAYS]) - np.prod(gb[i:i + REMAINING_DAYS])))
    W19 = pd.DataFrame(W19, columns=["start", "rel"]).set_index("start")
    dd, peak, rec, length = drawdown((1 + base_S.port).cumprod())
    summary["worst"] = {"longest_losing_streak_days": int(best), "max_drawdown_%": 100 * dd, "drawdown_peak": str(peak.date()),
                        "recovered": str(rec.date()) if rec is not None else "no", "drawdown_length_days": int(length),
                        "worst_19day_%": 100 * float(W19.rel.min()), "worst_19day_start": str(W19.rel.idxmin().date()),
                        "share_19day_negative_%": 100 * float((W19.rel < 0).mean())}
    json.dump(summary, open(RESULTS / "tests_summary.json", "w"), indent=1, default=float)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print("\nBATTERY:\n", R.round(2).to_string())
    print("\nT1 MONTHLY (2025-2026):\n", monthly.round(2).to_string())
    print("\nT1 RECENT:", json.dumps({k: v for k, v in summary.items() if k.startswith("last")}, indent=1, default=float))
    print("\nT8 DAY OF WEEK:\n", dow.round(2).to_string())
    print("\nT10 MONTE CARLO, remaining 19 trading days:\n", MC.round(3).to_string())
    print("\nT11 WORST:", json.dumps(summary["worst"], indent=1, default=float))


if __name__ == "__main__":
    main()
