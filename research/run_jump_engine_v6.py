"""Jump engine v6: one more pre-registered round of upgrades on top of v5 (m2, ex-US, open exits).

Variants (all ex-US, execution-aligned target, open exits, HYBRID entry):
  V1  v5 baseline (candidates up >= 5%, hurdle 0.6%)
  V2  larger model (600 trees, learning rate 0.03, min leaf 200)
  V3  ensemble: mean of the day-ranks of the close-to-close model (m1) and the v5 model (m2)
  V4  wider pool: candidates up >= 3%, model trained on that pool
  V5  lower hurdle 0.3%
Choice rule fixed in advance: best 2013-2022 daily active return. Then: holdout, contests,
random-sampling test, bootstrap CI, and the deflated Sharpe ratio counting every variant tried in
all rounds (v1-v6).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import inference as inf
import run_jump_engine as rje
from data import DATA, RESULTS
from engine import load_panel
from run_jump_engine import FIRST_TEST, contest_results, random_test, simulate, summarize, windows
from run_jump_engine_v3 import FEATS3
from run_jump_engine_v5 import add_features_targets

CACHE = RESULTS / "jump_engine_v6_full.parquet"
TRIALS_SO_FAR = 30          # variants simulated in earlier rounds (v1 8, timing 3, v2 8, v3 4, exits 3, v5 4)


def build():
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    rje.THRESH = 0.03
    p = load_panel("global")
    cal = p.dates
    D, _ = rje.build_dataset(p)
    del p
    D = D[D.market != "US"].reset_index(drop=True)
    D = add_features_targets(D, cal)
    D.to_parquet(CACHE)
    return D


def fit(D: pd.DataFrame, target: str, train_mask: pd.Series, **kw) -> pd.Series:
    params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300, l2_regularization=1.0)
    params.update(kw)
    pred = pd.Series(np.nan, index=D.index)
    yrs = D.date.dt.year
    for Y in sorted(y for y in yrs.unique() if y >= FIRST_TEST):
        tr = D[train_mask & (D.date < pd.Timestamp(f"{Y}-01-01")) & D[target].notna()]
        te = yrs == Y
        mdl = HistGradientBoostingRegressor(categorical_features=[0], random_state=0, **params)
        mdl.fit(tr[FEATS3].values, tr[target].clip(-0.3, 0.5).values)
        pred[te] = mdl.predict(D.loc[te, FEATS3].values)
    print(f"  fitted {target} {kw or ''}", flush=True)
    return pred


def main():
    D = build()
    print(f"candidates (>= 3%, ex-US): {len(D):,}", flush=True)
    five = D.r0 >= 0.05
    D["m1"] = fit(D, "y", five)
    D["m2"] = fit(D, "y_exec", five)
    D["m2_big"] = fit(D, "y_exec", five, max_iter=600, learning_rate=0.03, min_samples_leaf=200)
    D["m2_wide"] = fit(D, "y_exec", pd.Series(True, index=D.index))
    r1 = D.groupby("date").m1.rank(pct=True)
    r2 = D.groupby("date").m2.rank(pct=True)
    D["ens"] = np.where(D.m2 > 0.006, (r1 + r2) / 2 * 0.05, -1)       # rank score, gated by v5's own hurdle
    D[["date", "ticker", "market", "r0", "locked", "oneword", "y", "y_exec", "m1", "m2", "m2_big", "m2_wide", "ens"]] \
        .to_parquet(RESULTS / "jump_engine_v6_candidates.parquet")

    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vn = vt.pct_change().shift(-1).fillna(0.0)
    X = D[D.y_exec.notna()].copy()
    X["y"] = X["y_exec"]
    variants = {
        "V1 v5 baseline": dict(score="m2", mask=X.r0 >= 0.05),
        "V2 larger model": dict(score="m2_big", mask=X.r0 >= 0.05),
        "V3 ensemble m1+m2": dict(score="ens", mask=X.r0 >= 0.05, hurdle=0.0),
        "V4 wider pool (>= 3%)": dict(score="m2_wide"),
        "V5 lower hurdle 0.3%": dict(score="m2", mask=X.r0 >= 0.05, hurdle=0.003),
    }
    rows, series = [], {}
    for name, kw in variants.items():
        S = simulate(X, vt_next=vn, **kw)
        series[name] = S
        rows.append(summarize(name, S))
    R = pd.DataFrame(rows).set_index("variant")
    R.to_csv(RESULTS / "jump_engine_v6.csv")
    pd.set_option("display.width", 260)
    cols = ["avg_holdings", "dev_daily_active", "dev_p", "hold_daily_active", "hold_p", "win25_median",
            "win25_P_ge32", "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]
    print(R[cols].round(4).to_string())
    best = R.dev_daily_active.idxmax()
    S = series[best]
    print(f"\nPre-specified choice (best 2013-2022): {best}")
    S.to_parquet(RESULTS / "jump_engine_final_daily.parquet")

    kw = variants[best]
    Xb = X if "mask" not in kw else X[kw["mask"]]
    rt = random_test(Xb[Xb[kw["score"]].notna()], S, vn, runs=1000)
    sr_trials = np.array([series[n].active.mean() / series[n].active.std() for n in series])
    sr_trials = np.r_[sr_trials, np.full(TRIALS_SO_FAR, np.median(sr_trials))]
    dsr = inf.deflated_sharpe(S.active.values, sr_trials)
    b = inf.bootstrap_test(S.active.values, block=10, reps=3000)
    hold = S.active[S.active.index.year >= 2023]
    bh = inf.bootstrap_test(hold.values, block=10, reps=3000)
    out = {"choice": best, "contests": contest_results(S), "random_test": rt, "deflated_sharpe": dsr,
           "bootstrap_all": b, "bootstrap_holdout": bh, "p_holdout_NW": inf.nw_test(hold.values, 5)["p"]}
    with open(RESULTS / "jump_engine_final_tests.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
