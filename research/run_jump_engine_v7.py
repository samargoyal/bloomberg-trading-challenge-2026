"""Jump engine v7: v6's chosen configuration (larger model, execution-aligned target, open exits,
HYBRID entry, US excluded) on a universe extended with India and Saudi Arabia.

Variants: A = without India/Saudi (same as v6 V2, re-fitted on the extended data so both use
identical models), B = with India/Saudi. Choice rule: best 2013-2022 daily active return.
Final tests on the chosen variant: random-sampling (1,000 runs), bootstrap CIs, Newey-West,
deflated Sharpe counting all variants tried in every round.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import inference as inf
import run_jump_engine as rje
from data import DATA, RESULTS
from engine import load_panel
from run_jump_engine import contest_results, random_test, simulate, summarize
from run_jump_engine_v5 import add_features_targets
from run_jump_engine_v6 import fit

TRIALS_SO_FAR = 35


def main():
    p = load_panel("global_plus")
    cal = p.dates
    print(f"panel: {len(p.tickers):,} stocks", flush=True)
    D, _ = rje.build_dataset(p)
    del p
    D = D[D.market != "US"].reset_index(drop=True)
    D = add_features_targets(D, cal)
    print(D.market.value_counts().to_string(), flush=True)
    print("India/Saudi locked at limit:", int(D[D.market.isin(['IN', 'SA'])].at_limit.sum()), flush=True)
    D["m"] = fit(D, "y_exec", pd.Series(True, index=D.index), max_iter=600, learning_rate=0.03, min_samples_leaf=200)
    D[["date", "ticker", "market", "r0", "at_limit", "locked", "oneword", "y", "y_exec", "m"]] \
        .to_parquet(RESULTS / "jump_engine_v7_candidates.parquet")

    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vn = vt.pct_change().shift(-1).fillna(0.0)
    X = D[D.y_exec.notna()].copy()
    X["y"] = X["y_exec"]
    variants = {"A without India/Saudi": ~X.market.isin(["IN", "SA"]), "B with India/Saudi": None}
    rows, series = [], {}
    for name, mask in variants.items():
        S = simulate(X, "m", vn, mask=mask)
        series[name] = S
        rows.append(summarize(name, S))
    R = pd.DataFrame(rows).set_index("variant")
    R.to_csv(RESULTS / "jump_engine_v7.csv")
    pd.set_option("display.width", 260)
    cols = ["avg_holdings", "dev_daily_active", "dev_p", "hold_daily_active", "hold_p", "win25_median",
            "win25_P_ge32", "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]
    print(R[cols].round(4).to_string())
    best = R.dev_daily_active.idxmax()
    S = series[best]
    print(f"\nPre-specified choice (best 2013-2022): {best}")
    S.to_parquet(RESULTS / "jump_engine_v7_best_daily.parquet")
    Xb = X if variants[best] is None else X[variants[best]]
    rt = random_test(Xb, S, vn, runs=1000)
    sr = np.array([series[n].active.mean() / series[n].active.std() for n in series])
    dsr = inf.deflated_sharpe(S.active.values, np.r_[sr, np.full(TRIALS_SO_FAR, np.median(sr))])
    hold = S.active[S.active.index.year >= 2023]
    out = {"choice": best, "contests": contest_results(S), "random_test": rt, "deflated_sharpe": dsr,
           "bootstrap_holdout": inf.bootstrap_test(hold.values, block=10, reps=3000),
           "p_holdout_NW": inf.nw_test(hold.values, 5)["p"]}
    with open(RESULTS / "jump_engine_v7_tests.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out["contests"], indent=1, default=float))
    print("random p:", rt["p_random"], "| holdout NW p:", out["p_holdout_NW"], "| DSR:", round(dsr["dsr"], 4))
    by = Xb[Xb.m > 0.006].groupby("market").y.agg(["size", "mean"])
    print("\nrealised trade return of model-eligible candidates by market:\n", by.round(4).to_string())


if __name__ == "__main__":
    main()
