"""Jump engine, improvement round. Decisions use the development period (2013-2022) only.

Variants (each run with BASE and HYBRID execution):
  E0  baseline engine (model prediction)
  E1  baseline, US candidates excluded (model overestimates US next-day returns)
  E2  walk-forward per-market calibration: score = pred - market bias, where the bias is the mean
      (pred - realised) of above-hurdle predictions in that market in all PRIOR years
  E3  calibration + US excluded
Selection rule fixed in advance: pick the variant with the best HYBRID daily active return in
2013-2022; report its holdout (2023-2026) and contest results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import DATA, RESULTS
from engine import load_panel
from run_jump_engine import DEV_END, HURDLE, contest_results, simulate, summarize, windows


def add_y2(D: pd.DataFrame) -> pd.DataFrame:
    f = RESULTS / "jump_engine_candidates_y2.parquet"
    if f.exists():
        return pd.read_parquet(f)
    p = load_panel("global")
    col = {t: i for i, t in enumerate(p.tickers)}
    row = {d: i for i, d in enumerate(p.dates)}
    ti, ji = D.date.map(row).values, D.ticker.map(col).values
    ok = ti + 2 < len(p.dates)
    y2 = np.full(len(D), np.nan, dtype=np.float32)
    y2[ok] = p.r[ti[ok] + 2, ji[ok]]
    D = D.assign(y2=y2)
    D.to_parquet(f)
    return D


def calibrate(D: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=D.index)
    yrs = D.date.dt.year
    for Y in sorted(yrs.unique()):
        past = D[(yrs < Y) & (D.pred > HURDLE) & D.y.notna() & D.pred.notna()]
        bias = (past.pred - past.y).groupby(past.market).mean() if len(past) else pd.Series(dtype=float)
        cur = yrs == Y
        out[cur] = D.loc[cur, "pred"] - D.loc[cur, "market"].map(bias).fillna(0.0)
    return out


def main():
    D = add_y2(pd.read_parquet(RESULTS / "jump_engine_candidates.parquet"))
    D["cal"] = calibrate(D)
    vt = pd.read_parquet(DATA / "bench_close.parquet")["VT"].dropna()
    days = pd.DatetimeIndex(sorted(D.date.unique()))
    vt = vt.reindex(vt.index.union(days)).ffill().reindex(days)
    vt_next = vt.pct_change().shift(-1).fillna(0.0)
    locked = (D.at_limit == 1) & D.market.isin(["CN10", "CN20", "TW", "KR"])
    H = D.copy()
    H["y"] = np.where(locked, H["y"], H["y2"])
    exUS = D.market != "US"
    variants = {"E0 baseline": ("pred", None), "E1 ex-US": ("pred", exUS),
                "E2 calibrated": ("cal", None), "E3 calibrated ex-US": ("cal", exUS)}
    rows, series = [], {}
    for name, (score, mask) in variants.items():
        for ex, data in (("BASE", D), ("HYBRID", H)):
            S = simulate(data, score, vt_next, mask=mask)
            series[(name, ex)] = S
            rows.append(summarize(f"{name} | {ex}", S))
    R = pd.DataFrame(rows).set_index("variant")
    R.to_csv(RESULTS / "jump_engine_v2.csv")
    pd.set_option("display.width", 260)
    cols = ["avg_holdings", "dev_daily_active", "dev_p", "hold_daily_active", "hold_p", "win25_median",
            "win25_beat_index", "win25_P_ge32", "win25_P_ge100", "contest_2023", "contest_2024", "contest_2025"]
    print(R[cols].round(4).to_string())
    hyb = R[R.index.str.endswith("HYBRID")]
    best = hyb.dev_daily_active.idxmax()
    print(f"\nPre-specified choice (best HYBRID development-period result): {best}")
    S = series[(best.split(" | ")[0], "HYBRID")]
    W = windows(S)
    Wh = W[W.index.year > DEV_END]
    print(f"Holdout 2023-2026 five-week windows: median {Wh.rel.median():+.1%}, beat index {(Wh.rel > 0).mean():.0%}, "
          f"P(>=+32%) {(Wh.rel >= 0.32).mean():.0%}, P(>=+100%) {(Wh.rel >= 1).mean():.0%}")
    for y, c in contest_results(S).items():
        print(f"  contest {y}: {c['rel']:+.0%} (top 3 needed {c['top3_needed']:+.0%}, winner {c['winner']:+.0%})")
    S.to_parquet(RESULTS / "jump_engine_v2_best_daily.parquet")


if __name__ == "__main__":
    main()
