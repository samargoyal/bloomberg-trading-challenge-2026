"""Does Google's TimesFM 3 add anything to the jump engine?

Sample: up to 6,000 non-US engine candidates from 2024-2025 (stratified by day). For each,
TimesFM 3 forecasts the next close from the previous 256 closes (zero-shot). Tests:
  1. Rank correlation (IC) of TimesFM's forecast return with the realised next-day return.
  2. Incremental value: regression of next-day return on the engine's rank AND TimesFM's rank,
     with standard errors clustered by day.
  3. Width of TimesFM's 10-90% band as a volatility forecast vs realised move size.
Caveat: TimesFM 3's pre-training data may include these price histories, which would flatter it.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
import timesfm
from scipy import stats

from data import RESULTS
from engine import load_panel

CTX = 256
N = 6000


def main():
    D = pd.read_parquet(RESULTS / "jump_engine_candidates.parquet")
    D = D[(D.market != "US") & D.y.notna() & D.pred.notna() & D.date.between("2024-01-01", "2025-12-31")]
    rng = np.random.default_rng(0)
    D = D.sample(min(N, len(D)), random_state=0).sort_values("date")
    p = load_panel("global")
    col = {t: i for i, t in enumerate(p.tickers)}
    row = {d: i for i, d in enumerate(p.dates)}
    ctxs, keep = [], []
    for k, (d, tk) in enumerate(zip(D.date, D.ticker)):
        t, j = row[d], col[tk]
        x = p.P[t - CTX + 1:t + 1, j].astype(np.float64)
        if np.isfinite(x).sum() < CTX * 0.9:
            continue
        x = pd.Series(x).ffill().bfill().values
        ctxs.append(x / x[-1])
        keep.append(k)
    D = D.iloc[keep].copy()
    print(f"{len(D)} candidates with {CTX}-day history; loading TimesFM 3 ...", flush=True)
    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cpu")
    t0 = time.time()
    pts, q10, q90 = [], [], []
    for i in range(0, len(ctxs), 256):
        for out in model.predict_batch(ctxs[i:i + 256], horizon=1, return_quantiles=True):
            pts.append(float(out.forecast[0]))
            q10.append(float(out.quantiles[0, 0]))
            q90.append(float(out.quantiles[0, -1]))
        print(f"  {min(i + 256, len(ctxs))}/{len(ctxs)}", flush=True)
    print(f"forecasts done in {time.time() - t0:.0f}s", flush=True)
    D["tfm_ret"] = np.array(pts) - 1.0
    D["tfm_width"] = np.array(q90) - np.array(q10)
    ic, p_ic = stats.spearmanr(D.tfm_ret, D.y)
    ic_e, p_e = stats.spearmanr(D.pred, D.y)
    D["rank_pred"] = D.groupby("date").pred.rank(pct=True)
    D["rank_tfm"] = D.groupby("date").tfm_ret.rank(pct=True)
    X = sm.add_constant(D[["rank_pred", "rank_tfm"]].fillna(0.5))
    fit = sm.OLS(D.y.clip(-0.3, 0.5), X).fit(cov_type="cluster", cov_kwds={"groups": D.date.factorize()[0]})
    w_ic, w_p = stats.spearmanr(D.tfm_width, D.y.abs(), nan_policy="omit")
    print(f"\nIC of TimesFM forecast with next-day return: {ic:+.3f} (p={p_ic:.3f})   engine IC: {ic_e:+.3f} (p={p_e:.3g})")
    print("Incremental regression (next-day return on engine rank and TimesFM rank, day-clustered):")
    print(fit.summary2().tables[1].round(4).to_string())
    print(f"TimesFM 10-90% width vs realised |move|: rank corr {w_ic:+.3f} (p={w_p:.3g})")
    D.to_csv(RESULTS / "timesfm_test.csv", index=False)


if __name__ == "__main__":
    main()
