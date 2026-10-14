"""Will a locked stock still be locked at the close?

Rows: every day a China / Taiwan / Korea WLS stock touched its daily limit (2011 ->).
Features: only what is known before the close (by ~11:40 IST for China):
  opened_at_limit, gap (open vs previous close), streak_before (limit days in a row before today),
  ret5 / ret21 / ret63 to yesterday, vol20 to yesterday, volume yesterday vs 20-day norm,
  price, board (CN10 / CN20 / TW / KR), market heat yesterday (share of that market at the limit),
  day of week.
Not used: today's close, today's full volume, today's low (all unknown before the close).
Target: locked at the close (1) or broke (0).
Value of buying at the limit price: next open / limit price - 1.
Walk-forward: the model for year Y is trained on years before Y only.
Outputs: results/lock_hold_by_decile.csv, results/lock_hold_yearly.csv, results/lock_hold_model.joblib
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data import DATA, RESULTS, load_wls
from run_jump_engine import limit_size, market_of

FEATS = ["board", "opened_at_limit", "gap", "streak_before", "ret5", "ret21", "ret63", "vol20", "volratio_prev",
         "logpx", "heat_prev", "dow"]
BOARDS = {"CN10": 0, "CN20": 1, "TW": 2, "KR": 3}


def build() -> pd.DataFrame:
    w = load_wls()
    ex = dict(zip(w.yahoo, w.exch))
    C = pd.read_parquet(DATA / "intl_close.parquet")
    O = pd.read_parquet(DATA / "intl_open.parquet")
    H = pd.read_parquet(DATA / "intl_high.parquet")
    V = pd.read_parquet(DATA / "intl_volume.parquet")
    cols = [t for t in C.columns if market_of(ex.get(t, "") or "", t.split(".")[0]) in BOARDS]
    mk = pd.Series({t: market_of(ex.get(t, "") or "", t.split(".")[0]) for t in cols})
    C = C[cols].loc["2010-06-01":]
    O, H, V = (x.reindex(index=C.index, columns=cols) for x in (O, H, V))
    pc = C.shift(1)
    lim = pd.DataFrame({t: [limit_size(mk[t], t.split(".")[0], d) for d in C.index] for t in cols}, index=C.index)
    tol = pd.Series({t: 0.005 if mk[t] == "KR" else 0.003 for t in cols})
    edge = pc * (1 + lim - tol)
    touched = H >= edge
    locked = C >= edge
    opened = O >= edge
    s = np.zeros(locked.shape, dtype=np.int16)
    L = locked.fillna(False).values
    for i in range(1, len(L)):
        s[i] = np.where(L[i], s[i - 1] + 1, 0)
    streak = pd.DataFrame(s, index=C.index, columns=cols)
    r = C.pct_change(fill_method=None)
    heat = {}
    for b in BOARDS:
        cs = [t for t in cols if mk[t] == b]
        heat[b] = locked[cs].mean(1).shift(1)
    lv = np.log(V.where(V > 0))
    vratio = (lv - lv.rolling(20, min_periods=10).mean()).shift(1)
    rows = []
    for t in cols:
        d = pd.DataFrame({
            "date": C.index, "ticker": t, "board": BOARDS[mk[t]],
            "touched": touched[t].values, "locked": locked[t].values,
            "opened_at_limit": opened[t].values.astype(float), "gap": (O[t] / pc[t] - 1).values,
            "streak_before": streak[t].shift(1).values,
            "ret5": (C[t].shift(1) / C[t].shift(6) - 1).values, "ret21": (C[t].shift(1) / C[t].shift(22) - 1).values,
            "ret63": (C[t].shift(1) / C[t].shift(64) - 1).values,
            "vol20": r[t].shift(1).rolling(20, min_periods=15).std().values,
            "volratio_prev": vratio[t].values, "logpx": np.log(C[t].shift(1)).values,
            "heat_prev": heat[mk[t]].values, "dow": C.index.dayofweek,
            "ret_from_limit": (O[t].shift(-1) / (pc[t] * (1 + lim[t])) - 1).values,
        })
        rows.append(d[d.touched.fillna(False)])
    D = pd.concat(rows, ignore_index=True)
    D = D[D.ret_from_limit.abs() < 0.6].replace([np.inf, -np.inf], np.nan)
    D["hold"] = D.locked.astype(int)
    return D


def main():
    D = build()
    print(f"limit-touch events: {len(D):,}  ({D.date.min().date()} -> {D.date.max().date()}), "
          f"held to the close: {D.hold.mean():.1%}", flush=True)
    D["p_hold"] = np.nan
    yearly = []
    for Y in range(2013, D.date.dt.year.max() + 1):
        tr = D[D.date < pd.Timestamp(f"{Y}-01-01")]
        te = D.date.dt.year == Y
        if not te.any():
            continue
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=200,
                                           categorical_features=[0], random_state=0)
        m.fit(tr[FEATS].values, tr.hold.values)
        D.loc[te, "p_hold"] = m.predict_proba(D.loc[te, FEATS].values)[:, 1]
        yearly.append({"year": Y, "events": int(te.sum()), "held_%": 100 * D.loc[te, "hold"].mean(),
                       "AUC": roc_auc_score(D.loc[te, "hold"], D.loc[te, "p_hold"])})
    Yt = pd.DataFrame(yearly).set_index("year")
    T = D[D.p_hold.notna()].copy()
    T["decile"] = pd.qcut(T.p_hold, 10, labels=False) + 1
    dec = T.groupby("decile").agg(events=("hold", "size"), predicted_hold_pct=("p_hold", lambda x: 100 * x.mean()),
                                  actual_hold_pct=("hold", lambda x: 100 * x.mean()),
                                  avg_return_if_bought_at_limit_pct=("ret_from_limit", lambda x: 100 * x.mean()),
                                  win_rate_after_costs_pct=("ret_from_limit", lambda x: 100 * (x > 0.006).mean()))
    Yt.to_csv(RESULTS / "lock_hold_yearly.csv")
    dec.to_csv(RESULTS / "lock_hold_by_decile.csv")
    final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=200,
                                           categorical_features=[0], random_state=0).fit(D[FEATS].values, D.hold.values)
    joblib.dump({"model": final, "features": FEATS}, RESULTS / "lock_hold_model.joblib")
    pd.set_option("display.width", 200)
    print("\nOut-of-sample accuracy by year (AUC: 0.5 = coin flip, 1.0 = perfect):")
    print(Yt.round(3).to_string())
    print(f"\nOverall AUC 2013-2026: {roc_auc_score(T.hold, T.p_hold):.3f}")
    print("\nBuying every touch at the limit price, grouped by the model's predicted chance the lock holds:")
    print(dec.round(2).to_string())
    for cut in (0.6, 0.7, 0.8, 0.9):
        s = T[T.p_hold >= cut]
        print(f"  only buy if predicted hold >= {cut:.0%}: {len(s) / len(T):5.1%} of touches, "
              f"held {s.hold.mean():.1%}, avg {100 * s.ret_from_limit.mean():+.2f}%, after 0.6% costs {100 * (s.ret_from_limit.mean() - 0.006):+.2f}%")
    imp = pd.Series(dict(zip(FEATS, [0] * len(FEATS))))
    print("\nWhat predicts a lock holding (held rate by group):")
    print(f"  opened at the limit:      {T[T.opened_at_limit == 1].hold.mean():.1%}  vs not {T[T.opened_at_limit == 0].hold.mean():.1%}")
    for k in (0, 1, 2, 3):
        print(f"  locked {k} day(s) before:  {T[T.streak_before.clip(upper=3) == k].hold.mean():.1%}")


if __name__ == "__main__":
    main()
