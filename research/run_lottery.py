"""Right-tail ("lottery ticket") model for a winner-take-all contest.

Objective: maximise P(relative return >= +60% in 25 trading days), the score past winners
needed, instead of average active return.

Model: probability that a stock rises >= +50% in the next 25 trading days, from features known
at the close of day t (volatility, skew, max daily move, momentum horizons, volume surge, price,
liquidity, 52-week range, beta, earnings reaction). Portfolio = top 5 by probability, 20% each.

Walk-forward: for test year Y the model is trained only on windows that ENDED before 1 Jan Y.
Pre-specified: gradient boosting is the main model; logistic regression on ranks is a check.

Inference: on the same test windows, 2,000 random 5-stock strategies from the same tradeable
pool give the null distribution of hit counts (Monte Carlo p-value).

Outputs: results/lottery_summary.csv, lottery_windows.parquet, lottery_today.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from data import RESULTS, load_wls
from engine import load_panel, validated_mask

HOLD = 25
LABEL = 0.50
TARGETS = (0.36, 0.60, 1.00)
FIRST_TEST_YEAR = 2008
N_RANDOM = 2000
FEATS = ["vol21", "vol63", "max21", "min21", "skew63", "ret5", "ret21", "ret63", "mom12_1", "high52", "low52",
         "logpx", "logdv", "vsurge", "beta", "ear", "is_us"]


def features(p, t, is_us) -> pd.DataFrame:
    r63 = p.r[t - 62:t + 1].astype(np.float64)
    r21 = r63[-21:]
    mu = np.nanmean(r63, 0)
    x = r63 - mu
    m2, m3 = np.nanmean(x ** 2, 0), np.nanmean(x ** 3, 0)
    P = p.P
    win = P[t - 251:t + 1]
    s = p.signals(t, horizon=HOLD)
    v5 = np.nanmean(p.V[t - 4:t + 1], 0)
    base = p.geo_mean_volume(t - 130, t - 4)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = {
            "vol21": np.nanstd(r21, 0) * np.sqrt(252), "vol63": np.nanstd(r63, 0) * np.sqrt(252),
            "max21": np.nanmax(r21, 0), "min21": np.nanmin(r21, 0), "skew63": m3 / m2 ** 1.5,
            "ret5": P[t] / P[t - 5] - 1, "ret21": P[t] / P[t - 21] - 1, "ret63": P[t] / P[t - 63] - 1,
            "mom12_1": s["MOM12_1"], "high52": P[t] / np.nanmax(win, 0), "low52": P[t] / np.nanmin(win, 0),
            "logpx": np.log(p.px[t]), "logdv": np.log(p.dollar_volume(t)), "vsurge": np.log(v5 / base),
            "beta": s["BETA"], "ear": s["EAR"], "is_us": is_us.astype(float),
        }
    return pd.DataFrame(f)


def window_frame(p, t, is_us, need_label=True) -> tuple[pd.DataFrame, float]:
    tradeable = p.eligible(t, min_price=1.0, min_dv=1e6)
    df = features(p, t, is_us)
    df["col"] = np.arange(len(df))
    ew = np.nan
    if need_label:
        fwd = p.P[t + HOLD] / p.P[t] - 1
        sm = validated_mask(p, t) & np.isfinite(fwd)
        ew = float(np.mean(fwd[sm]))
        df["fwd"] = fwd
        tradeable &= np.isfinite(fwd)
    df = df[tradeable].replace([np.inf, -np.inf], np.nan)
    df[FEATS] = df[FEATS].astype(np.float32)
    return df, ew


def fit_models(train: pd.DataFrame, rng) -> tuple:
    y = (train["fwd"] >= LABEL).values
    keep = y | (rng.random(len(y)) < 0.15)            # all positives + 15% of negatives: ranking is unaffected
    X, yk = train.loc[keep, FEATS], y[keep]
    gbm = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=300, l2_regularization=1.0, random_state=0)
    gbm.fit(X, yk)
    R = X.rank(pct=True).fillna(0.5)
    lr = LogisticRegression(C=0.5, max_iter=2000).fit(R, yk)
    return gbm, lr, X


def lr_score(lr, Xref: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Rank-transform X against its own cross-section (same transform as training rows)."""
    return lr.decision_function(X.rank(pct=True).fillna(0.5))


def main():
    p = load_panel("global")
    is_us = getattr(p, "is_us")
    tour = pd.read_parquet(RESULTS / "tournament_global.parquet")
    first = 300
    me = [r for r in p.me_rows if first <= r and r + HOLD <= p.last]
    train_rows = sorted(set(me) | {r + 10 for r in me if r + 10 + HOLD <= p.last})
    comp = [t for t in (p.rows_on_or_after(f"{y}-10-12") - 1 for y in range(2002, 2026)) if t >= first]
    eval_rows = sorted(set(r for r in me if p.dates[r].year >= FIRST_TEST_YEAR) |
                       set(c for c in comp if p.dates[c].year >= FIRST_TEST_YEAR))
    all_rows = sorted(set(train_rows) | set(eval_rows))

    print(f"building {len(all_rows)} windows", flush=True)
    frames, ews = {}, {}
    for i, t in enumerate(all_rows):
        df, ew = window_frame(p, t, is_us)
        df["t"] = t
        df["end_date"] = p.dates[t + HOLD]
        frames[t], ews[t] = df, ew
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(all_rows)}", flush=True)

    rng = np.random.default_rng(2026)
    rows = []
    rand_hits = {k: np.zeros(N_RANDOM) for k in TARGETS}
    rand_win = np.zeros(N_RANDOM)
    for Y in range(FIRST_TEST_YEAR, 2026):
        cutoff = pd.Timestamp(f"{Y}-01-01")
        train = pd.concat([frames[t] for t in train_rows if p.dates[t + HOLD] < cutoff], ignore_index=True)
        gbm, lr, Xtr = fit_models(train, rng)
        test = [t for t in eval_rows if p.dates[t].year == Y]
        for t in test:
            df = frames[t]
            ew = ews[t]
            rel = df["fwd"].values - ew
            sc = {"GBM": gbm.predict_proba(df[FEATS])[:, 1], "LOGIT": lr_score(lr, Xtr, df[FEATS])}
            rec = {"date": p.dates[t], "year": Y, "is_comp": t in comp, "regular": t in me, "ew": ew,
                   "pool": len(df), "base_rate": float((df["fwd"] >= LABEL).mean())}
            ok = ((df["ret21"] >= -0.4) & (df["high52"] >= 0.3)).values   # drop crash names (survivorship / data errors)
            sc["GBM_F"] = np.where(ok, sc["GBM"], -np.inf)
            for name, s in sc.items():
                pick = np.argsort(-s)[:5]
                rec[name] = float(rel[pick].mean())
                rec[name + "_names"] = ",".join(p.tickers[df["col"].values[pick]])
            # random 5-stock teams from the same tradeable pool
            draws = rel[rng.integers(0, len(rel), size=(N_RANDOM, 5))].mean(1)
            for k in TARGETS:
                rec[f"rand_p{int(k * 100)}"] = float((draws >= k).mean())
            if t in me:
                for k in TARGETS:
                    rand_hits[k] += draws >= k
                if t in tour.index:
                    rand_win += draws >= tour.loc[p.dates[t], "win"]
            if p.dates[t] in tour.index:
                tr = tour.loc[p.dates[t]]
                for c in ("win", "top1pct", "top10pct", "MOM:5", "MOM:5:weekly", "VOL:5", "BETA:5", "EAR:5:weekly"):
                    rec[c] = float(tr[c]) if c in tr.index else np.nan
            rows.append(rec)
        print(f"  test year {Y}: {len(test)} windows, trained on {len(train):,} stock-windows", flush=True)

    W = pd.DataFrame(rows).set_index("date")
    W.to_parquet(RESULTS / "lottery_windows.parquet")
    reg = W[W.regular]
    summ = []
    for name in ("GBM", "GBM_F", "LOGIT", "MOM:5", "MOM:5:weekly", "BETA:5", "VOL:5", "EAR:5:weekly"):
        x = reg[name].dropna()
        row = {"strategy": name, "windows": len(x), "mean_rel": x.mean(), "median_rel": x.median(),
               "share_beating_index": (x > 0).mean(), "worst": x.min(), "best": x.max()}
        for k in TARGETS:
            hits = int((x >= k).sum())
            row[f"hits_ge{int(k * 100)}"] = hits
            row[f"P_ge{int(k * 100)}"] = hits / len(x)
            if len(x) == len(reg):
                row[f"p_random_ge{int(k * 100)}"] = (1 + (rand_hits[k] >= hits).sum()) / (1 + N_RANDOM)
        wins = int((x >= reg.loc[x.index, "win"]).sum())
        row["beats_sim_winner"] = wins
        row["p_random_beats_winner"] = (1 + (rand_win >= wins).sum()) / (1 + N_RANDOM) if len(x) == len(reg) else np.nan
        summ.append(row)
    rnd = {"strategy": "RANDOM 5 stocks (expected)", "windows": len(reg)}
    for k in TARGETS:
        rnd[f"P_ge{int(k * 100)}"] = reg[f"rand_p{int(k * 100)}"].mean()
        rnd[f"hits_ge{int(k * 100)}"] = rand_hits[k].mean()
    rnd["beats_sim_winner"] = rand_win.mean()
    summ.append(rnd)
    S = pd.DataFrame(summ).set_index("strategy")
    S.to_csv(RESULTS / "lottery_summary.csv")

    # ---------- today's picks: train on everything with a known outcome ----------
    full = pd.concat([frames[t] for t in train_rows], ignore_index=True)
    gbm, lr, Xtr = fit_models(full, rng)
    today, _ = window_frame(p, p.last, is_us, need_label=False)
    today["prob"] = gbm.predict_proba(today[FEATS])[:, 1]
    today["logit"] = lr_score(lr, Xtr, today[FEATS])
    today["yahoo"] = p.tickers[today["col"].values]
    wls = load_wls().dropna(subset=["yahoo"]).drop_duplicates("yahoo").set_index("yahoo")
    today = today.join(wls[["bbg", "name"]], on="yahoo").sort_values("prob", ascending=False)
    today = today[(today["ret21"] >= -0.4) & (today["high52"] >= 0.3)]
    today["price_usd"] = p.px[p.last][today["col"].values]
    cols = ["bbg", "name", "yahoo", "prob", "logit", "price_usd", "logdv", "vol63", "max21", "ret21", "ret5", "mom12_1",
            "high52", "vsurge", "ear"]
    today[cols].head(60).to_csv(RESULTS / "lottery_today.csv", index=False)
    base_today = float(full["fwd"].ge(LABEL).mean())

    pd.set_option("display.width", 250)
    print("\nOUT-OF-SAMPLE (walk-forward), month-end 25-day windows:")
    print(S.round(3).to_string())
    cw = W[W.is_comp][["GBM", "GBM_F", "GBM_F_names", "LOGIT", "MOM:5", "win", "top1pct"]]
    print("\nOctober contest windows (relative return):")
    print(cw.assign(**{c: cw[c].round(3) for c in ["GBM", "GBM_F", "LOGIT", "MOM:5", "win", "top1pct"]}).to_string())
    print(f"\nTODAY ({p.dates[p.last].date()}), base rate of >= +50% in training: {base_today:.4f}")
    show = today[cols].head(25).copy()
    show["dv_usd_m"] = np.exp(show["logdv"]) / 1e6
    print(show.drop(columns=["logdv"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
