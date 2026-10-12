"""Full backtest of the Tail Hunter strategy and its rule variants.

Realism: the signal is computed at the close of day t and executed at the close of t+1;
0.3% cost per trade side (buys and sells, including the first purchase); positions are
never trimmed, sold proceeds go into the replacement; 25-trading-day window.
Relative return = portfolio minus the equal-weighted validated universe over the same days.

Walk-forward: a window starting in year Y uses a model trained only on windows that ended
before 1 Jan Y (same model as run_lottery.py).

Variants
  BH          top 5 by model (crash filter on), buy and hold                       [tested before]
  BH_CORR     same, but greedy: skip a name whose 63-day return correlation with an
              already-picked name exceeds 0.5 (proxy for "one per theme")
  WK_FULL     re-rank weekly, hold exactly the current top 5
  WK_KEEP20   re-rank weekly, keep holdings still ranked in the top 20, replace the rest
  WK_KEEP20_C WK_KEEP20 + correlation rule for picks
  MIX32       3 hunter + 2 momentum (12-1), buy and hold
  ADAPT       WK_KEEP20; after week 2, if relative >= +15%, swap the 2 lowest-ranked
              hunter names for the top-2 momentum names (de-risk a lead)
  MOM_BH      momentum top 5, buy and hold (reference, same costs and lag)
Null: 2,000 random 5-stock buy-and-hold teams per window from the same tradeable pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import inference as inf
from data import RESULTS
from engine import load_panel, validated_mask
from run_lottery import FEATS, HOLD, fit_models, window_frame

LAG, COST = 1, 0.003
OUT = "hunter_vol"
TARGETS = (0.20, 0.36, 0.60, 1.00)
FIRST_TEST_YEAR = 2008
N_RANDOM = 2000
VARIANTS = ["BH", "HV_BH", "CLUSTER", "HV_CLUSTER", "VOL_BH", "BH_CORR", "WK_KEEP20", "MOM_BH"]


class Ranker:
    def __init__(self, p, is_us):
        self.p, self.is_us = p, is_us
        self.cache: dict = {}
        self.mcache: dict = {}
        self.model = None

    def hunter(self, d, mode: str = "model") -> tuple[np.ndarray, dict]:
        """mode: model = by probability; hv = by probability within the top-20% volatility;
        vol = by 63-day volatility alone (no model)."""
        key = (id(self.model), d, mode)
        if key not in self.cache:
            df, _ = window_frame(self.p, d, self.is_us, need_label=False)
            prob = self.model.predict_proba(df[FEATS])[:, 1]
            ok = ((df["ret21"] >= -0.4) & (df["high52"] >= 0.3)).values & np.isfinite(self.p.P[min(d + LAG, self.p.last), df["col"].values])
            if mode == "hv":
                ok &= (df["vol63"] >= df["vol63"].quantile(0.8)).values
            if mode == "vol":
                prob = df["vol63"].fillna(-1).values
            order = np.argsort(-np.where(ok, prob, -np.inf))
            cols = df["col"].values[order][: int(ok.sum())]
            self.cache[key] = (cols, {c: i for i, c in enumerate(cols)})
        return self.cache[key]

    def momentum(self, d) -> np.ndarray:
        if d not in self.mcache:
            p = self.p
            m = validated_mask(p, d) & (p.dollar_volume(d) >= 1e6) & np.isfinite(p.P[min(d + LAG, p.last)])
            mom = np.where(m, p.P[d - 21] / p.P[d - 252] - 1, np.nan)
            ok = np.isfinite(mom)
            idx = np.where(ok)[0]
            self.mcache[d] = idx[np.argsort(-mom[idx])]
        return self.mcache[d]


def greedy_corr(p, d, cols, k, exclude=(), maxcorr=0.5, pool=60):
    cand = [c for c in cols[:pool + len(exclude)] if c not in exclude][:pool]
    held = list(exclude)
    allc = held + cand
    R = np.nan_to_num(p.r[d - 62:d + 1][:, allc].astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.nan_to_num(np.corrcoef(R.T))
    chosen = []
    for i in range(len(held), len(allc)):
        if all(C[i, j] <= maxcorr for j in list(range(len(held))) + chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return [allc[i] for i in chosen]


def cluster(p, d, cols, k, pool=30):
    """Top-ranked name plus the k-1 names (of the top `pool`) most correlated with it:
    maximises portfolio volatility by betting on one theme."""
    cand = list(cols[:pool])
    R = np.nan_to_num(p.r[d - 62:d + 1][:, cand].astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.nan_to_num(np.corrcoef(R.T))
    order = np.argsort(-C[0])
    order = [0] + [i for i in order if i != 0]
    return [cand[i] for i in order[:k]]


def simulate(p, rk: Ranker, t: int, rule: str) -> float:
    e, end = t + LAG, t + HOLD
    hold: dict[int, float] = {}
    tag: dict[int, str] = {}

    def buy(cols, cash_each, label="H"):
        for c in cols:
            hold[c] = cash_each * (1 - COST)
            tag[c] = label

    def sell(c):
        v = hold.pop(c) * (1 - COST)
        tag.pop(c, None)
        return v

    cols, _ = rk.hunter(t)
    if rule in ("BH", "WK_FULL", "WK_KEEP20", "ADAPT"):
        buy(cols[:5], 0.2)
    elif rule in ("BH_CORR", "WK_KEEP20_C"):
        buy(greedy_corr(p, t, cols, 5), 0.2)
    elif rule == "MIX32":
        h = list(cols[:3])
        buy(h, 0.2)
        buy([c for c in rk.momentum(t) if c not in h][:2], 0.2, "M")
    elif rule == "MOM_BH":
        buy(rk.momentum(t)[:5], 0.2, "M")
    elif rule == "HV_BH":
        buy(rk.hunter(t, "hv")[0][:5], 0.2)
    elif rule == "CLUSTER":
        buy(cluster(p, t, cols, 5), 0.2)
    elif rule == "HV_CLUSTER":
        buy(cluster(p, t, rk.hunter(t, "hv")[0], 5), 0.2)
    elif rule == "VOL_BH":
        buy(rk.hunter(t, "vol")[0][:5], 0.2)
    derisked = False
    with np.errstate(divide="ignore", invalid="ignore"):
        ew_idx = validated_mask(p, t) & np.isfinite(p.P[end] / p.P[e]) & (p.P[e] > 0)
    for day in range(e + 1, end + 1):
        for c in hold:
            g = p.P[day, c] / p.P[day - 1, c]
            if np.isfinite(g):
                hold[c] *= g
        s = day - LAG                                 # signal date for a trade executed today
        if rule.startswith("WK") or rule == "ADAPT":
            if (s - t) % 5 != 0 or s == t or s > t + 20:
                continue
            cols, rank = rk.hunter(s)
            if rule == "ADAPT" and not derisked and s - t == 10:
                ew_now = float(np.nanmean(p.P[day, ew_idx] / p.P[e, ew_idx] - 1))
                if sum(hold.values()) - 1 - ew_now >= 0.15:
                    worst = sorted([c for c in hold if tag[c] == "H"], key=lambda c: rank.get(c, 10**9), reverse=True)[:2]
                    cash = sum(sell(c) for c in worst)
                    new = [c for c in rk.momentum(s) if c not in hold][:2]
                    buy(new, cash / max(1, len(new)), "M")
                    derisked = True
            hunters = [c for c in hold if tag[c] == "H"]
            if rule == "WK_FULL":
                drop = [c for c in hunters if rank.get(c, 10**9) >= 5]
            else:
                drop = [c for c in hunters if rank.get(c, 10**9) >= 20]
            if not drop:
                continue
            cash = [sell(c) for c in drop]
            if rule == "WK_KEEP20_C":
                new = greedy_corr(p, s, cols, len(cash), exclude=list(hold))
            else:
                new = [c for c in cols if c not in hold][: len(cash)]
            for c, v in zip(new, cash):
                hold[c] = v * (1 - COST)
                tag[c] = "H"
            leftover = sum(cash[len(new):])
            if leftover:
                hold[-1] = hold.get(-1, 0) + leftover  # cash, rare
                tag[-1] = "C"
    cash_val = hold.pop(-1, 0.0)
    return sum(hold.values()) + cash_val - 1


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

    print(f"building {len(train_rows)} training windows", flush=True)
    frames = []
    for i, t in enumerate(train_rows):
        df, _ = window_frame(p, t, is_us)
        frames.append(df[FEATS + ["fwd"]].assign(end=p.dates[t + HOLD]))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(train_rows)}", flush=True)
    frames = pd.concat(frames, ignore_index=True)

    rk = Ranker(p, is_us)
    rng = np.random.default_rng(7)
    rows = []
    for Y in range(FIRST_TEST_YEAR, 2026):
        gbm, _, _ = fit_models(frames[frames["end"] < pd.Timestamp(f"{Y}-01-01")], rng)
        rk.model, rk.cache = gbm, {}
        for t in [t for t in eval_rows if p.dates[t].year == Y]:
            e, end = t + LAG, t + HOLD
            with np.errstate(divide="ignore", invalid="ignore"):
                fin = np.isfinite(p.P[end] / p.P[e]) & (p.P[e] > 0)
            ew = float(np.mean(p.P[end, validated_mask(p, t) & fin] / p.P[e, validated_mask(p, t) & fin] - 1))
            rec = {"date": p.dates[t], "year": Y, "regular": t in me, "is_comp": t in comp, "ew": ew}
            for v in VARIANTS:
                rec[v] = simulate(p, rk, t, v) - ew
            pool = p.eligible(t, min_price=1.0, min_dv=1e6) & fin
            rel = (p.P[end, pool] / p.P[e, pool]) * (1 - COST) ** 2 - 1 - ew
            draws = rel[rng.integers(0, len(rel), size=(N_RANDOM, 5))].mean(1)
            for k in TARGETS:
                rec[f"rand_{int(k * 100)}"] = draws >= k
            if p.dates[t] in tour.index:
                rec["win"] = float(tour.loc[p.dates[t], "win"])
            rows.append(rec)
        print(f"  {Y} done", flush=True)

    W = pd.DataFrame(rows).set_index("date")
    rand_cols = [c for c in W.columns if c.startswith("rand_")]
    reg = W[W.regular]
    R = {k: np.vstack(reg[f"rand_{int(k * 100)}"].values).sum(0) for k in TARGETS}   # hits per random strategy
    summ = []
    for v in VARIANTS:
        x = reg[v]
        row = {"variant": v, "windows": len(x), "mean_rel": x.mean(), "median_rel": x.median(),
               "beat_index": (x > 0).mean(), "worst": x.min(), "best": x.max(),
               "p10": x.quantile(.1), "p90": x.quantile(.9)}
        for k in TARGETS:
            h = int((x >= k).sum())
            row[f"P_ge{int(k * 100)}"] = h / len(x)
            row[f"hits_ge{int(k * 100)}"] = h
            row[f"p_vs_random_ge{int(k * 100)}"] = (1 + (R[k] >= h).sum()) / (1 + N_RANDOM)
        row["beats_sim_winner"] = int((x >= reg["win"]).sum())
        d = x - reg["BH"]
        if v != "BH":
            t = inf.nw_test(d.values, lags=1)
            row["diff_vs_BH_mean"], row["diff_vs_BH_p"] = t["mean"], t["p"]
        cw = W[W.is_comp][v]
        row["oct_mean"], row["oct_beat_index"], row["oct_best"] = cw.mean(), (cw > 0).mean(), cw.max()
        summ.append(row)
    rr = {"variant": "RANDOM_5", "windows": len(reg)}
    for k in TARGETS:
        rr[f"P_ge{int(k * 100)}"] = R[k].mean() / len(reg)
        rr[f"hits_ge{int(k * 100)}"] = R[k].mean()
    summ.append(rr)
    S = pd.DataFrame(summ).set_index("variant")
    S.to_csv(RESULTS / f"{OUT}_summary.csv")
    W.drop(columns=rand_cols).to_parquet(RESULTS / f"{OUT}_windows.parquet")
    oct_tbl = W[W.is_comp][VARIANTS + ["win"]]
    oct_tbl.index = oct_tbl.index.year
    oct_tbl.to_csv(RESULTS / f"{OUT}_october.csv")
    yearly = reg.groupby("year")[VARIANTS].mean()
    yearly.to_csv(RESULTS / f"{OUT}_yearly.csv")

    pd.set_option("display.width", 250)
    cols = ["mean_rel", "median_rel", "beat_index", "worst", "best", "P_ge20", "P_ge36", "P_ge60", "P_ge100",
            "hits_ge60", "p_vs_random_ge36", "p_vs_random_ge60", "beats_sim_winner", "diff_vs_BH_mean", "diff_vs_BH_p",
            "oct_mean", "oct_beat_index", "oct_best"]
    print(S[cols].round(3).to_string())
    print("\nOctober contest windows (relative):")
    print((100 * oct_tbl).round(1).to_string())
    print("\nMean relative by year (month-end windows):")
    print((100 * yearly).round(1).to_string())


if __name__ == "__main__":
    main()
