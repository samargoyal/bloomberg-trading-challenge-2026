"""US monthly study of the pre-registered hypotheses H1-H10, plus a walk-forward
IC-weighted composite (ICW) as an exploratory model.

For every month-end from 2001 to Aug 2026: compute signals (point-in-time), buy the top
decile / top 10 / top 5 equal-weighted, hold one month, compare against
  (a) the equal-weighted eligible universe (survivorship-neutral benchmark), and
  (b) 2,000 random portfolios of the same size drawn from the same universe each month.

Outputs in results/: us_tests.csv, us_fama_macbeth.csv, us_monthly.parquet, us_summary.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import inference as inf
from data import RESULTS
from engine import HYPOTHESES, SIGNALS, Panel, composite, load_panel, pct_rank, random_portfolio_returns, spearman, top_k

START = "2001-01-31"
SPLIT = "2014-01-01"
N_DRAWS = 2000
KS = ("D", "K10", "K5")
IC_WINDOW, IC_MIN = 60, 24

# universe -> (first formation, min price USD, min median daily value USD, keep top-N by value)
UNIVERSES = {
    "us": ("2001-01-31", 5.0, 1e6, None),
    "us_large": ("2001-01-31", 5.0, 1e6, 500),
    "intl": ("2006-01-31", 1.0, 1e6, None),
}


def formations(panel: Panel, start: str = START):
    rows = [r for r in panel.me_rows if panel.dates[r] >= pd.Timestamp(start)]
    return np.array(rows[:-1]), np.array(rows[1:])


def compute_cross_sections(panel: Panel, forms, ends, min_price=5.0, min_dv=1e6, top_n=None):
    names = SIGNALS + ["VOL63"]
    F, N = len(forms), len(panel.tickers)
    sig = {n: np.full((F, N), np.nan) for n in names}
    elig = np.zeros((F, N), bool)
    H = np.full((F, N), np.nan)
    for i, (t, te) in enumerate(zip(forms, ends)):
        s = panel.signals(t, horizon=te - t)
        for n in names:
            sig[n][i] = s[n]
        h = panel.fwd_return(t, te)
        e = panel.eligible(t, min_price, min_dv) & np.isfinite(h)
        if top_n:
            dv = np.where(e, panel.dollar_volume(t), -np.inf)
            e &= dv >= np.sort(dv)[-top_n]
        elig[i] = e
        H[i] = h
    sig["COMPOSITE"] = np.vstack([composite({k: sig[k][i] for k in SIGNALS}, elig[i]) for i in range(F)])
    return sig, elig, H


def walk_forward_icw(sig, elig, ics: pd.DataFrame) -> np.ndarray:
    """Grinold-Kahn style alpha: sum_j IC_j(trailing, known at t) * centred rank_j."""
    F, N = elig.shape
    out = np.full((F, N), np.nan)
    for i in range(F):
        hist = ics.iloc[max(0, i - IC_WINDOW):i]        # IC of formation i-1 is known at t_i
        if hist.notna().sum().min() < IC_MIN:
            continue
        w = hist.mean()
        score = np.zeros(N)
        for n in SIGNALS:
            r = pct_rank(sig[n][i], elig[i]) - 0.5
            score += w[n] * np.nan_to_num(r)
        out[i] = np.where(elig[i], score, np.nan)
    return out


def backtest(sig, elig, H, dates, names, rng_seed: int = 7):
    rng = np.random.default_rng(rng_seed)
    pick_rng = np.random.default_rng(rng_seed + 1)
    cache: dict = {}
    out, rand, ics, picks5 = {}, {}, {}, {}
    F = len(dates)
    for n in names:
        S = sig[n]
        rows = {k: np.full(F, np.nan) for k in ("EW",) + KS}
        rnd = {k: np.full((N_DRAWS, F), np.nan) for k in KS}
        ic = np.full(F, np.nan)
        p5 = []
        for i in range(F):
            mask = elig[i] & np.isfinite(S[i])
            n_e = int(mask.sum())
            if n_e < 100:
                p5.append([])
                continue
            h_all = H[i]
            h = h_all[mask]
            rows["EW"][i] = h.mean()
            ic[i] = spearman(S[i][mask], h)
            key_mask = hash(mask.tobytes())
            for k in KS:
                kk = int(np.ceil(n_e / 10)) if k == "D" else int(k[1:])
                sel = top_k(S[i], mask, kk, pick_rng)
                rows[k][i] = h_all[sel].mean()
                ck = (i, kk, key_mask)
                if ck not in cache:
                    cache[ck] = random_portfolio_returns(h, kk, N_DRAWS, rng)
                rnd[k][:, i] = cache[ck]
                if k == "K5":
                    p5.append(list(sel))
        out[n] = pd.DataFrame(rows, index=dates)
        rand[n] = rnd
        ics[n] = ic
        picks5[n] = p5
        print(f"  backtested {n}", flush=True)
    return out, rand, pd.DataFrame(ics, index=dates), picks5


def fama_macbeth(sig, elig, H, dates) -> pd.DataFrame:
    """Monthly cross-sectional OLS of next-month return on centred signal ranks.
    Coefficient ~ top-minus-bottom return spread per month."""
    uni, multi = {n: [] for n in SIGNALS}, []
    for i in range(len(dates)):
        m = elig[i]
        if m.sum() < 100:
            continue
        y = H[i][m]
        lo, hi = np.nanpercentile(y, [1, 99])
        y = np.clip(y, lo, hi)
        X = np.column_stack([np.nan_to_num(pct_rank(sig[n][i], m)[m] - 0.5) for n in SIGNALS])
        for j, n in enumerate(SIGNALS):
            Z = np.column_stack([np.ones(len(y)), X[:, j]])
            uni[n].append(np.linalg.lstsq(Z, y, rcond=None)[0][1])
        Z = np.column_stack([np.ones(len(y)), X])
        multi.append(np.linalg.lstsq(Z, y, rcond=None)[0][1:])
    multi = np.array(multi)
    rows = []
    for j, n in enumerate(SIGNALS):
        u, mm = inf.nw_test(np.array(uni[n])), inf.nw_test(multi[:, j])
        rows.append({"signal": n, "uni_coef_pct": 100 * u["mean"], "uni_t": u["t"],
                     "multi_coef_pct": 100 * mm["mean"], "multi_t": mm["t"]})
    return pd.DataFrame(rows).set_index("signal")


def summarize(name, df, rnd, ic, dates) -> dict:
    rec = {"hyp": HYPOTHESES.get(name, ("X",))[0], "signal": name}
    valid = df["EW"].notna() & df["D"].notna()
    oct_nov = np.array([d.month in (9, 10) for d in dates])   # formed end-Sep / end-Oct
    early = np.array([d < pd.Timestamp(SPLIT) for d in dates])
    for k in KS:
        a = (df[k] - df["EW"])[valid].values
        t = inf.nw_test(a)
        b = inf.bootstrap_test(a)
        rp = inf.random_portfolio_p(df[k][valid].values, rnd[k][:, valid.values])
        rec.update({
            f"{k}_active_pm": 100 * t["mean"], f"{k}_active_pa": 100 * 12 * t["mean"],
            f"{k}_te_pa": 100 * a.std(ddof=1) * np.sqrt(12),
            f"{k}_ir": t["mean"] / a.std(ddof=1) * np.sqrt(12),
            f"{k}_t_nw": t["t"], f"{k}_p_nw": t["p"],
            f"{k}_p_boot": b["p"], f"{k}_ci_lo_pm": 100 * b["ci_lo"], f"{k}_ci_hi_pm": 100 * b["ci_hi"],
            f"{k}_p_random": rp["p_two"], f"{k}_pct_random_beaten": rp["pct_beaten"],
            f"{k}_hit": float((a > 0).mean()),
        })
        if k == "D":
            v = valid.values
            rec["D_active_pm_2001_2013"] = 100 * np.nanmean((df[k] - df["EW"]).values[v & early])
            rec["D_t_2001_2013"] = inf.nw_test((df[k] - df["EW"]).values[v & early])["t"]
            rec["D_active_pm_2014_2026"] = 100 * np.nanmean((df[k] - df["EW"]).values[v & ~early])
            rec["D_t_2014_2026"] = inf.nw_test((df[k] - df["EW"]).values[v & ~early])["t"]
            rec["D_active_pm_OctNov"] = 100 * np.nanmean((df[k] - df["EW"]).values[v & oct_nov])
            rec["K5_active_pm_OctNov"] = 100 * np.nanmean((df["K5"] - df["EW"]).values[v & oct_nov])
    icv = ic[np.isfinite(ic)]
    icw = inf.nw_test(icv)
    rec.update({"ic_mean": icw["mean"], "ic_t": icw["t"], "icir": icv.mean() / icv.std(ddof=1) * np.sqrt(12),
                "months": int(valid.sum()), "start": str(dates[valid.values][0].date())})
    return rec


def main(universe: str = "us"):
    RESULTS.mkdir(exist_ok=True)
    start, min_price, min_dv, top_n = UNIVERSES[universe]
    tag = universe
    panel = load_panel("intl" if universe == "intl" else "us")
    forms, ends = formations(panel, start)
    dates = panel.dates[forms]
    print(f"[{tag}] {len(forms)} formations {dates[0].date()} -> {panel.dates[ends[-1]].date()}", flush=True)
    sig, elig, H = compute_cross_sections(panel, forms, ends, min_price, min_dv, top_n)
    print("eligible names per month: min %d median %d max %d" % (elig.sum(1).min(), np.median(elig.sum(1)), elig.sum(1).max()), flush=True)

    names = SIGNALS + ["COMPOSITE"]
    out, rand, ics, picks5 = backtest(sig, elig, H, dates, names)
    # exploratory, defined after seeing H1-H10: walk-forward IC-weighted model and MOM+SEAS blend
    sig["ICW"] = walk_forward_icw(sig, elig, ics[SIGNALS])
    sig["MS"] = np.vstack([composite({k: sig[k][i] for k in SIGNALS}, elig[i], names=("MOM12_1", "SEAS"))
                           for i in range(len(forms))])
    extra = ["ICW", "MS"]
    o2, r2, ic2, p2 = backtest(sig, elig, H, dates, extra, rng_seed=11)
    out.update(o2); rand.update(r2); picks5.update(p2)
    for n in extra:
        ics[n] = ic2[n]

    tests = pd.DataFrame([summarize(n, out[n], rand[n], ics[n].values, dates) for n in names + extra]).set_index("signal")
    fam = tests.loc[names]                                      # the pre-registered family H1-H10
    for k in KS:
        holm, bh = inf.adjust(fam[f"{k}_p_nw"].values)
        tests.loc[names, f"{k}_p_holm"] = holm
        tests.loc[names, f"{k}_p_bh"] = bh
        holm_r, _ = inf.adjust(fam[f"{k}_p_random"].values)
        tests.loc[names, f"{k}_p_random_holm"] = holm_r
    tests.to_csv(RESULTS / f"{tag}_tests.csv")

    fm = fama_macbeth(sig, elig, H, dates)
    fm.to_csv(RESULTS / f"{tag}_fama_macbeth.csv")

    # ---- joint data-snooping tests on the common sample ----
    all_names = names + extra
    act = {f"{n}_{k}": (out[n][k] - out[n]["EW"]) for n in all_names for k in KS}
    A = pd.DataFrame(act)
    common = A.dropna()
    fam_cols = [f"{n}_D" for n in names]
    summary = {
        "sample": {"first": str(common.index[0].date()), "last_form": str(common.index[-1].date()), "months": len(common)},
        "spa_decile_family": inf.spa(common[fam_cols].values),
        "spa_all_variants": inf.spa(common.values),
        "stepm_superior_all_variants": inf.stepm(common.values, list(common.columns)),
        "pbo_all_variants": inf.pbo_cscv(common.values),
    }
    sr_trials = (common.mean() / common.std(ddof=1)).values
    for n in ["MOM12_1_D", "MOM12_1_K5", "SEAS_D", "SEAS_K5", "MS_K5", "COMPOSITE_D", "ICW_D"]:
        summary[f"dsr_{n}"] = inf.deflated_sharpe(common[n].values, sr_trials)
    with open(RESULTS / f"{tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    # ---- monthly series for charts / later scripts ----
    monthly = pd.concat({n: out[n] for n in all_names}, axis=1)
    monthly.to_parquet(RESULTS / f"{tag}_monthly.parquet")
    ics.to_parquet(RESULTS / f"{tag}_ic.parquet")
    rnd_means = pd.DataFrame({f"{n}_{k}": np.nanmean(rand[n][k], axis=1) for n in all_names for k in KS})
    rnd_means.to_parquet(RESULTS / f"{tag}_random_means.parquet")
    last_picks = {n: [[panel.tickers[j] for j in p] for p in picks5[n][-12:]] for n in ["MOM12_1", "SEAS", "MS"]}
    with open(RESULTS / f"{tag}_recent_picks.json", "w") as f:
        json.dump({"dates": [str(d.date()) for d in dates[-12:]], **last_picks}, f, indent=1)

    pd.set_option("display.width", 250)
    cols = ["hyp", "months", "D_active_pa", "D_ir", "D_t_nw", "D_p_nw", "D_p_holm", "D_p_boot", "D_p_random",
            "K10_active_pa", "K10_p_random", "K5_active_pa", "K5_p_random", "ic_mean", "ic_t",
            "D_t_2001_2013", "D_t_2014_2026", "D_active_pm_OctNov"]
    print(tests[cols].round(3).to_string())
    print(fm.round(3).to_string())
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "us")
