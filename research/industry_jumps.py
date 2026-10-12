"""Jump profile of every WLS stock and every industry, Oct 2016 - Oct 2026 (10 years, USD).

Per stock
  up30 / down30      one-day moves >= +30% / <= -30%           (per year of trading)
  up50               one-day moves >= +50%
  p25_up50 / p25_up100 / p25_dn50
                     share of 25-trading-day periods (sampled every 5 days) with return
                     >= +50% / >= +100% / <= -50%   (the contest is 25 trading days)
  season_ratio       jump rate inside the contest season (12 Oct - 15 Nov) / rate outside
  heat               jump rate in the last 12 months / 10-year rate
  vol63, ret_3m, adv_usd_m, price_usd   current state at 9 Oct 2026
Data-error guards: a jump counts only if the stock traded that day (volume > 0) and the
move is below +500%; one-day spikes that fully reverse are already removed by the panel.

Per industry (Yahoo industry, ~140 groups) and sector: exposure-weighted rates, and a
Mann-Whitney test of per-stock jump rates (industry vs all other stocks) with
Benjamini-Hochberg correction across industries.

Outputs: results/universe_stock_profile.csv (every stock), results/industry_profile.csv,
results/sector_profile.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from data import DATA, RESULTS, load_wls
from engine import load_panel

START = "2016-10-01"
H = 25


def stock_stats(p) -> pd.DataFrame:
    a = int(p.dates.searchsorted(pd.Timestamp(START)))
    r = p.r[a:].astype(np.float64)
    V = p.V[a:]
    P = p.P[a:].astype(np.float64)
    dates = p.dates[a:]
    traded = np.isfinite(V) & (V > 0)
    ok = np.isfinite(r)
    days = ok.sum(0)
    years = days / 252
    up30 = ((r >= 0.30) & (r < 5) & traded).sum(0)
    up50 = ((r >= 0.50) & (r < 5) & traded).sum(0)
    dn30 = ((r <= -0.30) & traded).sum(0)
    # 25-day windows every 5 days
    idx = np.arange(0, len(P) - H, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = P[idx + H] / P[idx] - 1
    F = np.where(np.isfinite(F) & (P[idx] > 0), F, np.nan)
    nwin = np.isfinite(F).sum(0)
    p_up50 = np.where(nwin > 0, (F >= 0.5).sum(0) / np.maximum(nwin, 1), np.nan)
    p_up100 = np.where(nwin > 0, (F >= 1.0).sum(0) / np.maximum(nwin, 1), np.nan)
    p_dn50 = np.where(nwin > 0, (F <= -0.5).sum(0) / np.maximum(nwin, 1), np.nan)
    # contest season vs rest
    md = dates.month * 100 + dates.day
    season = ((md >= 1012) & (md <= 1115))[:, None]
    jump = (r >= 0.30) & (r < 5) & traded
    s_days = (ok & season).sum(0)
    o_days = (ok & ~season).sum(0)
    s_rate = np.where(s_days > 0, (jump & season).sum(0) / np.maximum(s_days, 1), np.nan)
    o_rate = np.where(o_days > 0, (jump & ~season).sum(0) / np.maximum(o_days, 1), np.nan)
    # last 12 months
    last = dates >= dates[-1] - pd.DateOffset(years=1)
    l_days = ok[last].sum(0)
    l_up30 = jump[last].sum(0)
    t = len(p.dates) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        df = pd.DataFrame({
            "yahoo": p.tickers, "years": years, "up30": up30, "up50": up50, "down30": dn30,
            "up30_per_year": up30 / years, "down30_per_year": dn30 / years,
            "p25_up50": p_up50, "p25_up100": p_up100, "p25_dn50": p_dn50, "windows": nwin,
            "season_days": s_days, "season_jumps": (jump & season).sum(0), "other_days": o_days,
            "other_jumps": (jump & ~season).sum(0),
            "season_ratio": s_rate / o_rate, "last12m_up30": l_up30,
            "heat": (l_up30 / np.maximum(l_days, 1) * 252) / (up30 / years),
            "vol63": np.nanstd(p.r[t - 62:t + 1], 0) * np.sqrt(252),
            "ret_3m": p.P[t] / p.P[t - 63] - 1, "price_usd": p.px[t], "adv_usd_m": p.dollar_volume(t) / 1e6,
        })
    return df[df.years >= 1]


def mw_p(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) < 5 or len(y) < 5:
        return np.nan
    return float(stats.mannwhitneyu(x, y, alternative="greater").pvalue)


def aggregate(df: pd.DataFrame, by: str, min_stocks: int = 10) -> pd.DataFrame:
    rows = []
    for g, d in df.groupby(by):
        if len(d) < min_stocks:
            continue
        yrs = d.years.sum()
        rest = df[df[by] != g]
        rows.append({
            by: g, "stocks": len(d), "stock_years": yrs,
            "up30_per_100_stock_years": 100 * d.up30.sum() / yrs,
            "up50_per_100_stock_years": 100 * d.up50.sum() / yrs,
            "down30_per_100_stock_years": 100 * d.down30.sum() / yrs,
            "up_down_ratio": d.up30.sum() / max(1, d.down30.sum()),
            "P_25d_up50": float((d.p25_up50 * d.windows).sum() / d.windows.sum()),
            "P_25d_up100": float((d.p25_up100 * d.windows).sum() / d.windows.sum()),
            "P_25d_dn50": float((d.p25_dn50 * d.windows).sum() / d.windows.sum()),
            "season_ratio": (d.season_jumps.sum() / max(1, d.season_days.sum())) / max(1e-12, d.other_jumps.sum() / max(1, d.other_days.sum())),
            "season_jumps": int(d.season_jumps.sum()),
            "heat_last12m": (d.last12m_up30.sum() / max(1, len(d))) / max(1e-12, d.up30.sum() / yrs),
            "median_vol_now": d.vol63.median(),
            "p_jumpier_than_rest": mw_p(d.up30_per_year.values, rest.up30_per_year.values),
            "examples_now": ", ".join(d.sort_values("vol63", ascending=False).name.astype(str).str[:20].head(4)),
        })
    out = pd.DataFrame(rows).set_index(by)
    pv = out["p_jumpier_than_rest"].fillna(1).values
    out["p_BH"] = multipletests(pv, method="fdr_bh")[1]
    # season effect: Poisson-style test of season jumps vs expected from the outside rate
    exp = out["season_jumps"] / out["season_ratio"].replace(0, np.nan)
    out["p_season"] = [stats.poisson.sf(k - 1, mu) if np.isfinite(mu) and mu > 0 else np.nan
                       for k, mu in zip(out["season_jumps"], exp)]
    return out.sort_values("P_25d_up50", ascending=False)


def main():
    p = load_panel("global")
    df = stock_stats(p)
    wls = load_wls().dropna(subset=["yahoo"]).drop_duplicates("yahoo").set_index("yahoo")
    alt = pd.read_csv(DATA / "intl_alt_map.csv", index_col=0).iloc[:, 0]
    meta = pd.concat([wls[["bbg", "name", "exch", "weight"]], wls[["bbg", "name", "exch", "weight"]].reindex(alt.values).set_axis(alt.index)])
    meta = meta[~meta.index.duplicated()]
    df = df.join(meta, on="yahoo")
    sec = pd.read_csv(DATA / "sectors.csv", index_col=0)
    sec = sec[~sec.index.duplicated()]
    df = df.join(sec[["sector", "industry", "market_cap", "country"]], on="yahoo")
    df["industry"] = df["industry"].fillna("Unknown")
    df["sector"] = df["sector"].fillna("Unknown")
    df.to_csv(RESULTS / "universe_stock_profile.csv", index=False)
    ind = aggregate(df, "industry")
    sct = aggregate(df, "sector", min_stocks=5)
    ind.to_csv(RESULTS / "industry_profile.csv")
    sct.to_csv(RESULTS / "sector_profile.csv")

    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 60)
    print(f"stocks profiled: {len(df)}, with industry: {(df.industry != 'Unknown').sum()}, industries (10+ stocks): {len(ind)}")
    allr = 100 * df.up30.sum() / df.years.sum()
    print(f"universe: {allr:.1f} one-day +30% jumps per 100 stock-years; P(25d >= +50%) = "
          f"{(df.p25_up50 * df.windows).sum() / df.windows.sum():.2%}")
    cols = ["stocks", "up30_per_100_stock_years", "down30_per_100_stock_years", "up_down_ratio", "P_25d_up50",
            "P_25d_up100", "P_25d_dn50", "season_ratio", "p_season", "heat_last12m", "median_vol_now", "p_BH"]
    print("\nSECTORS:")
    print(sct[cols].round(3).to_string())
    print("\nTOP 35 INDUSTRIES by chance of +50% in 25 days:")
    print(ind[cols + ["examples_now"]].head(35).round(3).to_string())
    print("\nINDUSTRIES with the strongest contest-season effect (>= 20 season jumps):")
    s = ind[ind.season_jumps >= 20].sort_values("season_ratio", ascending=False)
    print(s[["stocks", "season_jumps", "season_ratio", "p_season", "P_25d_up50"]].head(15).round(3).to_string())
    print("\nINDUSTRIES heating up most (last 12 months vs 10-year rate, >= 20 stocks):")
    h = ind[ind.stocks >= 20].sort_values("heat_last12m", ascending=False)
    print(h[["stocks", "heat_last12m", "up30_per_100_stock_years", "P_25d_up50", "examples_now"]].head(15).round(3).to_string())


if __name__ == "__main__":
    main()
