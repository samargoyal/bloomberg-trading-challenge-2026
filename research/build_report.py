"""Compile every result into the JSON datasets behind the report (results/report/*.json).

Verdict rule (applied mechanically to each pre-registered hypothesis across the four samples
US-all 2001-26, US large caps, US 2017-26, International 2006-26):
  Supported           top-decile active return > 0 with p < 0.05 in at least 3 of 4 samples
  Partly supported    top-decile or top-5 active > 0 with p < 0.05 in at least 2 samples
  Opposite sign       significantly negative (p < 0.05) somewhere, never significantly positive
  Not supported       otherwise
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from data import DATA, RESULTS
from engine import HYPOTHESES

OUT = RESULTS / "report"
SAMPLES = {"us": "US all caps 2001-26", "us_large": "US large caps 2001-26", "us_recent": "US 2017-26",
           "intl": "International 2006-26"}
LABELS = {"MOM12_1": "12-1 momentum", "RESMOM": "Residual momentum", "HIGH52": "52-week-high proximity",
          "EAR": "Earnings-reaction drift", "SEAS": "Same-window seasonality", "STREV": "1-month reversal",
          "LOWVOL": "Low volatility", "MAX": "Lottery (max daily return)", "BETA": "High beta",
          "COMPOSITE": "Pre-set composite (mom + 52w high + EAR)", "ICW": "Walk-forward IC-weighted model",
          "MS": "Momentum + seasonality blend"}


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.replace({np.nan: None}).to_json(orient="records", date_format="iso"))


def write(name: str, rows) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(rows, f, indent=0, default=str)
    print(f"  {name}: {len(rows)} rows, {(OUT / f'{name}.json').stat().st_size / 1024:.0f} KB")


def recent_tests() -> pd.DataFrame:
    rec = pd.read_csv(RESULTS / "us_recent_2017_2026.csv", header=[0, 1], index_col=0)
    out = pd.DataFrame(index=rec.index)
    for k in ("D", "K10", "K5"):
        out[f"{k}_active_pa"] = rec[("active_pa_%", k)]
        out[f"{k}_t_nw"] = rec[("t", k)]
        out[f"{k}_p_nw"] = rec[("p", k)]
    return out


def main():
    tests = {"us": pd.read_csv(RESULTS / "us_tests.csv", index_col=0),
             "us_large": pd.read_csv(RESULTS / "us_large_tests.csv", index_col=0),
             "us_recent": recent_tests(),
             "intl": pd.read_csv(RESULTS / "intl_tests.csv", index_col=0)}
    summ = {k: json.load(open(RESULTS / f"{k}_summary.json")) for k in ("us", "us_large", "intl")}

    # ---------- robustness: one row per signal x sample ----------
    rob = []
    for key, lab in SAMPLES.items():
        t = tests[key]
        for sig in LABELS:
            if sig not in t.index:
                continue
            r = t.loc[sig]
            rob.append({"signal": sig, "label": LABELS[sig], "sample": lab, "sample_key": key,
                        "decile_active_pa": r["D_active_pa"] / 100, "decile_t": r["D_t_nw"], "decile_p": r["D_p_nw"],
                        "top5_active_pa": r["K5_active_pa"] / 100, "top5_t": r["K5_t_nw"], "top5_p": r["K5_p_nw"],
                        "top10_active_pa": r["K10_active_pa"] / 100, "top10_p": r["K10_p_nw"]})
    rob = pd.DataFrame(rob)

    def verdict(sig: str) -> str:
        g = rob[rob.signal == sig]
        d_pos = ((g.decile_active_pa > 0) & (g.decile_p < 0.05)).sum()
        k_pos = ((g.top5_active_pa > 0) & (g.top5_p < 0.05)).sum()
        any_pos = ((g.decile_active_pa > 0) & (g.decile_p < 0.05)) | ((g.top5_active_pa > 0) & (g.top5_p < 0.05))
        neg = ((g.decile_active_pa < 0) & (g.decile_p < 0.05)) | ((g.top5_active_pa < 0) & (g.top5_p < 0.05))
        if d_pos >= 3:
            return "Supported"
        if any_pos.sum() >= 2:
            return "Partly supported"
        if neg.any() and not any_pos.any():
            return "Opposite sign"
        return "Not supported"

    # ---------- hypotheses table (US all caps, the primary pre-registered test) ----------
    us = tests["us"]
    hyp = []
    for sig in LABELS:
        if sig not in us.index:
            continue
        r = us.loc[sig]
        code, desc, _ = HYPOTHESES.get(sig, ("X", "", 0))
        hyp.append({"hyp": code if code != "X" else "Exploratory", "signal": sig, "label": LABELS[sig],
                    "reference": desc, "months": int(r["months"]),
                    "decile_active_pa": r["D_active_pa"] / 100, "decile_ir": r["D_ir"], "decile_t": r["D_t_nw"],
                    "decile_p": r["D_p_nw"], "decile_p_holm": r.get("D_p_holm"), "decile_p_boot": r["D_p_boot"],
                    "decile_p_random": r["D_p_random"],
                    "top5_active_pa": r["K5_active_pa"] / 100, "top5_te_pa": r["K5_te_pa"] / 100, "top5_t": r["K5_t_nw"],
                    "top5_p": r["K5_p_nw"], "top5_p_holm": r.get("K5_p_holm"), "top5_p_boot": r["K5_p_boot"],
                    "top5_p_random": r["K5_p_random"],
                    "top5_ci_lo_pa": 12 * r["K5_ci_lo_pm"] / 100, "top5_ci_hi_pa": 12 * r["K5_ci_hi_pm"] / 100,
                    "ic_mean": r["ic_mean"], "ic_t": r["ic_t"],
                    "verdict": verdict(sig) if code != "X" else "Exploratory"})
    write("hypotheses", hyp)
    write("robustness", records(rob))

    # ---------- joint data-snooping tests ----------
    jt = []
    for key in ("us", "us_large", "intl"):
        s = summ[key]
        lab = SAMPLES[key]
        jt += [
            {"sample": lab, "test": "Hansen SPA: any of H1-H10 beats the universe (top decile)", "value": s["spa_decile_family"]["consistent"], "kind": "p-value"},
            {"sample": lab, "test": "Hansen SPA: any of all 36 variants beats the universe", "value": s["spa_all_variants"]["consistent"], "kind": "p-value"},
            {"sample": lab, "test": "Probability of backtest overfitting (CSCV, 36 variants)", "value": s["pbo_all_variants"]["pbo"], "kind": "probability"},
            {"sample": lab, "test": "Romano-Wolf StepM: individually superior variants", "value": len(s["stepm_superior_all_variants"]),
             "kind": "count", "detail": ", ".join(s["stepm_superior_all_variants"]) or "none"},
            {"sample": lab, "test": "Deflated Sharpe ratio, 12-1 momentum top decile", "value": s["dsr_MOM12_1_D"]["dsr"], "kind": "probability"},
            {"sample": lab, "test": "Deflated Sharpe ratio, 12-1 momentum top 5", "value": s["dsr_MOM12_1_K5"]["dsr"], "kind": "probability"},
        ]
    write("joint_tests", jt)

    # ---------- momentum growth of active return ----------
    m_us = pd.read_parquet(RESULTS / "us_monthly.parquet")
    m_in = pd.read_parquet(RESULTS / "intl_monthly.parquet")
    g = pd.DataFrame({
        "us_top5": (1 + (m_us[("MOM12_1", "K5")] - m_us[("MOM12_1", "EW")])).cumprod(),
        "us_decile": (1 + (m_us[("MOM12_1", "D")] - m_us[("MOM12_1", "EW")])).cumprod(),
        "intl_decile": (1 + (m_in[("MOM12_1", "D")] - m_in[("MOM12_1", "EW")])).cumprod(),
    })
    g.index = g.index + pd.offsets.MonthEnd(1)                         # value at the END of the holding month
    g.index.name = "month"
    g = g.reset_index()
    g["month"] = g["month"].dt.strftime("%Y-%m")
    write("mom_growth", records(g))

    # ---------- random-portfolio null for momentum top 5 ----------
    rnd = pd.read_parquet(RESULTS / "us_random_means.parquet")["MOM12_1_K5"].values
    ew_mean = float(m_us[("MOM12_1", "EW")].mean())
    write("random_null", [{"draw": i + 1, "active_pa": 12 * (v - ew_mean)} for i, v in enumerate(rnd)])

    # ---------- survivorship: survivor universe minus SPY ----------
    spy = pd.read_parquet(DATA / "bench_close.parquet")["SPY"].dropna()
    spy_m = spy.resample("ME").last().pct_change().shift(-1)
    ew = m_us[("MOM12_1", "EW")]
    sp = spy_m.reindex(ew.index.to_period("M").to_timestamp("M"))
    sp.index = ew.index
    sv = []
    for a, b in (("2001", "2008"), ("2009", "2016"), ("2017", "2026")):
        sv.append({"period": f"{a}-{b[2:]}", "gap_pa": float(12 * (ew.loc[a:b].mean() - sp.loc[a:b].mean()))})
    write("survivorship", sv)

    # ---------- regime ----------
    st = pd.read_csv(RESULTS / "mom_crash_states.csv")
    today = json.load(open(RESULTS / "mom_state_today.json"))
    write("regime_states", [{"state": r["state"], "months": int(r["months"]),
                             "decile_active_pm": r["MOM_D_active_pm_%"] / 100, "decile_t": r["MOM_D_t"],
                             "top5_active_pm": r["MOM_K5_active_pm_%"] / 100, "top5_t": r["MOM_K5_t"]} for _, r in st.iterrows()])
    def tercile(v, cuts):
        return "low" if v < cuts[0] else ("mid" if v < cuts[1] else "high")

    mkt_t = tercile(today["spy_vol_126d"], today["mkt_vol_tercile_cuts"])
    mom_t = tercile(today["mom_vol_6m"], today["mom_vol_tercile_cuts"])
    write("regime_today", [
        {"indicator": "SPY return, last 24 months", "value": today["spy_24m_return"], "threshold": 0.0,
         "reading": "Bull state" if today["spy_24m_return"] > 0 else "Bear state", "good": today["spy_24m_return"] > 0,
         "state": f"bear={today['spy_24m_return'] < 0}"},
        {"indicator": "SPY volatility, last 126 days", "value": today["spy_vol_126d"], "threshold": today["mkt_vol_tercile_cuts"][1],
         "reading": f"{mkt_t.capitalize()} third of history", "good": mkt_t != "high", "state": f"mkt_vol_tercile={mkt_t}"},
        {"indicator": "Momentum strategy volatility, last 6 months", "value": today["mom_vol_6m"], "threshold": today["mom_vol_tercile_cuts"][1],
         "reading": f"{mom_t.capitalize()} third of history", "good": mom_t != "high", "state": f"mom_vol_tercile={mom_t}"},
    ])

    # ---------- tournament ----------
    tag = "global" if (RESULTS / "tournament_global_summary.csv").exists() else "us"
    ts = pd.read_csv(RESULTS / f"tournament_{tag}_summary.csv")
    vlab = {"MOM:5": "Momentum, top 5", "MOM:7": "Momentum, top 7", "MOM:10": "Momentum, top 10",
            "MOM:20": "Momentum, top 20", "MOM|hv:5": "Momentum, top 5 of the most volatile quarter",
            "EAR:5": "Earnings reaction, top 5", "EAR|hv:5": "Earnings reaction, top 5 of most volatile quarter",
            "SEAS:5": "Seasonality, top 5", "MS:5": "Momentum + seasonality, top 5", "ME:5": "Momentum + earnings, top 5",
            "ME|hv:5": "Momentum + earnings, top 5 of most volatile quarter", "BETA:5": "Highest beta, top 5",
            "VOL:5": "Most volatile, top 5 (no signal)", "MAX:5": "Lottery stocks, top 5", "COMP:5": "Pre-set composite, top 5",
            "MOM:5:weekly": "Momentum top 5, re-ranked weekly", "MOM:5:stop": "Momentum top 5, sell at -15% and replace",
            "MOM|hv:5:weekly": "Momentum top 5 of most volatile quarter, weekly", "ME:5:weekly": "Momentum + earnings top 5, weekly",
            "EAR:5:weekly": "Earnings reaction top 5, weekly"}
    lv = [c for c in ts.columns if c.startswith("P(>= ")]
    ren = {"mean_rel_%": "mean_rel", "median_rel_%": "median_rel", "sd_%": "sd", "avg_percentile": "avg_pct",
           "P(top10%)": "p_top10", "P(top1%)": "p_top1", "compwin_n": "cw_n", "compwin_mean_%": "cw_mean",
           "compwin_hit": "cw_hit", "compwin_avg_pct": "cw_avg_pct"}
    ren.update({c: "p_ge" + c.split("+")[1].split("%")[0] for c in lv})
    ts = ts.rename(columns=ren)
    for c in ("mean_rel", "median_rel", "sd", "cw_mean"):
        ts[c] = ts[c] / 100
    ts.insert(1, "label", ts["variant"].map(vlab))
    write("tournament", records(ts))
    th = pd.read_parquet(RESULTS / f"tournament_{tag}.parquet")
    reg = th[~th.is_comp_window]
    q = []
    for col, lab in (("win", "1st of 2,600"), ("top5", "5th of 2,600"), ("top1pct", "Top 1% (26th)"), ("top10pct", "Top 10% (260th)")):
        x = reg[col]
        q.append({"place": lab, "median": float(x.median()), "p75": float(x.quantile(.75)), "p90": float(x.quantile(.9))})
    write("thresholds", q)
    cw = th[th.is_comp_window].copy()
    cw["year"] = cw.index.year
    keep = ["year", "ew", "win", "top5", "top1pct", "MOM:5", "MOM:5_pct", "ME:5", "ME:5_pct", "COMP:5", "COMP:5_pct", "MOM:5:weekly", "EAR:5:weekly"]
    cw = cw[[c for c in keep if c in cw.columns]]
    cw.columns = [c.replace(":", "_") for c in cw.columns]
    write("comp_windows", records(cw))

    # ---------- leaderboard (from the team's screenshots) and rules (Trader's Handbook) ----------
    lb = [
        (2025, 1, "Bear Bull", "CUHK", "Hong Kong", 4103714, 4070424), (2025, 2, "P&L", "City University of Hong Kong", "Hong Kong", 3686713, 3662400),
        (2025, 3, "Worm Dragon", "HKUST", "Hong Kong", 1188012, 1186698), (2025, 4, "Doji", "Christ University Bangalore", "India", 593635, 605124),
        (2025, 5, "Alpha Trader", "University of Hong Kong", "Hong Kong", 502314, 518063), (2025, 6, "Team Alpha", "Anglia Ruskin University", "United Kingdom", 438846, 452920),
        (2025, 7, "after-effection", "University of Nottingham Ningbo", "China", 364938, 388405),
        (2024, 1, "Tigers Trading", "Rochester Institute of Technology", "United States", 1676618, 1711346), (2024, 2, "GWNB", "University of Waterloo", "Canada", 1236390, 1252809),
        (2024, 3, "HML", "University of Nottingham Ningbo", "China", 1011145, 1047052), (2024, 4, "Doji", "Christ University Bangalore", "India", 727768, 724440),
        (2024, 5, "Bangalore Bulls", "Christ University Bangalore", "India", 712632, 716393), (2024, 6, "VaultTec", "Toronto Metropolitan University", "Canada", 699174, 680184),
        (2023, 1, "Banteng Investment Fund", "University of Hong Kong", "Hong Kong", 637399, 676987), (2023, 2, "Wizards of Wall Street", "City University London (Bayes)", "United Kingdom", 361735, 416568),
        (2023, 3, "Tigers Trading", "Rochester Institute of Technology", "United States", 320978, 353333), (2023, 4, "UIW Bets 2023", "University of the Incarnate Word", "United States", 220456, 228837),
        (2023, 5, "CLWX", "University of Hong Kong", "Hong Kong", 218991, 263160),
    ]
    write("leaderboard", [{"key": f"{y}-{r}", "year": y, "rank": r, "team": t, "school": s, "location": loc, "relative_usd": rel,
                           "absolute_usd": ab, "relative_pct": rel / 1_000_000} for y, r, t, s, loc, rel, ab in lb])
    write("rules", [
        {"item": "capital", "label": "Virtual capital", "value": 1_000_000, "unit": "USD"},
        {"item": "max_position", "label": "Max per company", "value": 200_000, "unit": "USD"},
        {"item": "max_position_pct", "label": "Max per company", "value": 0.20, "unit": "share"},
        {"item": "min_names", "label": "Fewest names to be fully invested", "value": 5, "unit": "stocks"},
        {"item": "start", "label": "Trading starts", "value": "2026-10-12", "unit": "date"},
        {"item": "end", "label": "Last trading day", "value": "2026-11-13", "unit": "date"},
        {"item": "trading_days", "label": "Trading days", "value": 25, "unit": "days"},
        {"item": "teams_last_year", "label": "Teams last year", "value": 2600, "unit": "teams"},
        {"item": "universe", "label": "WLS members", "value": 10424, "unit": "stocks"},
    ])

    # ---------- H1 win rates ----------
    wr = pd.concat([pd.read_csv(RESULTS / f"{k}_h1_winrates.csv") for k in ("us", "intl")], ignore_index=True)
    wr.insert(0, "key", [f"{s} | {p} | {lv}" for s, p, lv in zip(wr["sample"], wr["portfolio"], wr["level"])])
    write("h1_winrates", records(wr))

    # ---------- screen ----------
    scr = json.load(open(RESULTS / "screen_top.json"))
    country = {"KQ": "Korea", "KP": "Korea", "TT": "Taiwan", "HK": "Hong Kong", "JT": "Japan", "C1": "China A",
               "C2": "China A", "TI": "Turkey", "SS": "Sweden", "AV": "Austria", "AT": "Australia", "LN": "UK",
               "GY": "Germany", "FP": "France", "CT": "Canada", "NA": "Netherlands", "SE": "Switzerland"}
    picked = 0
    for r in scr["rows"]:
        r["country"] = country.get(r["country"], r["country"])
        if r.get("next_earnings") and r["next_earnings"] < scr["as_of"]:
            r["next_earnings"] = None                          # Yahoo returns stale past dates
        flags = []
        if r.get("high52") is not None and r["high52"] < 0.5:
            flags.append("below half its 52w high")
        if r.get("ret_1m") is not None and r["ret_1m"] < -0.4:
            flags.append("fell >40% last month")
        r["check"] = "; ".join(flags) or None                  # judgement flag, not a tested rule
        # tested rule: top-5 momentum, skipping names down >40% last month (neutral in backtests)
        crashed = r.get("ret_1m") is not None and r["ret_1m"] < -0.40
        r["rule_pick"] = bool(not crashed and picked < 5)
        picked += int(r["rule_pick"])
        r["as_of"] = scr["as_of"]
    write("screen", scr["rows"])
    write("screen_meta", [{"as_of": scr["as_of"], "eligible": scr["eligible"]}])
    print("updated", datetime.now(timezone.utc).isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
