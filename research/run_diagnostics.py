"""Diagnostics on the monthly studies.

1. Recent sub-sample (2017-2026): the survivor universe tracked SPY there (bias ~0),
   so this is the cleanest US read on each signal.
2. Momentum crash states (Daniel & Moskowitz 2016; Barroso & Santa-Clara 2015): momentum's
   active return conditional on a bear market (SPY 24m return < 0), market volatility and
   momentum's own trailing volatility - and where those indicators stand today.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import inference as inf
from data import DATA, RESULTS


def active(m: pd.DataFrame, sig: str, k: str) -> pd.Series:
    return (m[(sig, k)] - m[(sig, "EW")]).dropna()


def recent_table(m: pd.DataFrame, since: str = "2017-01-01") -> pd.DataFrame:
    rows = []
    for sig in m.columns.get_level_values(0).unique():
        for k in ("D", "K10", "K5"):
            a = active(m, sig, k).loc[since:]
            t = inf.nw_test(a.values)
            rows.append({"signal": sig, "k": k, "active_pa_%": 1200 * t["mean"], "t": t["t"], "p": t["p"], "months": t["n"]})
    return pd.DataFrame(rows).set_index(["signal", "k"]).unstack("k")


def ret_since(s: pd.Series, d, months: int) -> float:
    past = s.loc[:d - pd.DateOffset(months=months)]
    return float(s.loc[:d].iloc[-1] / past.iloc[-1] - 1) if len(past) else np.nan


def crash_states(m: pd.DataFrame, spy: pd.Series) -> tuple[pd.DataFrame, dict]:
    mom = pd.DataFrame({k: active(m, "MOM12_1", k) for k in ("D", "K10", "K5")})
    daily = spy.pct_change()
    st = pd.DataFrame(index=mom.index)
    st["spy_24m"] = [ret_since(spy, d, 24) for d in mom.index]
    st["mkt_vol"] = [daily.loc[:d].tail(126).std() * np.sqrt(252) for d in mom.index]
    st["mom_vol"] = mom["D"].shift(1).rolling(6).std() * np.sqrt(12)      # known at formation
    st["bear"] = st["spy_24m"] < 0
    st["mkt_vol_tercile"] = pd.qcut(st["mkt_vol"], 3, labels=["low", "mid", "high"])
    st["mom_vol_tercile"] = pd.qcut(st["mom_vol"], 3, labels=["low", "mid", "high"])
    out = []
    for col in ("bear", "mkt_vol_tercile", "mom_vol_tercile"):
        for lev, idx in st.groupby(col, observed=True).groups.items():
            row = {"state": f"{col}={lev}", "months": len(idx)}
            for k in ("D", "K5"):
                a = mom.loc[idx, k]
                row[f"MOM_{k}_active_pm_%"] = 100 * a.mean()
                row[f"MOM_{k}_t"] = inf.nw_test(a.values)["t"] if len(a) > 10 else np.nan
                row[f"MOM_{k}_worst_%"] = 100 * a.min()
            out.append(row)
    # today
    last = spy.index[-1]
    today = {
        "as_of": str(last.date()),
        "spy_24m_return": float(spy.iloc[-1] / spy.loc[:last - pd.DateOffset(months=24)].iloc[-1] - 1),
        "spy_vol_126d": float(daily.tail(126).std() * np.sqrt(252)),
        "mom_vol_6m": float(mom["D"].tail(6).std() * np.sqrt(12)),
        "mkt_vol_tercile_cuts": [float(x) for x in st["mkt_vol"].quantile([1 / 3, 2 / 3])],
        "mom_vol_tercile_cuts": [float(x) for x in st["mom_vol"].quantile([1 / 3, 2 / 3])],
        "mom_D_last6_active_pm_%": [round(100 * x, 2) for x in mom["D"].tail(6)],
        "mom_K5_last6_active_pm_%": [round(100 * x, 2) for x in mom["K5"].tail(6)],
    }
    return pd.DataFrame(out).set_index("state"), today


def main():
    m = pd.read_parquet(RESULTS / "us_monthly.parquet")
    spy = pd.read_parquet(DATA / "bench_close.parquet")["SPY"].dropna()
    rec = recent_table(m)
    rec.to_csv(RESULTS / "us_recent_2017_2026.csv")
    states, today = crash_states(m, spy)
    states.to_csv(RESULTS / "mom_crash_states.csv")
    with open(RESULTS / "mom_state_today.json", "w") as f:
        json.dump(today, f, indent=1)
    pd.set_option("display.width", 250)
    print("US 2017-2026 (low survivorship bias):")
    print(rec.round(3).to_string())
    print("\nMomentum (12-1) active return by state:")
    print(states.round(2).to_string())
    print("\nToday:", json.dumps(today, indent=1))


if __name__ == "__main__":
    main()
