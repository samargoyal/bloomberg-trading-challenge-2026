"""Research engine: cleaned price panel, point-in-time signals, long-only backtests and
random-portfolio (Monte Carlo) null distributions.

Conventions
- Every signal at formation row t uses data up to and including the close of t only.
- Holding returns are *price* returns (split-adjusted, no dividends), matching how the
  challenge scores Rel P&L against the WLS *price-return* index.
- The universe is today's WLS membership, so it is survivorship-biased. Signals are
  therefore judged against the equal-weighted universe and against random portfolios
  drawn from the same universe (both carry the same bias), not against the index.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from data import DATA

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN slices are expected

TD_MONTH, TD_YEAR = 21, 252

# Pre-registered hypothesis family (fixed before looking at any result).
HYPOTHESES = {
    "MOM12_1":  ("H1", "12-1 month price momentum (Jegadeesh & Titman 1993)", +1),
    "RESMOM":   ("H2", "Residual (idiosyncratic) momentum, 36m market model (Blitz, Huij & Martens 2011)", +1),
    "HIGH52":   ("H3", "Proximity to 52-week high (George & Hwang 2004)", +1),
    "EAR":      ("H4", "Earnings/news-day drift: abnormal return on the heaviest-volume day of the last month (Brandt et al. 2008)", +1),
    "SEAS":     ("H5", "Same-calendar-window seasonality over the prior 10 years (Heston & Sadka 2008)", +1),
    "STREV":    ("H6", "1-month short-term reversal: buy last month's losers (Jegadeesh 1990)", +1),
    "LOWVOL":   ("H7", "Low 12-month volatility (Ang et al. 2006; Baker, Bradley & Wurgler 2011)", +1),
    "MAX":      ("H8", "Lottery stocks: highest max daily return last month (Bali, Cakici & Whitelaw 2011) - literature predicts UNDER-performance", -1),
    "BETA":     ("H9", "High market beta (Frazzini & Pedersen 2014) - literature predicts no alpha", 0),
    "COMPOSITE": ("H10", "Pre-specified blend: mean rank of MOM12_1, HIGH52, EAR", +1),
}
SIGNALS = [k for k in HYPOTHESES if k != "COMPOSITE"]


class Panel:
    """Daily price/volume panel on the market's trading calendar."""

    def __init__(self, close: pd.DataFrame, volume: pd.DataFrame, market: pd.Series,
                 fx: pd.DataFrame | None = None, ccy: pd.Series | None = None):
        cal = market.dropna().index
        close = close.reindex(cal)
        if fx is not None:  # convert local prices to USD (fx = units of currency per USD)
            fxa = fx.reindex(fx.index.union(cal)).ffill().bfill().reindex(cal)
            fxa["USD"] = 1.0
            conv = fxa[ccy.reindex(close.columns).values]
            conv.columns = close.columns
            close_usd = close / conv
        else:
            close_usd = close
        live = close.ffill().notna() & close.bfill().notna()
        px = close_usd.ffill().where(live)
        r = px.pct_change(fill_method=None)
        r = r.mask((r > 9) | (r < -0.95))                       # unit changes / bad ticks
        g = (1 + r) * (1 + r.shift(-1))
        spike = ((r > 1) | (r < -0.5)) & (g > 0.67) & (g < 1.5)  # one-day spikes that reverse
        r = r.mask(spike | spike.shift(1, fill_value=False))
        r = r.fillna(0.0).where(live)
        self.dates = cal
        self.tickers = close.columns
        self.px = px.values                                      # price level (USD) for filters
        self.r = r.values
        self.P = (1 + r.fillna(0.0)).cumprod().where(live).values  # cleaned price-return index
        V = volume.reindex(cal).reindex(columns=close.columns).values.astype(float)
        V[V <= 0] = np.nan
        self.V = V
        lv = np.log(V)
        ok = np.isfinite(lv)
        cs = np.vstack([np.zeros((1, lv.shape[1])), np.cumsum(np.where(ok, lv, 0.0), axis=0)])
        cn = np.vstack([np.zeros((1, lv.shape[1])), np.cumsum(ok, axis=0)])
        self._lv_cs, self._lv_cn = cs, cn                        # for O(1) rolling log-volume means
        # float32 halves memory for the ~9k-stock global panel; precision is ample for returns
        self.px, self.r, self.P, self.V = (a.astype(np.float32) for a in (self.px, self.r, self.P, self.V))
        self.rm = market.reindex(cal).pct_change().values
        self.mkt_idx = np.cumprod(1 + np.nan_to_num(self.rm))
        me = np.where(pd.Series(cal.month, index=cal).shift(-1).ne(cal.month))[0]
        self.me_rows = me[me < len(cal) - 1]          # drop the last row (a partial month)
        self.last = len(cal) - 1
        self._resmom_cache: dict[int, np.ndarray] = {}

    # ---------- helpers ----------
    def row(self, date) -> int:
        return int(self.dates.searchsorted(pd.Timestamp(date), side="right") - 1)

    def rows_on_or_after(self, date) -> int:
        return int(self.dates.searchsorted(pd.Timestamp(date), side="left"))

    def geo_mean_volume(self, a: int, b: int) -> np.ndarray:
        """Geometric-mean volume over rows [a, b)."""
        s = self._lv_cs[b] - self._lv_cs[a]
        n = self._lv_cn[b] - self._lv_cn[a]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.exp(np.where(n >= 40, s / n, np.nan))

    def dollar_volume(self, t: int) -> np.ndarray:
        return np.nanmedian(self.px[t - 62:t + 1] * self.V[t - 62:t + 1], axis=0)

    def eligible(self, t: int, min_price: float = 5.0, min_dv: float = 1e6) -> np.ndarray:
        return (np.isfinite(self.P[t]) & np.isfinite(self.P[t - TD_YEAR]) & (self.px[t] >= min_price)
                & (self.dollar_volume(t) >= min_dv))

    def fwd_return(self, t: int, t_end: int) -> np.ndarray:
        return self.P[t_end] / self.P[t] - 1

    # ---------- signals ----------
    def resmom(self, t: int) -> np.ndarray:
        """Residual momentum from the latest completed month-end <= t (36m market model,
        residuals of months m-11..m-1 summed and scaled by their volatility)."""
        k = int(np.searchsorted(self.me_rows, t, side="right") - 1)
        if k in self._resmom_cache:
            return self._resmom_cache[k]
        out = np.full(self.P.shape[1], np.nan)
        if k >= 36:
            rows = self.me_rows[k - 36:k + 1]
            Pm = self.P[rows]
            R = Pm[1:] / Pm[:-1] - 1                               # 36 monthly returns
            M = self.mkt_idx[rows[1:]] / self.mkt_idx[rows[:-1]] - 1
            valid = np.isfinite(R)
            n = valid.sum(0)
            Mb = np.where(valid, M[:, None], np.nan)
            mR, mM = np.nanmean(R, 0), np.nanmean(Mb, 0)
            cov = np.nanmean((R - mR) * (Mb - mM), 0)
            var = np.nanmean((Mb - mM) ** 2, 0)
            beta = cov / var
            alpha = mR - beta * mM
            e = R[-12:-1] - alpha - beta * M[-12:-1, None]           # months m-11..m-1
            ok = (n >= 24) & np.isfinite(e).all(0)
            out = np.where(ok, e.sum(0) / e.std(0, ddof=1), np.nan)
        self._resmom_cache[k] = out
        return out

    def seasonal(self, t: int, horizon: int, years: int = 10, min_obs: int = 3) -> np.ndarray:
        """Mean return over the same calendar window (t -> t+horizon) in each prior year."""
        d = self.dates[t]
        rets = []
        for k in range(1, years + 1):
            a = self.row(d - pd.DateOffset(years=k))
            b = a + horizon
            if a < 1 or b >= t:
                continue
            rets.append(self.P[b] / self.P[a] - 1)
        if not rets:
            return np.full(self.P.shape[1], np.nan)
        R = np.vstack(rets)
        n = np.isfinite(R).sum(0)
        return np.where(n >= min_obs, np.nanmean(R, 0), np.nan)

    def ear(self, t: int, lookback: int = TD_MONTH, vr_min: float = 3.0) -> np.ndarray:
        """Abnormal (vs market) return on the heaviest relative-volume day in the last month,
        if that day traded >= vr_min x its prior-6-month geometric-mean volume; else 0."""
        days = range(t - lookback + 1, t + 1)
        vr = np.vstack([self.V[d] / self.geo_mean_volume(d - 126, d) for d in days])
        ar = self.r[t - lookback + 1:t + 1] - self.rm[t - lookback + 1:t + 1, None]
        vr_f = np.where(np.isfinite(vr), vr, -np.inf)
        j = vr_f.argmax(0)
        cols = np.arange(vr.shape[1])
        best_vr, best_ar = vr_f[j, cols], ar[j, cols]
        out = np.where(best_vr >= vr_min, best_ar, 0.0)
        return np.where(np.isfinite(self.P[t]), np.nan_to_num(out), np.nan)

    def signals(self, t: int, horizon: int = TD_MONTH) -> dict[str, np.ndarray]:
        P, r = self.P, self.r
        R = r[t - TD_YEAR + 1:t + 1]
        n_ok = np.isfinite(R).sum(0)
        m = self.rm[t - TD_YEAR + 1:t + 1]
        Rc = R - np.nanmean(R, 0)
        mc = m - np.nanmean(m)
        beta = np.nanmean(Rc * mc[:, None], 0) / np.nanmean(mc ** 2)
        vol = np.nanstd(R, 0)
        return {
            "MOM12_1": P[t - TD_MONTH] / P[t - TD_YEAR] - 1,
            "RESMOM": self.resmom(t),
            "HIGH52": P[t] / np.nanmax(P[t - TD_YEAR + 1:t + 1], 0),
            "EAR": self.ear(t),
            "SEAS": self.seasonal(t, horizon),
            "STREV": -(P[t] / P[t - TD_MONTH] - 1),
            "LOWVOL": np.where(n_ok >= 200, -vol, np.nan),
            "MAX": np.nanmax(r[t - TD_MONTH + 1:t + 1], 0),
            "BETA": np.where(n_ok >= 200, beta, np.nan),
            "VOL63": np.nanstd(r[t - 62:t + 1], 0) * np.sqrt(TD_YEAR),   # used for tilts, not tested
        }


def load_panel(universe: str = "us") -> Panel:
    """us: US-listed WLS members (market = SPY); intl: mapped non-US members in USD
    (market = EFA); global: both, in USD (market = SPY)."""
    from data import load_wls
    bench = pd.read_parquet(DATA / "bench_close.parquet")
    close = pd.read_parquet(DATA / "us_close.parquet")
    vol = pd.read_parquet(DATA / "us_volume.parquet")
    if universe == "us":
        return Panel(close, vol, bench["SPY"])
    wls = load_wls()
    ic = pd.read_parquet(DATA / "intl_close.parquet")
    iv = pd.read_parquet(DATA / "intl_volume.parquet")
    fx = pd.read_parquet(DATA / "fx.parquet")
    ccy = dict(zip(wls.yahoo, wls.ccy))
    alt = DATA / "intl_alt_map.csv"
    if alt.exists():
        for a, y in pd.read_csv(alt, index_col=0).iloc[:, 0].items():
            ccy[a] = ccy.get(y)
    if universe == "global_plus" and (DATA / "missing_close.parquet").exists():
        mm = pd.read_csv(DATA / "missing_map.csv").dropna(subset=["yahoo"])
        for y, e in zip(mm.yahoo, mm.exch):
            ccy[y] = "SAR" if e == "AB" else "INR"
        mc = pd.read_parquet(DATA / "missing_close.parquet")
        mv = pd.read_parquet(DATA / "missing_volume.parquet")
        mc = mc.loc[:, [c for c in mc.columns if c not in ic.columns]]
        ic = pd.concat([ic, mc], axis=1)
        iv = pd.concat([iv, mv.reindex(columns=mc.columns)], axis=1)
        universe = "global"
    ic = ic.loc[:, [c for c in ic.columns if ccy.get(c) in fx.columns]]
    iv = iv.reindex(columns=ic.columns)
    market = (bench["EFA"] if universe == "intl" else bench["SPY"]).loc["2005-01-01":]  # intl data starts 2005
    cal = market.dropna().index
    close, vol = close.reindex(cal), vol.reindex(cal)
    if universe == "global":
        ic, iv = pd.concat([close, ic], axis=1), pd.concat([vol, iv], axis=1)
    cc = pd.Series({c: ("USD" if c in close.columns else ccy[c]) for c in ic.columns})
    # local closes land on the US calendar; carry the last local close across local holidays
    ic = ic.reindex(ic.index.union(cal)).ffill(limit=3).reindex(cal)
    p = Panel(ic, iv.reindex(cal), market, fx=fx, ccy=cc)
    p.is_us = (cc.reindex(p.tickers) == "USD").values
    return p


def validated_mask(p: Panel, t: int) -> np.ndarray:
    """Universe the signals were tested on: US >= $5, international >= $1 (USD), >= $1M/day."""
    m = p.eligible(t, min_price=1.0, min_dv=1e6)
    is_us = getattr(p, "is_us", np.ones(len(m), bool))
    return m & ((p.px[t] >= 5.0) | ~is_us)


def pct_rank(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in (0, 1] among mask & finite; NaN elsewhere."""
    out = np.full(x.shape, np.nan)
    ok = mask & np.isfinite(x)
    if ok.sum() == 0:
        return out
    out[ok] = pd.Series(x[ok]).rank(pct=True).values
    return out


def composite(sig: dict[str, np.ndarray], mask: np.ndarray, names=("MOM12_1", "HIGH52", "EAR"),
              weights=None) -> np.ndarray:
    ranks = np.vstack([pct_rank(sig[n], mask) for n in names])
    w = np.ones(len(names)) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(ranks)
    num = np.nansum(ranks * w[:, None], 0)
    den = (ok * w[:, None]).sum(0)
    out = np.where(ok.all(0), num / np.where(den == 0, np.nan, den), np.nan)
    return np.where(mask, out, np.nan)


def top_k(score: np.ndarray, mask: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    ok = np.where(mask & np.isfinite(score))[0]
    if len(ok) < k:
        return ok
    jitter = rng.random(len(ok)) * 1e-12                       # random tie-breaking
    order = np.argsort(-(score[ok] + jitter))
    return ok[order[:k]]


def random_portfolio_returns(h: np.ndarray, k: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Mean return of n_draws uniformly random k-stock subsets of the vector h."""
    n = len(h)
    if n <= k:
        return np.full(n_draws, h.mean())
    keys = rng.random((n_draws, n))
    pick = np.argpartition(keys, k - 1, axis=1)[:, :k]
    return h[pick].mean(1)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 30:
        return np.nan
    return float(pd.Series(x[ok]).rank().corr(pd.Series(y[ok]).rank()))
