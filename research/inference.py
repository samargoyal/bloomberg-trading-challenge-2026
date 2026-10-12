"""Statistical inference for strategy returns.

- nw_test:              mean active return, Newey-West (HAC) t-stat and two-sided p-value
- bootstrap_test:       stationary (Politis-Romano) block bootstrap p-value and 95% CI
- random_portfolio_p:   Monte Carlo test vs. random portfolios of the same size/universe
- adjust:               Holm (FWER) and Benjamini-Hochberg (FDR) multiple-testing corrections
- spa / stepm:          Hansen (2005) SPA and Romano-Wolf StepM data-snooping tests
- deflated_sharpe:      Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio
- pbo_cscv:             Probability of Backtest Overfitting via CSCV (Bailey et al. 2017)
"""
from __future__ import annotations

from itertools import combinations
from math import e as EULER_E

import numpy as np
import statsmodels.api as sm
from arch.bootstrap import SPA, StationaryBootstrap, StepM
from scipy import stats
from statsmodels.stats.multitest import multipletests


def nw_test(x, lags: int = 3) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    res = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"mean": float(x.mean()), "t": float(res.tvalues[0]), "p": float(res.pvalues[0]), "n": len(x)}


def bootstrap_test(x, block: float = 3.0, reps: int = 5000, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = x.mean()
    bs = StationaryBootstrap(block, x - m, seed=seed)
    null = bs.apply(lambda a: a.mean(), reps).ravel()
    bs2 = StationaryBootstrap(block, x, seed=seed + 1)
    dist = bs2.apply(lambda a: a.mean(), reps).ravel()
    return {"p": float((np.abs(null) >= abs(m)).mean()),
            "ci_lo": float(np.percentile(dist, 2.5)), "ci_hi": float(np.percentile(dist, 97.5))}


def random_portfolio_p(strategy: np.ndarray, random: np.ndarray) -> dict:
    """strategy: (T,) monthly returns; random: (R, T) returns of random portfolios with the
    same size drawn from the same eligible universe each month. Compares mean monthly return
    of the strategy with that of each random strategy (one random draw per month)."""
    s = float(np.nanmean(strategy))
    rm = np.nanmean(random, axis=1)
    R = len(rm)
    p_up = (1 + (rm >= s).sum()) / (1 + R)
    p_dn = (1 + (rm <= s).sum()) / (1 + R)
    # average monthly percentile of the strategy inside the random distribution
    pct = np.nanmean((random < strategy[None, :]).mean(axis=0))
    return {"p_two": float(min(1.0, 2 * min(p_up, p_dn))), "p_up": float(p_up),
            "pct_beaten": float((rm < s).mean()), "avg_month_pct": float(pct)}


def adjust(pvals) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pvals, float)
    return multipletests(p, method="holm")[1], multipletests(p, method="fdr_bh")[1]


def spa(active: np.ndarray, block: float = 3.0, reps: int = 5000, seed: int = 0) -> dict:
    """H0: no strategy has positive expected active return. active: (T, S)."""
    losses = -active
    t = SPA(np.zeros(len(active)), losses, block_size=block, reps=reps, bootstrap="stationary",
            studentize=True, seed=seed)
    t.compute()
    return {k: float(v) for k, v in t.pvalues.items()}


def stepm(active: np.ndarray, names: list[str], size: float = 0.05, block: float = 3.0,
          reps: int = 5000, seed: int = 0) -> list[str]:
    import pandas as pd
    losses = pd.DataFrame(-active, columns=names)
    t = StepM(np.zeros(len(active)), losses, size=size, block_size=block, reps=reps,
              bootstrap="stationary", studentize=True, seed=seed)
    t.compute()
    return list(t.superior_models)


def deflated_sharpe(x: np.ndarray, sr_trials: np.ndarray) -> dict:
    """x: per-period returns of the selected strategy; sr_trials: per-period Sharpe ratios of
    every variant tried. Returns PSR-style probability that the true SR > max-of-N-noise SR."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    sr = x.mean() / x.std(ddof=1)
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    N = len(sr_trials)
    v = np.var(sr_trials, ddof=1)
    gamma = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - gamma) * stats.norm.ppf(1 - 1 / N) + gamma * stats.norm.ppf(1 - 1 / (N * EULER_E)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"sr_month": float(sr), "sr_annual": float(sr * np.sqrt(12)), "sr0_month": float(sr0),
            "dsr": float(stats.norm.cdf(z)), "n_trials": int(N), "T": T}


def pbo_cscv(M: np.ndarray, n_blocks: int = 16) -> dict:
    """M: (T, S) returns of S strategy variants. Probability that the in-sample best variant
    ranks below the median out-of-sample."""
    M = np.asarray(M, float)
    M = M[np.isfinite(M).all(1)]
    T, S = M.shape
    edges = np.linspace(0, T, n_blocks + 1).astype(int)
    blocks = [M[a:b] for a, b in zip(edges[:-1], edges[1:])]
    s1 = np.array([b.sum(0) for b in blocks])
    s2 = np.array([(b ** 2).sum(0) for b in blocks])
    n = np.array([len(b) for b in blocks])
    lams = []
    for C in combinations(range(n_blocks), n_blocks // 2):
        is_ = np.zeros(n_blocks, bool)
        is_[list(C)] = True

        def sharpe(mask):
            N = n[mask].sum()
            mu = s1[mask].sum(0) / N
            var = s2[mask].sum(0) / N - mu ** 2
            return mu / np.sqrt(var)

        sr_is, sr_oos = sharpe(is_), sharpe(~is_)
        best = int(np.argmax(sr_is))
        rank = stats.rankdata(sr_oos)[best] / (S + 1)
        lams.append(np.log(rank / (1 - rank)))
    lams = np.array(lams)
    return {"pbo": float((lams <= 0).mean()), "median_logit": float(np.median(lams)), "n_splits": len(lams)}
