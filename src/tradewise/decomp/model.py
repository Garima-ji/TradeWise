"""Phase 6 dynamic demand model (store FE, OLS) with store-block bootstrap via per-store sufficient statistics.

log_eq_volume ~ price index at leads 1-2, current, lags 1-3 + log regular price
                + [category / family promo intensity] + log traffic + holidays + Fourier k=3 + trend
                + post-break dummy | store FE
Fixed effects are removed by demeaning within store, so a bootstrap draw that repeats a store simply repeats
that store's demeaned rows: X'X and X'y of a draw = sum over drawn stores (with multiplicity) of per-store
blocks. That makes 200+ draws per model essentially free.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tradewise.elasticity import engine

from .data import FOURIER, IDX, PLACEBO

BASE_CONTROLS = ["log_store_traffic", *FOURIER, "trend_100w", "post_break"]


@dataclass
class LevelFit:
    level_id: str
    cols: list[str]
    coef: np.ndarray
    table: pd.DataFrame            # term, coef, se, ci, se_2way, ci2
    n: int
    stores: np.ndarray             # distinct stores in the estimation sample
    blocks_xx: np.ndarray          # (n_stores, k, k) per-store X'X (demeaned)
    blocks_xy: np.ndarray          # (n_stores, k)
    data: pd.DataFrame             # estimation sample (with demeaned columns not stored)
    resid: np.ndarray

    def b(self, name: str, coef: np.ndarray | None = None) -> float:
        c = self.coef if coef is None else coef
        return float(c[self.cols.index(name)]) if name in self.cols else 0.0

    def idx_coefs(self, coef: np.ndarray | None = None) -> np.ndarray:
        """Coefficients on IDX (lead2, lead1, cur, lag1, lag2, lag3), 0 where a term was dropped."""
        return np.array([self.b(c, coef) for c in IDX])


def design_cols(df: pd.DataFrame, extra: list[str], ev_cols: list[str]) -> list[str]:
    return IDX + ["log_regular_price"] + extra + BASE_CONTROLS + ev_cols


def sample(df: pd.DataFrame, cols: list[str], y: str = "log_eq_volume") -> tuple[pd.DataFrame, list[str]]:
    """Listwise deletion, FE singletons dropped, columns without within-store variation dropped."""
    s = df.dropna(subset=[y, *cols])
    s = s[s.groupby("store")["week_id"].transform("size") >= 2].reset_index(drop=True)
    dm = s[cols] - s.groupby("store")[cols].transform("mean")
    keep = [c for c in cols if dm[c].abs().max() > 1e-12]
    return s, keep


def fit(df: pd.DataFrame, cols: list[str], level_id: str, y: str = "log_eq_volume") -> LevelFit:
    s, cols = sample(df, cols, y)
    a = engine.demean(s, [y, *cols], "store")
    yd, X = a[:, 0], a[:, 1:]
    f = engine.ols(yd, X, cols, s.store.to_numpy(), s.week_id.to_numpy())
    stores, codes = np.unique(s.store.to_numpy(), return_inverse=True)
    k = X.shape[1]
    xx = np.zeros((len(stores), k, k))
    xy = np.zeros((len(stores), k))
    for i in range(len(stores)):
        m = codes == i
        xx[i] = X[m].T @ X[m]
        xy[i] = X[m].T @ yd[m]
    return LevelFit(level_id, cols, f.coef, f.table(), f.n, stores, xx, xy, s, f.resid)


def bootstrap_coefs(fit_: LevelFit, store_counts: pd.DataFrame) -> np.ndarray:
    """store_counts: (B x all stores) multiplicities from one shared resampling of stores. Returns (B x k)."""
    c = store_counts.reindex(columns=fit_.stores, fill_value=0).to_numpy(float)       # (B, S)
    XX = np.einsum("bs,sij->bij", c, fit_.blocks_xx)
    Xy = np.einsum("bs,si->bi", c, fit_.blocks_xy)
    return np.stack([np.linalg.lstsq(XX[i], Xy[i], rcond=None)[0] for i in range(len(c))])


def store_draws(stores: np.ndarray, B: int, seed: int = 6) -> pd.DataFrame:
    """Shared store-block bootstrap: B draws of len(stores) stores with replacement, as multiplicities."""
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(stores), np.full(len(stores), 1 / len(stores)), size=B)
    return pd.DataFrame(counts, columns=stores)


# ----------------------------------------------------------------------------- prediction (hold-out)
def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], y: str = "log_eq_volume") -> pd.DataFrame:
    """Fit on train (store FE), predict test volume: exp(FE_s + x b) * Duan smearing. Test rows of stores not in
    train, or with missing regressors, get NaN."""
    s, use = sample(train, cols, y)
    a = engine.demean(s, [y, *use], "store")
    b, *_ = np.linalg.lstsq(a[:, 1:], a[:, 0], rcond=None)
    resid = a[:, 0] - a[:, 1:] @ b
    fe = (s[y] - s[use].to_numpy(float) @ b).groupby(s.store).mean()
    t = test.copy()
    xb = t[use].to_numpy(float) @ b
    t["pred"] = np.exp(t.store.map(fe).to_numpy() + xb) * np.mean(np.exp(resid))
    return t


def placebo_fit(df: pd.DataFrame, cols: list[str], level_id: str) -> dict:
    """Dynamic model + lead-3 price index (not in the model). Should be ~0 if leads 1-2 capture anticipation."""
    f = fit(df, cols + [PLACEBO], level_id)
    r = f.table.set_index("term").loc[PLACEBO]
    return dict(ppg_id=level_id, n=f.n, coef=r.coef, se=r.se, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                se_2way=r.se_2way, ci2_lo=r.ci2_lo, ci2_hi=r.ci2_hi)
