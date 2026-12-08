"""Fixed-effects OLS / 2SLS / two-step GMM with cluster-robust inference and weak-IV diagnostics.

Why own code: pyfixest (used as the reference implementation in tests) allows one endogenous regressor;
the Phase 4 IV models have two (log regular price and log price index).

Conventions
- Fixed effects are removed by within-transformation (one FE dimension, e.g. store or store x PPG).
- CRV1 small-sample factor: G/(G-1) * (N-1)/(N-K), K = number of slope parameters + 1 (FE nested in the
  cluster are not counted except for the absorbed intercept, as in pyfixest).
- Two-way clustering: V = V_a + V_b - V_ab (Cameron-Gelbach-Miller), each with its own G factor.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- helpers
def demean(df: pd.DataFrame, cols: list[str], fe: str | list[str]) -> np.ndarray:
    """Within-transform columns by the fixed effect(s) (one FE dimension, possibly a composite key)."""
    keys = fe if isinstance(fe, list) else [fe]
    x = df[cols].to_numpy(dtype=float)
    means = df[keys + cols].groupby(keys, sort=False)[cols].transform("mean").to_numpy(dtype=float)
    return x - means


def _codes(s: pd.Series | np.ndarray) -> np.ndarray:
    return pd.factorize(pd.Series(np.asarray(s)), sort=False)[0]


def _meat(scores: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, int]:
    """Sum over clusters of s_g s_g' where s_g = sum of row scores in cluster g."""
    codes = _codes(groups)
    G = codes.max() + 1
    sg = np.zeros((G, scores.shape[1]))
    np.add.at(sg, codes, scores)
    return sg.T @ sg, G


def cluster_vcov(bread: np.ndarray, scores: np.ndarray, clusters: list[np.ndarray], n: int, k: int) -> np.ndarray:
    """CRV1 sandwich; one cluster array -> one-way, two arrays -> two-way (CGM)."""
    def one(g):
        m, G = _meat(scores, g)
        adj = G / (G - 1) * (n - 1) / (n - k)
        return bread @ m @ bread * adj
    if len(clusters) == 1:
        return one(clusters[0])
    a, b = clusters
    ab = np.char.add(np.char.add(np.asarray(a).astype(str), "|"), np.asarray(b).astype(str))
    v = one(a) + one(b) - one(ab)
    # guard against non-PSD two-way estimates (standard fix: clip negative eigenvalues)
    w, q = np.linalg.eigh((v + v.T) / 2)
    return (q * np.clip(w, 0, None)) @ q.T


def wald_F(coef: np.ndarray, V: np.ndarray) -> float:
    """Wald statistic / number of restrictions (H0: coef = 0)."""
    coef = np.atleast_1d(coef)
    return float(coef @ np.linalg.pinv(V) @ coef) / len(coef)


# ----------------------------------------------------------------------------- results
@dataclass
class Fit:
    names: list[str]
    coef: np.ndarray
    vcov: np.ndarray
    vcov_2way: np.ndarray | None
    n: int
    n_clusters: int
    resid: np.ndarray
    diag: dict = field(default_factory=dict)

    def se(self, two_way: bool = False) -> np.ndarray:
        v = self.vcov_2way if two_way else self.vcov
        return np.sqrt(np.clip(np.diag(v), 0, None))

    def table(self, level: float = 0.95) -> pd.DataFrame:
        z = stats.norm.ppf(0.5 + level / 2)
        se, se2 = self.se(), (self.se(True) if self.vcov_2way is not None else np.full(len(self.coef), np.nan))
        return pd.DataFrame({
            "term": self.names, "coef": self.coef, "se": se,
            "ci_lo": self.coef - z * se, "ci_hi": self.coef + z * se,
            "se_2way": se2, "ci2_lo": self.coef - z * se2, "ci2_hi": self.coef + z * se2,
        })


# ----------------------------------------------------------------------------- estimators
def ols(y: np.ndarray, X: np.ndarray, names: list[str], cl: np.ndarray, cl2: np.ndarray | None = None) -> Fit:
    """OLS on already within-transformed data."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    n, k = X.shape
    k += 1                                                  # absorbed intercept (pyfixest convention)
    sc = X * u[:, None]
    V = cluster_vcov(XtX_inv, sc, [cl], n, k)
    V2 = cluster_vcov(XtX_inv, sc, [cl, cl2], n, k) if cl2 is not None else None
    return Fit(names, b, V, V2, n, len(np.unique(cl)), u)


def tsls(y, X_endog, X_exog, Z, names_endog, names_exog, cl, cl2=None, diagnostics=True, ar_grid=None) -> Fit:
    """2SLS on within-transformed data. Z = excluded instruments only (exogenous regressors are added).

    Diagnostics (cluster-robust, clustered on `cl`):
      fs_F_<endog>  first-stage Wald F of the excluded instruments (per endogenous regressor)
      sw_F_<endog>  Sanderson-Windmeijer conditional F (multiple endogenous regressors)
      J, J_p        Hansen J from two-step efficient GMM (overidentified only)
      ar_ci         Anderson-Rubin projection CIs for the endogenous coefficients (if ar_grid given)
    """
    X = np.column_stack([X_endog, X_exog])
    Zf = np.column_stack([Z, X_exog])
    n, k = X.shape
    k += 1                                                  # absorbed intercept (pyfixest convention)
    L, K = Z.shape[1], X_endog.shape[1]
    ZtZ_inv = np.linalg.pinv(Zf.T @ Zf)
    Xh = Zf @ (ZtZ_inv @ (Zf.T @ X))                      # projected regressors
    A = np.linalg.pinv(Xh.T @ X)
    b = A @ Xh.T @ y
    u = y - X @ b
    sc = Xh * u[:, None]
    V = cluster_vcov(A, sc, [cl], n, k)
    V2 = cluster_vcov(A, sc, [cl, cl2], n, k) if cl2 is not None else None
    fit = Fit(list(names_endog) + list(names_exog), b, V, V2, n, len(np.unique(cl)), u)
    if diagnostics:
        fit.diag.update(_first_stage(X_endog, X_exog, Z, names_endog, cl))
        if L > K:
            # exogenous regressors partialled out first (FWL, as ivreg2's partial()): the cluster weight
            # matrix is then L x L instead of (L + n_exog)^2, which stays full rank with ~80 clusters
            yp = _partial(y[:, None], X_exog)[:, 0]
            Xp, Zp = _partial(X_endog, X_exog), _partial(Z, X_exog)
            up = yp - Xp @ b[:K]
            fit.diag.update(_hansen_j(yp, Xp, Zp, up, cl, L - K))
        if ar_grid is not None:
            fit.diag["ar_ci"] = anderson_rubin_ci(y, X_endog, X_exog, Z, cl, b[:K], fit.se()[:K], **ar_grid)
    return fit


def _partial(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Residualise columns of M on W (FWL)."""
    if W.shape[1] == 0:
        return M
    coef, *_ = np.linalg.lstsq(W, M, rcond=None)
    return M - W @ coef


def _first_stage(X_endog, X_exog, Z, names_endog, cl) -> dict:
    out = {}
    n = len(Z)
    Zt = _partial(Z, X_exog)
    Xt = _partial(X_endog, X_exog)
    ZtZ_inv = np.linalg.pinv(Zt.T @ Zt)
    L, K = Z.shape[1], X_endog.shape[1]
    for j, name in enumerate(names_endog):
        pi = ZtZ_inv @ Zt.T @ Xt[:, j]
        e = Xt[:, j] - Zt @ pi
        V = cluster_vcov(ZtZ_inv, Zt * e[:, None], [cl], n, L + X_exog.shape[1])
        out[f"fs_F_{name}"] = wald_F(pi, V)
        if K > 1 and L >= K:
            # Sanderson-Windmeijer: IV-regress x_j on the other endogenous (instrumented by Z), then test the
            # excluded instruments on the residual; F = Wald / (L - K + 1).
            others = np.delete(Xt, j, axis=1)
            Ph = Zt @ (ZtZ_inv @ (Zt.T @ others))
            d = np.linalg.pinv(Ph.T @ others) @ Ph.T @ Xt[:, j]
            r = Xt[:, j] - others @ d
            g = ZtZ_inv @ Zt.T @ r
            er = r - Zt @ g
            Vg = cluster_vcov(ZtZ_inv, Zt * er[:, None], [cl], n, L + X_exog.shape[1])
            out[f"sw_F_{name}"] = float(g @ np.linalg.pinv(Vg) @ g) / (L - K + 1)
    return out


def _hansen_j(y, X, Zf, u_2sls, cl, df) -> dict:
    """Two-step efficient GMM with a cluster-robust weight matrix; J ~ chi2(L - K)."""
    S, G = _meat(Zf * u_2sls[:, None], cl)
    W = np.linalg.pinv(S)
    ZX, Zy = Zf.T @ X, Zf.T @ y
    b = np.linalg.pinv(ZX.T @ W @ ZX) @ ZX.T @ W @ Zy
    u = y - X @ b
    m, _ = _meat(Zf * u[:, None], cl)
    g = Zf.T @ u
    J = float(g @ np.linalg.pinv(m) @ g)
    return {"J": J, "J_df": df, "J_p": float(stats.chi2.sf(J, df))}


def anderson_rubin_ci(y, X_endog, X_exog, Z, cl, b_hat, se_hat, width: float = 10.0, points: int = 121,
                      level: float = 0.95) -> list[tuple[float, float]]:
    """Weak-IV-robust Anderson-Rubin confidence set (cluster-robust Wald version) on a grid around the 2SLS
    estimate (+-width SE per coefficient); returns the projection CI for each endogenous coefficient.
    (-inf / +inf when the accepted set reaches the grid edge; (nan, nan) when the set is empty).
    """
    K, L, n = X_endog.shape[1], Z.shape[1], len(y)
    yt = _partial(y[:, None], X_exog)[:, 0]
    Xt = _partial(X_endog, X_exog)
    Zt = _partial(Z, X_exog)
    A_inv = np.linalg.pinv(Zt.T @ Zt)
    # y(b) = yt - Xt b ; pi(b) = A_inv Zt' y(b) ; residual r(b) = M_Z y(b)
    pi0, PiX = A_inv @ Zt.T @ yt, A_inv @ Zt.T @ Xt                  # (L,), (L,K)
    r0, RX = yt - Zt @ pi0, Xt - Zt @ PiX                            # (n,), (n,K)
    codes = _codes(cl)
    G = codes.max() + 1
    s0 = np.zeros((G, L)); np.add.at(s0, codes, Zt * r0[:, None])
    sX = np.zeros((G, L, K))
    for j in range(K):
        np.add.at(sX[:, :, j], codes, Zt * RX[:, [j]])
    adj = G / (G - 1) * (n - 1) / (n - L - X_exog.shape[1])
    se_hat = np.where(np.isfinite(se_hat) & (se_hat > 0), se_hat, 1.0)
    axes = [np.linspace(b_hat[j] - width * se_hat[j], b_hat[j] + width * se_hat[j], points) for j in range(K)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, K)   # (P,K)
    pis = pi0[None, :] - grid @ PiX.T                                          # (P,L)
    S = s0[None, :, :] - np.einsum("glk,pk->pgl", sX, grid)                    # (P,G,L)
    meat = np.einsum("pgl,pgm->plm", S, S) * adj
    V = A_inv[None] @ meat @ A_inv[None]
    stat = np.einsum("pl,plm,pm->p", pis, np.linalg.pinv(V), pis)
    crit = stats.chi2.ppf(level, L)
    acc = grid[stat <= crit]
    out = []
    for j in range(K):
        if len(acc) == 0:
            out.append((np.nan, np.nan))
            continue
        lo, hi = acc[:, j].min(), acc[:, j].max()
        lo = -np.inf if np.isclose(lo, axes[j][0]) else lo
        hi = np.inf if np.isclose(hi, axes[j][-1]) else hi
        out.append((float(lo), float(hi)))
    return out
