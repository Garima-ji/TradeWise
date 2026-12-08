"""The own FE-OLS/2SLS engine must match pyfixest (reference) and recover known parameters."""
import numpy as np
import pandas as pd
import pyfixest as pf
import pytest

from tradewise.elasticity import engine


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    G, T = 40, 60
    store = np.repeat(np.arange(G), T)
    week = np.tile(np.arange(T), G)
    fe = rng.normal(0, 1, G)[store]
    z1, z2, w = rng.normal(size=(3, G * T))
    shock = rng.normal(size=G * T) + rng.normal(0, 0.5, G)[store]          # clustered error
    x1 = 0.8 * z1 + 0.3 * z2 + 0.5 * shock + rng.normal(size=G * T)       # endogenous
    y = 2.0 + fe - 1.5 * x1 + 0.7 * w + shock
    return pd.DataFrame(dict(store=store, week=week, y=y, x1=x1, w=w, z1=z1, z2=z2))


def _within(df, cols):
    return engine.demean(df, cols, "store")


def test_ols_matches_pyfixest(panel):
    ref = pf.feols("y ~ x1 + w | store", data=panel, vcov={"CRV1": "store"})
    d = _within(panel, ["y", "x1", "w"])
    fit = engine.ols(d[:, 0], d[:, 1:], ["x1", "w"], panel.store.to_numpy())
    np.testing.assert_allclose(fit.coef, ref.coef().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(fit.se(), ref.se().to_numpy(), rtol=1e-6)


def test_iv_matches_pyfixest_and_recovers_truth(panel):
    ref = pf.feols("y ~ w + [x1 ~ z1 + z2] | store", data=panel, vcov={"CRV1": "store"})
    d = _within(panel, ["y", "x1", "w", "z1", "z2"])
    fit = engine.tsls(d[:, 0], d[:, [1]], d[:, [2]], d[:, 3:5], ["x1"], ["w"], panel.store.to_numpy(),
                      ar_grid={"width": 8, "points": 401})
    np.testing.assert_allclose(fit.coef, ref.coef().loc[["x1", "w"]].to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(fit.se(), ref.se().loc[["x1", "w"]].to_numpy(), rtol=1e-6)
    assert abs(fit.coef[0] + 1.5) < 0.1                           # true -1.5
    lo, hi = fit.diag["ar_ci"][0]
    assert lo < -1.5 < hi                                         # AR set covers the truth
    assert fit.diag["fs_F_x1"] > 10 and fit.diag["J_p"] > 0.01    # strong, valid instruments


def test_ols_biased_when_endogenous(panel):
    d = _within(panel, ["y", "x1", "w"])
    fit = engine.ols(d[:, 0], d[:, 1:], ["x1", "w"], panel.store.to_numpy())
    assert fit.coef[0] > -1.4                                     # OLS biased towards zero here


def test_hansen_j_rejects_invalid_instrument(panel):
    df = panel.copy()
    df["z_bad"] = df.z1 + 0.8 * (df.y - 2 + 1.5 * df.x1 - 0.7 * df.w)   # correlated with the error
    d = _within(df, ["y", "x1", "w", "z1", "z_bad"])
    fit = engine.tsls(d[:, 0], d[:, [1]], d[:, [2]], d[:, 3:5], ["x1"], ["w"], df.store.to_numpy())
    assert fit.diag["J_p"] < 0.01


def test_two_endogenous_and_sw_f(panel):
    rng = np.random.default_rng(1)
    df = panel.copy()
    df["z3"] = rng.normal(size=len(df))
    df["x2"] = 0.9 * df.z3 + 0.2 * df.z1 + rng.normal(size=len(df))
    df["y2"] = df.y - 0.5 * df.x2
    d = _within(df, ["y2", "x1", "x2", "w", "z1", "z2", "z3"])
    fit = engine.tsls(d[:, 0], d[:, 1:3], d[:, [3]], d[:, 4:7], ["x1", "x2"], ["w"], df.store.to_numpy(),
                      ar_grid={"width": 8, "points": 81})
    assert abs(fit.coef[0] + 1.5) < 0.15 and abs(fit.coef[1] + 0.5) < 0.15
    assert fit.diag["sw_F_x1"] > 10 and fit.diag["sw_F_x2"] > 10
    (lo1, hi1), (lo2, hi2) = fit.diag["ar_ci"]
    assert lo1 < -1.5 < hi1 and lo2 < -0.5 < hi2
