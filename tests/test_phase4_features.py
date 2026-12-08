"""Phase 4 feature construction and validation helpers, on hand-made fixtures.

The SQL feature logic (Hausman instruments exclude own zone / own store; lags and leads never cross gaps
or stores; cost lag is exactly week - 4) is tested by dbt unit tests in dbt/models/phase4/_phase4.yml;
test_dbt_feature_unit_tests runs them from pytest.
"""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradewise.elasticity import data as D
from tradewise.elasticity import validation as V

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- dbt unit tests (SQL)
def _dbt() -> str | None:
    exe = ROOT / ".venv" / "Scripts" / "dbt.exe"
    return str(exe) if exe.exists() else shutil.which("dbt")


@pytest.mark.skipif(not (ROOT / "data/processed/warehouse/tradewise_dev.duckdb").exists() or _dbt() is None,
                    reason="dev warehouse or dbt not available")
def test_dbt_feature_unit_tests():
    """hausman_excludes_own_zone_and_own_store, lags_and_leads_never_cross_gaps (+ any other unit tests)."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([_dbt(), "test", "--select", "test_type:unit", "--profiles-dir", ".", "--target", "dev"],
                       cwd=ROOT / "dbt", capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:]
    for name in ("hausman_excludes_own_zone_and_own_store", "lags_and_leads_never_cross_gaps"):
        assert name in r.stdout


# ----------------------------------------------------------------------------- fixtures
def _panel(n_stores=3, weeks=(1, 2, 3, 5, 6, 7), ppg="P"):
    rows = []
    rng = np.random.default_rng(0)
    for s in range(1, n_stores + 1):
        for w in weeks:
            rows.append(dict(store=s, ppg_id=ppg, week_id=w, trend=w, special_event="Easter" if w == 2 else None,
                             promo_last_week=False if w > 1 else None, promo_next_week=False,
                             cg_a_log_price_index=None if w == 3 else -0.1, cg_empty_log_price_index=None,
                             xp_same_family_log_price=np.nan, eq_volume=10.0, is_promo=w % 2 == 0,
                             week_of_year=w, brand_family="F", **{c: rng.normal() for c in
                             [D.Y, D.PRICE_M1, *D.ENDOG, "log_store_traffic", *D.FOURIER, *D.RIVALS,
                              "hz_log_regular_price_other_zone", "hz_log_avg_price_other_zone",
                              "log_unit_cost_lag4", D.PLACEBO]}))
    return pd.DataFrame(rows)


def test_prepare_fills_group_gaps_and_drops_empty_groups():
    df, ev, cg = D.prepare(_panel())
    assert cg == ["cg_a_log_price_index"]                           # all-null group dropped
    assert (df.loc[df.week_id == 3, "cg_a_log_price_index"] == 0).all()   # no group sales -> no discount
    assert ev == ["ev_easter"] and df.ev_easter.sum() == 3
    assert df.loc[df.week_id == 1, "promo_last_week_f"].isna().all()       # gap stays missing -> dropped
    assert (df.trend_100w == df.trend / 100).all()


def test_design_listwise_deletion_and_family_rule():
    raw = _panel()
    raw.loc[(raw.store == 2) & (raw.week_id == 5), "hz_log_regular_price_other_zone"] = np.nan   # instrument gap
    df, ev, cg = D.prepare(raw)
    d = D.design_for(df, "P", ev, cg)
    assert D.FAMILY not in d.cross                                   # family price never observed -> not used
    assert not ((d.data.store == 2) & (d.data.week_id == 5)).any()   # common sample: instrument row dropped
    assert not (d.data.week_id == 1).any()                           # promo_last_week unknown -> dropped
    assert d.n_dropped == 3 + 1
    assert d.data[d.controls + d.cross].notna().all().all()


def test_design_drops_singleton_stores():
    raw = _panel()
    raw.loc[(raw.store == 3) & (raw.week_id != 2), D.Y] = np.nan     # store 3 keeps one row
    df, ev, cg = D.prepare(raw)
    d = D.design_for(df, "P", ev, cg)
    assert 3 not in set(d.data.store)


def test_estimable_thresholds():
    df, ev, cg = D.prepare(_panel(n_stores=3))
    ok, why = D.estimable(D.design_for(df, "P", ev, cg))
    assert not ok and "insufficient" in why


def test_holdout_cutoff_counts_observed_weeks_only():
    df = pd.DataFrame({"week_id": [1, 2, 3, 5, 6, 9, 9]})               # weeks 4, 7, 8 missing
    assert V.holdout_cutoff(df, weeks=3) == 5                        # last 3 observed weeks: 5, 6, 9
    assert V.holdout_cutoff(df, weeks=1) == 9


def test_predict_within_recovers_noiseless_model():
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"store": np.repeat([1, 2], n // 2), "x": rng.normal(size=n)})
    df[D.Y] = np.where(df.store == 1, 1.0, 3.0) - 2.0 * df.x
    train, test = df.iloc[::2], df.iloc[1::2]
    pred = V._predict_within(train, test, ["x"], np.array([-2.0]), np.zeros(len(train)))
    np.testing.assert_allclose(pred, np.exp(test[D.Y]), rtol=1e-10)


def test_sanity_flags_positive_own_and_negative_family():
    rows = []
    for term, coef in (("log_regular_price", 0.3), ("log_price_index", -0.1), (D.FAMILY, -0.5)):
        rows.append(dict(ppg_id="P", model="M3", spec="a", term=term, coef=coef, ci_lo=coef - 0.1,
                         ci_hi=coef + 0.1, is_preferred=True))
    s = V.sanity(pd.DataFrame(rows))
    v = set(s.violation)
    assert "own elasticity not negative" in v
    assert "|promo| <= |base|" in v
    assert "same-family cross elasticity not positive" in v
