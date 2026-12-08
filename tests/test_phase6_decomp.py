"""Phase 6: event construction, counterfactual masking, money arithmetic on a hand-made event, depth curve."""
import numpy as np
import pandas as pd
import pytest

from tradewise.decomp.data import IDX
from tradewise.decomp.events import build_events, counterfactual_delta, decompose, depth_curve, money, window_pairs

LOG80 = np.log(0.8)


def _chain(ppg, weeks_promo, weeks_regular, idx=LOG80):
    rows = [dict(ppg_id=ppg, week_id=w, chain_promo=True, chain_vol=100.0, chain_idx=idx, promo_share=0.9)
            for w in weeks_promo]
    rows += [dict(ppg_id=ppg, week_id=w, chain_promo=False, chain_vol=50.0, chain_idx=0.0, promo_share=0.0)
             for w in weeks_regular]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- event construction
def test_events_consecutive_weeks_and_breaks():
    # A: 10-12 promo, 13 regular, 14 promo, 15 missing (gap), 16-17 promo
    chain = pd.concat([_chain("A", [10, 11, 12, 14, 16, 17], [9, 13]),
                       _chain("B", [11, 12], [10, 13])])
    e = build_events(chain).sort_values(["ppg_id", "start_week"]).reset_index(drop=True)
    got = list(zip(e.ppg_id, e.start_week, e.end_week, e.n_weeks))
    assert got == [("A", 10, 12, 3), ("A", 14, 14, 1), ("A", 16, 17, 2), ("B", 11, 12, 2)]
    assert e.depth.round(10).eq(0.2).all()                     # 1 - exp(log 0.8)
    assert e.event_id.iloc[0] == "A #10"
    assert (e.depth_bucket == "[0.2, 0.3)").all()


def test_events_do_not_merge_across_ppgs():
    chain = pd.concat([_chain("A", [10, 11], []), _chain("B", [12, 13], [])])
    e = build_events(chain)
    assert len(e) == 2 and set(e.n_weeks) == {2}


# ----------------------------------------------------------------------------- counterfactual masking
def _rows(weeks, store=1, idx_promo=(10, 11)):
    return pd.DataFrame(dict(store=store, week_id=weeks, eq_volume=100.0,
                             idx_cur=[LOG80 if w in idx_promo else 0.0 for w in weeks]))


def test_index_zeroed_outside_event_promo_weeks():
    ev = pd.DataFrame(dict(event_id=["A #10"], start_week=[10], end_week=[11]))
    # chain index is also non-zero in week 13 (another event): it must NOT enter this event's counterfactual
    chain_idx = pd.Series({w: (LOG80 if w in (10, 11, 13) else 0.0) for w in range(5, 20)})
    rows = _rows(list(range(5, 20)), idx_promo=(10, 11, 13))
    p = window_pairs(rows, ev, chain_idx).set_index("week_id")
    assert list(p.index) == list(range(8, 15))                 # window = start-2 .. end+3
    assert p.seg.to_dict() == {8: "pre", 9: "pre", 10: "promo", 11: "promo", 12: "post", 13: "post", 14: "post"}
    nz = {c: sorted(p.index[p["M_" + c] != 0]) for c in IDX}
    assert nz == {"idx_lead2": [8, 9], "idx_lead1": [9, 10], "idx_cur": [10, 11], "idx_lag1": [11, 12],
                  "idx_lag2": [12, 13], "idx_lag3": [13, 14]}
    # week 13's own promo index never appears: lead1 at week 12 and cur at week 13 stay zero
    assert p.loc[12, "M_idx_lead1"] == 0 and p.loc[13, "M_idx_cur"] == 0
    # zero coefficients -> no counterfactual change anywhere
    assert np.all(counterfactual_delta(p.reset_index(), np.zeros(6)) == 0)


def test_counterfactual_delta_values():
    ev = pd.DataFrame(dict(event_id=["A #10"], start_week=[10], end_week=[10]))
    chain_idx = pd.Series({w: (LOG80 if w == 10 else 0.0) for w in range(5, 20)})
    p = window_pairs(_rows(list(range(5, 20)), idx_promo=(10,)), ev, chain_idx)
    beta = np.array([0.1, 0.2, -3.0, 0.4, 0.5, 0.6])
    d = counterfactual_delta(p, beta)[:, 0]
    expect = {8: 0.1, 9: 0.2, 10: -3.0, 11: 0.4, 12: 0.5, 13: 0.6}
    np.testing.assert_allclose(d, [expect[w] * LOG80 for w in p.week_id])


# ----------------------------------------------------------------------------- money on a hand-made event
def _hand_event():
    """One store, one promo week (10) at 20% off P=10 (p=8), V=200; pre week 9 V=100 at P; cost 6.
    beta: lead1 = 0.5, cur = -2, rest 0."""
    ev = pd.DataFrame(dict(event_id=["A #10"], start_week=[10], end_week=[10]))
    chain_idx = pd.Series({9: 0.0, 10: LOG80})
    rows = pd.DataFrame(dict(store=1, week_id=[9, 10], eq_volume=[100.0, 200.0], idx_cur=[0.0, LOG80]))
    p = window_pairs(rows, ev, chain_idx)
    p["p_reg"] = 10.0
    p["p_obs"] = np.where(p.week_id == 10, 8.0, 10.0)
    p["cost_base"] = 6.0
    p["cost_alt"] = 7.0
    for c in ("fam_volume", "cat_volume"):
        p[c] = p.eq_volume * 2
    p["omega_fam"] = p["omega_cat"] = 0.5
    beta = np.array([0.0, 0.5, -2.0, 0.0, 0.0, 0.0])[:, None]
    return p, beta


def test_decompose_hand_event():
    p, beta = _hand_event()
    r = decompose(p, beta, np.zeros((6, 1)), np.zeros((6, 1)))
    vcf_promo = 200 * 0.8 ** 2                               # V exp(-(-2 log .8)) = 128
    vcf_pre = 100 * 0.8 ** -0.5                              # 111.80
    assert r["baseline_volume"][0, 0] == pytest.approx(vcf_promo)
    assert r["gross_lift"][0, 0] == pytest.approx(200 - vcf_promo)
    assert r["pre_dip"][0, 0] == pytest.approx(vcf_pre - 100)
    assert r["post_dip"][0, 0] == pytest.approx(0)
    assert r["net_lift"][0, 0] == pytest.approx(200 - vcf_promo - (vcf_pre - 100))
    assert r["discount_money"][0, 0] == pytest.approx(2 * 200)
    assert r["subsidised_volume_cost"][0, 0] == pytest.approx(2 * vcf_promo)
    assert r["baseline_revenue"][0, 0] == pytest.approx(10 * vcf_promo)
    gp_base = 200 * (8 - 6) - vcf_promo * (10 - 6) + (100 - vcf_pre) * (10 - 6)
    assert r["gp_core_base"][0, 0] == pytest.approx(gp_base)
    assert r["gp_core_alt"][0, 0] == pytest.approx(200 * 1 - vcf_promo * 3 + (100 - vcf_pre) * 3)
    # family / category coefficients zero -> all lift is cannibalised
    assert r["share_cannibalised"][0, 0] == pytest.approx(1.0)
    assert r["share_category"][0, 0] == pytest.approx(0.0)


def test_money_scenarios_hand_event():
    p, beta = _hand_event()
    r = decompose(p, beta, np.zeros((6, 1)), np.zeros((6, 1)))
    m = money(r)
    core = r["gp_core_base"][0, 0]
    for f in (0.0, 0.5, 1.0):
        k = f"base_f{int(f * 100):03d}"
        assert m[f"incr_gp_{k}"][0, 0] == pytest.approx(core + f * 400)
        assert m[f"spend_{k}"][0, 0] == pytest.approx((1 - f) * 400)
    assert m["roi_base_f050"][0, 0] == pytest.approx((core + 200) / 200)
    assert m["roi_base_f000"][0, 0] == pytest.approx(core / 400)
    assert np.isnan(m["roi_base_f100"][0, 0])                 # retailer spends nothing
    # category-adjusted: share_category = 0 -> whole net lift charged at the regular margin
    reg_margin = 4.0
    assert m["incr_gp_cat_base_f050"][0, 0] == pytest.approx(core + 200 - r["net_lift"][0, 0] * reg_margin)


# ----------------------------------------------------------------------------- depth curve
def test_depth_curve_no_response_means_no_lift():
    c = depth_curve(np.zeros((6, 2)), n_weeks=2, base_vol=100, P=10, C=6, f=0.5)
    assert np.allclose(c["net_lift"], 0) and np.allclose(c["gross_lift"], 0)
    # no lift: profit = -(1 - f) x discount on baseline volume
    expect = -(0.5 * 10 * c["depth"] * 100 * 2)
    np.testing.assert_allclose(c["incr_profit"][:, 0], expect)
    np.testing.assert_allclose(c["roi"], -1.0)
