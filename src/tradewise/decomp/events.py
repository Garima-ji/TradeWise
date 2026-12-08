"""Phase 6 promo events: construction, counterfactual decomposition, source of volume, money, depth curves.

Counterfactual. For event e (PPG p, promo weeks s..t) the model's log-volume effect of the event on a store-week
row at week u is  delta_u = sum_k beta_k * I_k(u),  I_k(u) = price index of week u-k if u-k is a promo week of e,
else 0 (k = -2..3: leads 2..1, current, lags 1..3). Current week uses the store's own index, leads/lags the chain
index (as in the model). The counterfactual volume keeps everything else as observed, including the row's own
residual:  V_cf = V_obs * exp(-delta). So
  gross lift  = sum over promo weeks  V (1 - e^-delta)
  pre dip     = sum over weeks s-2..s-1  V (e^-delta - 1)      (> 0 when volume was held back before the promo)
  post dip    = sum over weeks t+1..t+3  V (e^-delta - 1)
  net lift    = gross - pre dip - post dip
Money (retailer P&L, per eq unit; c = unit cost scenario, f = brewer funding share of the discount):
  incremental GP = sum_promo [V (p - c + f d) - V_cf (P - c)] + sum_dips (V - V_cf)(p - c)
  retailer spend = (1 - f) * sum_promo d V          ROI = incremental GP / retailer spend
  subsidised volume cost = sum_promo d V_cf          (discount given away on volume that would have sold anyway)
with P = regular price, p = P e^{index} = shelf price, d = P - p.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .data import IDX, LAGS, POST_WEEKS, PRE_WEEKS

COSTS = ("base", "alt")
FUNDING = (0.0, 0.5, 1.0)
DEPTH_BUCKETS = [0.05, 0.10, 0.15, 0.20, 0.30, 1.0]


def scenario_names() -> list[str]:
    return [f"{c}_f{int(f * 100):03d}" for c in COSTS for f in FUNDING]


# ----------------------------------------------------------------------------- event construction
def build_events(chain: pd.DataFrame) -> pd.DataFrame:
    """Event = PPG x run of consecutive chain promo weeks (week_id + 1). A week that is not observed for the
    PPG (gap or missing chain week) or an observed non-promo week ends the event."""
    c = chain[chain.chain_promo].sort_values(["ppg_id", "week_id"]).copy()
    new = (c.ppg_id != c.ppg_id.shift()) | (c.week_id.diff() != 1)
    c["event_no"] = new.astype(int).groupby(c.ppg_id).cumsum()
    c["vi"] = c.chain_vol * c.chain_idx.fillna(0)
    e = c.groupby(["ppg_id", "event_no"], as_index=False).agg(
        start_week=("week_id", "min"), end_week=("week_id", "max"), n_weeks=("week_id", "size"),
        vi=("vi", "sum"), vol=("chain_vol", "sum"), promo_share=("promo_share", "mean"))
    e["avg_log_index"] = e.vi / e.vol
    e["depth"] = 1 - np.exp(e.avg_log_index)
    # round before bucketing: exp/log round-off would put an exact 20% discount (0.19999..) in [0.15, 0.2)
    e["depth_bucket"] = pd.cut(e.depth.round(9), DEPTH_BUCKETS, right=False).astype(str)
    e["event_id"] = e.ppg_id + " #" + e.start_week.astype(str)
    return e.drop(columns=["vi", "vol", "event_no"])


# ----------------------------------------------------------------------------- counterfactual design
def window_pairs(rows: pd.DataFrame, events: pd.DataFrame, chain_idx: pd.Series) -> pd.DataFrame:
    """One row per (event, store-week row in the event window s-2 .. t+3) with the masked index matrix
    M_k = index of week u-k if u-k in the event's promo weeks else 0, plus prices/costs/volumes.
    rows: one PPG's store-week rows (store, week_id, eq_volume, idx_cur, log_regular_price, ...).
    chain_idx: chain index of this PPG by week_id."""
    out = []
    for e in events.itertuples():
        w = rows[(rows.week_id >= e.start_week - PRE_WEEKS) & (rows.week_id <= e.end_week + POST_WEEKS)].copy()
        if w.empty:
            continue
        w["event_id"] = e.event_id
        w["seg"] = np.where(w.week_id < e.start_week, "pre", np.where(w.week_id > e.end_week, "post", "promo"))
        for k, name in zip(LAGS, IDX):
            src = w.week_id - k
            inside = (src >= e.start_week) & (src <= e.end_week)
            val = w.idx_cur.fillna(0.0) if k == 0 else src.map(chain_idx).fillna(0.0)
            w["M_" + name] = np.where(inside, val, 0.0)
        out.append(w)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def counterfactual_delta(pairs: pd.DataFrame, beta_idx: np.ndarray) -> np.ndarray:
    """delta (n_pairs x B) = M @ beta; beta_idx (6,) or (6, B)."""
    M = pairs[["M_" + c for c in IDX]].to_numpy(float)
    b = beta_idx if beta_idx.ndim == 2 else beta_idx[:, None]
    return M @ b


# ----------------------------------------------------------------------------- decomposition
def decompose(pairs: pd.DataFrame, beta_idx: np.ndarray, beta_fam: np.ndarray, beta_cat: np.ndarray) -> dict:
    """Per event (rows of the returned frames) and draw (columns). beta_* (6, B): lead2..lag3 coefficients of
    the PPG, own-family and category models.

    Source-of-volume shares, two versions:
      current-week (primary, as specified): gains from each level's current-week coefficient in the promo weeks;
      window (sensitivity): each level's full lead/lag effect summed over the event window (net of dips at that
        level), with the family/category index moved by omega x the PPG's index (omega = PPG weight share)."""
    b_fam0, b_cat0 = beta_fam[IDX.index("idx_cur")], beta_cat[IDX.index("idx_cur")]
    ev_codes, ev_ids = pd.factorize(pairs.event_id, sort=False)
    n_ev = len(ev_ids)
    seg = pairs.seg.to_numpy()

    def agg(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        A = sparse.csr_matrix((mask.astype(float), (ev_codes, np.arange(len(pairs)))), shape=(n_ev, len(pairs)))
        return np.asarray(A @ values)

    promo, pre, post = seg == "promo", seg == "pre", seg == "post"
    dip = pre | post
    V = pairs.eq_volume.to_numpy(float)[:, None]
    P = pairs.p_reg.to_numpy(float)[:, None]
    p = pairs.p_obs.to_numpy(float)[:, None]
    d = np.where(promo[:, None], P - p, 0.0)
    delta = counterfactual_delta(pairs, beta_idx)
    ecf = np.exp(-delta)
    Vcf = V * ecf
    res = {
        "gross_lift": agg(V - Vcf, promo), "pre_dip": agg(Vcf - V, pre), "post_dip": agg(Vcf - V, post),
        "baseline_volume": agg(Vcf, promo), "baseline_revenue": agg(Vcf * P, promo),
        "subsidised_volume_cost": agg(d * Vcf, promo), "discount_money": agg(d * V, promo),
    }
    res["net_lift"] = res["gross_lift"] - res["pre_dip"] - res["post_dip"]
    # source of volume: current-week effect of this PPG's promo on PPG, own family and category volume
    idx = pairs.idx_cur.fillna(0.0).to_numpy(float)[:, None]
    g_ppg = agg(V * (1 - np.exp(-delta_cur(pairs, beta_idx))), promo)
    g_fam = agg(pairs.fam_volume.to_numpy(float)[:, None] *
                (1 - np.exp(-b_fam0[None, :] * pairs.omega_fam.to_numpy(float)[:, None] * idx)), promo)
    g_cat = agg(pairs.cat_volume.to_numpy(float)[:, None] *
                (1 - np.exp(-b_cat0[None, :] * pairs.omega_cat.to_numpy(float)[:, None] * idx)), promo)
    with np.errstate(divide="ignore", invalid="ignore"):
        res["share_category"] = g_cat / g_ppg
        res["share_switch"] = (g_fam - g_cat) / g_ppg
        res["share_cannibalised"] = (g_ppg - g_fam) / g_ppg
    # window version: net gains over the whole window at each level
    M = pairs[["M_" + c for c in IDX]].to_numpy(float)
    allw = np.ones(len(pairs), bool)
    n_ppg = res["net_lift"]
    n_fam = agg(pairs.fam_volume.to_numpy(float)[:, None] *
                (1 - np.exp(-(M * pairs.omega_fam.fillna(0).to_numpy(float)[:, None]) @ beta_fam)), allw)
    n_cat = agg(pairs.cat_volume.to_numpy(float)[:, None] *
                (1 - np.exp(-(M * pairs.omega_cat.fillna(0).to_numpy(float)[:, None]) @ beta_cat)), allw)
    with np.errstate(divide="ignore", invalid="ignore"):
        res["share_category_window"] = n_cat / n_ppg
        res["share_switch_window"] = (n_fam - n_cat) / n_ppg
        res["share_cannibalised_window"] = (n_ppg - n_fam) / n_ppg
    for c in COSTS:
        cc = pairs[f"cost_{c}"].to_numpy(float)[:, None]
        base = agg(V * (p - cc) - Vcf * (P - cc), promo) + agg((V - Vcf) * (p - cc), dip)
        res[f"gp_core_{c}"] = base                                             # incremental GP at f = 0
        res[f"reg_margin_{c}"] = agg(V * (P - cc), promo) / agg(V, promo)        # avg regular unit margin
    res["event_id"] = np.asarray(ev_ids)
    return res


def direct_split(pairs: pd.DataFrame, beta_cann: np.ndarray, beta_switch: np.ndarray) -> pd.DataFrame:
    """Cross-check of the source of volume: volume lost by the PPG's own-family siblings (cannibalised) and by
    other families (switched), from regressions of their store-week volume on THIS PPG's price-index terms,
    summed over the event window: lost = -sum V_others (1 - exp(-M beta))."""
    ev = pairs.event_id.to_numpy()
    M = pairs[["M_" + c for c in IDX]].to_numpy(float)
    vf = (pairs.fam_volume - pairs.eq_volume).clip(lower=0).to_numpy(float)
    vo = (pairs.cat_volume - pairs.fam_volume).clip(lower=0).to_numpy(float)
    gain_f = vf * (1 - np.exp(-(M @ beta_cann)))
    gain_o = vo * (1 - np.exp(-(M @ beta_switch)))
    d = pd.DataFrame({"event_id": ev, "gf": gain_f, "go": gain_o}).groupby("event_id", sort=False).sum()
    return pd.DataFrame({"cannibalised_direct": -d.gf, "switched_direct": -d.go})


def delta_cur(pairs: pd.DataFrame, beta_idx: np.ndarray) -> np.ndarray:
    b = beta_idx if beta_idx.ndim == 2 else beta_idx[:, None]
    return pairs["M_idx_cur"].to_numpy(float)[:, None] * b[IDX.index("idx_cur")][None, :]


def money(res: dict) -> dict:
    """Scenario money from decompose() output: incremental GP (PPG P&L and category-adjusted), retailer spend,
    ROI, profitable flag. Category-adjusted GP also charges the regular margin of the cannibalised and switched
    volume (proxy: this PPG's regular unit margin)."""
    out = {}
    F = res["discount_money"]
    for c in COSTS:
        for f in FUNDING:
            k = f"{c}_f{int(f * 100):03d}"
            gp = res[f"gp_core_{c}"] + f * F
            # EXPLICIT clip (reported, not silent): a category share > 1 would credit the PPG with more category
            # volume than it gained itself, < 0 would charge more than its lift; the raw shares stay unclipped
            lost = res["net_lift"] * (1 - np.clip(res["share_category"], 0, 1)) * res[f"reg_margin_{c}"]
            spend = (1 - f) * F
            with np.errstate(divide="ignore", invalid="ignore"):
                roi = np.where(spend > 0, gp / spend, np.nan)
            out[f"incr_gp_{k}"] = gp
            out[f"incr_gp_cat_{k}"] = gp - lost
            out[f"spend_{k}"] = spend
            out[f"roi_{k}"] = roi
    return out


# ----------------------------------------------------------------------------- depth curves
def depth_curve(beta_idx: np.ndarray, n_weeks: int, base_vol: float, P: float, C: float, f: float,
                depths=np.arange(0.05, 0.401, 0.05), loss_share: np.ndarray | float = 0.0) -> dict:
    """Simulated standard event: n_weeks promo weeks at depth d on a chain baseline of base_vol per week.
    beta_idx (6, B). Returns arrays (n_depths x B): net_lift, incr_profit, incr_profit_cat, roi, spend."""
    b = beta_idx if beta_idx.ndim == 2 else beta_idx[:, None]
    weeks = np.arange(-PRE_WEEKS, n_weeks + POST_WEEKS)
    out = {k: [] for k in ("net_lift", "gross_lift", "incr_profit", "incr_profit_cat", "spend", "roi")}
    for dpt in depths:
        l = np.log(1 - dpt)
        # log multiplier per week: sum_k beta_k * l * 1[u-k in promo weeks]
        Mk = np.array([[l if 0 <= u - k < n_weeks else 0.0 for k in LAGS] for u in weeks])   # (W, 6)
        m = np.exp(Mk @ b)                                                                  # (W, B)
        promo = (weeks >= 0) & (weeks < n_weeks)
        V = base_vol * m
        price = P * (1 - dpt)
        gp = (V[promo] * (price - C + f * P * dpt) - base_vol * (P - C)).sum(0) + \
             ((V[~promo] - base_vol) * (P - C)).sum(0)
        net = (V - base_vol).sum(0)
        spend = (1 - f) * P * dpt * V[promo].sum(0)
        out["net_lift"].append(net)
        out["gross_lift"].append((V[promo] - base_vol).sum(0))
        out["incr_profit"].append(gp)
        out["incr_profit_cat"].append(gp - net * loss_share * (P - C))
        out["spend"].append(spend)
        out["roi"].append(np.where(spend > 0, gp / spend, np.nan))
    return {k: np.array(v) for k, v in out.items()} | {"depth": np.asarray(depths)}
