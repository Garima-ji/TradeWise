"""Phase 6 data: chain-level promo calendar, dynamic PPG panel, brand-family and category store-week panels.

Conventions
- Price index = log(avg price / regular price) <= 0 (Phase 4). Leads/lags use the PPG's CHAIN-level index
  (volume-weighted across stores; promoted prices are chainwide, manual p. 19); the current week uses the
  store's own index. A lead/lag is missing when that week is not observed for the PPG (gaps are never filled).
- Fixed PPG weights w_p = mean weekly chain eq volume of the PPG over its observed weeks. They weight the
  family/category price indices and the promo-intensity variables, so an index moves by exactly
  w_p / sum(w) * index_p when only PPG p promotes.
- Chain promo week: >= 50% of the PPG's selling stores are on promo (store is_promo, Phase 3 definition).
"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "data" / "processed" / "warehouse" / "tradewise.duckdb"

CHAIN_PROMO_SHARE = 0.5
BREAK_WEEK = 317                       # domestic brands leave the beer file after this week (CLAUDE.md)
LAGS = [-2, -1, 0, 1, 2, 3]            # k: index of week t-k (negative = lead)
IDX = ["idx_lead2", "idx_lead1", "idx_cur", "idx_lag1", "idx_lag2", "idx_lag3"]
PLACEBO = "idx_lead3"
FOURIER = [f"fourier_{f}_{k}" for k in (1, 2, 3) for f in ("sin", "cos")]
PRE_WEEKS, POST_WEEKS = 2, 3


def _name(k: int) -> str:
    return "idx_cur" if k == 0 else (f"idx_lead{-k}" if k < 0 else f"idx_lag{k}")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ----------------------------------------------------------------------------- loading
def load(db: Path = DB) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(str(db), read_only=True)
    try:
        q = con.sql
        out = {
            "v2": q("""select store, ppg_id, week_id, brand_family, eq_volume, log_eq_volume, log_avg_price,
                              log_regular_price, log_price_index, is_promo, unit_cost_per_eq, log_store_traffic
                       from panel_ppg_store_week_v2""").df(),
            "allp": q("""select w.store, w.ppg_id, p.brand_family, w.week_id, w.eq_volume, w.log_regular_price,
                                w.log_price_index, w.is_promo
                         from int_ppg_price_week w
                         join (select distinct ppg_id, brand_family from dim_product) p using (ppg_id)""").df(),
            "traffic": q("""select store, week_id, ln(customer_count / days_reported) as log_store_traffic
                            from fact_store_traffic_weekly where customer_count > 0 and days_reported > 0""").df(),
            "dates": q("select week_id, week_of_year, special_event, start_date from dim_date").df(),
            "focal": q("select ppg_id, brand_family, revenue, revenue_rank from ppg_modelling_set").df(),
        }
    finally:
        con.close()
    return out


def calendar_controls(dates: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Week-level controls: Fourier k=1..3 (52-week period), holiday dummies, trend, post-break dummy."""
    d = dates[["week_id", "week_of_year", "special_event"]].copy()
    for k in (1, 2, 3):
        d[f"fourier_sin_{k}"] = np.sin(2 * np.pi * k * d.week_of_year / 52)
        d[f"fourier_cos_{k}"] = np.cos(2 * np.pi * k * d.week_of_year / 52)
    ev = []
    for e in sorted(d.special_event.dropna().unique()):
        c = "ev_" + slug(e)
        d[c] = (d.special_event == e).astype(float)
        ev.append(c)
    d["trend_100w"] = d.week_id / 100.0
    d["post_break"] = (d.week_id > BREAK_WEEK).astype(float)
    return d.drop(columns=["special_event"]), ev


# ----------------------------------------------------------------------------- chain level
def ppg_weights(allp: pd.DataFrame) -> pd.Series:
    """w_p = mean weekly chain eq volume over the PPG's observed weeks."""
    g = allp.groupby("ppg_id")
    return (g.eq_volume.sum() / g.week_id.nunique()).rename("w")


def chain_ppg_week(allp: pd.DataFrame) -> pd.DataFrame:
    """PPG x week: chain volume, volume-weighted chain price index, share of selling stores on promo."""
    a = allp.copy()
    a["vi"] = a.eq_volume * a.log_price_index
    a["v_idx"] = np.where(a.log_price_index.notna(), a.eq_volume, 0.0)
    g = a.groupby(["ppg_id", "brand_family", "week_id"], as_index=False).agg(
        chain_vol=("eq_volume", "sum"), vi=("vi", "sum"), v_idx=("v_idx", "sum"),
        promo_share=("is_promo", "mean"), n_stores=("store", "nunique"))
    g["chain_idx"] = g.vi / g.v_idx.replace(0, np.nan)
    g["chain_promo"] = g.promo_share >= CHAIN_PROMO_SHARE
    return g.drop(columns=["vi", "v_idx"])


def week_types(chain: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Label each PPG x week (observed) as promo / pre (1-2 weeks before an event) / post (1-3 after) / other.
    Priority promo > pre > post."""
    out = chain[["ppg_id", "week_id"]].copy()
    out["week_type"] = "other"
    lab = {}
    for e in events.itertuples():
        for w in range(e.end_week + 1, e.end_week + POST_WEEKS + 1):
            lab.setdefault((e.ppg_id, w), set()).add("post")
        for w in range(e.start_week - PRE_WEEKS, e.start_week):
            lab.setdefault((e.ppg_id, w), set()).add("pre")
        for w in range(e.start_week, e.end_week + 1):
            lab.setdefault((e.ppg_id, w), set()).add("promo")
    keys = list(zip(out.ppg_id, out.week_id))
    out["week_type"] = [next((t for t in ("promo", "pre", "post") if t in lab.get(k, ())), "other") for k in keys]
    return out


def leads_lags(series: pd.DataFrame, key: list[str], value: str, ks=LAGS, extra=(PLACEBO,)) -> pd.DataFrame:
    """Exact-week leads/lags of a chain-level series (key + week_id + value). Missing week -> NaN."""
    base = series[key + ["week_id", value]]
    out = base[key + ["week_id"]].copy()
    allk = [k for k in ks if k != 0] + ([-3] if PLACEBO in extra else [])
    for k in allk:
        s = base.rename(columns={value: _name(k) if k != -3 else PLACEBO}).copy()
        s["week_id"] = s["week_id"] + k                                  # value of week w appears at w+k
        out = out.merge(s, on=key + ["week_id"], how="left")
    return out


def intensities(chain: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    """Per PPG x week: category_promo_intensity (volume-weighted share of other-family beer PPGs on promo,
    chain-wide) and family_promo_intensity (other PPGs of the own family). 0 when no such PPG sells."""
    c = chain.merge(w, left_on="ppg_id", right_index=True)
    c["ws"] = c.w * c.promo_share
    fam = c.groupby(["week_id", "brand_family"])[["ws", "w"]].sum().rename(columns={"ws": "S_f", "w": "W_f"})
    tot = c.groupby("week_id")[["ws", "w"]].sum().rename(columns={"ws": "S_t", "w": "W_t"})
    c = c.join(fam, on=["week_id", "brand_family"]).join(tot, on="week_id")
    c["category_promo_intensity"] = ((c.S_t - c.S_f) / (c.W_t - c.W_f)).fillna(0.0)
    c["family_promo_intensity"] = ((c.S_f - c.ws) / (c.W_f - c.w)).where(c.W_f - c.w > 1e-9, 0.0).fillna(0.0)
    return c[["ppg_id", "week_id", "category_promo_intensity", "family_promo_intensity"]]


# ----------------------------------------------------------------------------- panels
def ppg_panel(d: dict, chain: pd.DataFrame, w: pd.Series, cal: pd.DataFrame) -> pd.DataFrame:
    """Dynamic PPG panel (focal PPGs, store x week, from panel_ppg_store_week_v2)."""
    p = d["v2"].copy()
    p["idx_cur"] = p.log_price_index
    ll = leads_lags(chain, ["ppg_id"], "chain_idx")
    p = p.merge(ll, on=["ppg_id", "week_id"], how="left")
    p = p.merge(intensities(chain, w), on=["ppg_id", "week_id"], how="left")
    p = p.merge(cal, on="week_id", how="left")
    return p


def _level_panel(allp: pd.DataFrame, w: pd.Series, members: pd.Series | None, label: str) -> pd.DataFrame:
    """Store x week aggregate over a set of PPGs (members = boolean mask on allp, None = all beer)."""
    a = allp if members is None else allp[members]
    a = a.merge(w, left_on="ppg_id", right_index=True)
    a["reg_dev"] = a.log_regular_price - a.groupby("ppg_id").log_regular_price.transform("mean")
    ok = a.log_price_index.notna()
    a["w_ok"] = np.where(ok, a.w, 0.0)
    a["wi"] = np.where(ok, a.w * a.log_price_index, 0.0)
    a["wr"] = np.where(ok, a.w * a.reg_dev, 0.0)
    s = a.groupby(["store", "week_id"], as_index=False).agg(eq_volume=("eq_volume", "sum"), W=("w_ok", "sum"),
                                                            wi=("wi", "sum"), wr=("wr", "sum"))
    s["idx_cur"] = s.wi / s.W.replace(0, np.nan)
    s["log_regular_price"] = s.wr / s.W.replace(0, np.nan)          # fixed-weight regular-price deviation index
    s["level_id"] = label
    return s.drop(columns=["wi", "wr"])


def _level_chain_index(chain: pd.DataFrame, w: pd.Series, members: pd.Series | None, label: str) -> pd.DataFrame:
    c = chain if members is None else chain[members]
    c = c.merge(w, left_on="ppg_id", right_index=True).dropna(subset=["chain_idx"])
    c["wi"] = c.w * c.chain_idx
    g = c.groupby("week_id", as_index=False)[["wi", "w"]].sum()
    g["chain_idx"] = g.wi / g.w
    g["level_id"] = label
    return g[["level_id", "week_id", "chain_idx"]]


def level_panels(d: dict, chain: pd.DataFrame, w: pd.Series, cal: pd.DataFrame,
                 families: list[str]) -> dict[str, pd.DataFrame]:
    """Brand-family panels (one per family) and the category panel, with leads/lags, controls and the
    category promo intensity excluding the own family (family level only)."""
    allp, traffic = d["allp"], d["traffic"]
    out = {}
    inten = chain.merge(w, left_on="ppg_id", right_index=True)
    inten["ws"] = inten.w * inten.promo_share
    tot = inten.groupby("week_id")[["ws", "w"]].sum()
    for f in families + [None]:
        label = "category" if f is None else f
        m_a = None if f is None else allp.brand_family.eq(f)
        m_c = None if f is None else chain.brand_family.eq(f)
        s = _level_panel(allp, w, m_a, label)
        ci = _level_chain_index(chain, w, m_c, label)
        s = s.merge(leads_lags(ci, ["level_id"], "chain_idx"), on=["level_id", "week_id"], how="left")
        if f is not None:
            fam = inten[inten.brand_family == f].groupby("week_id")[["ws", "w"]].sum()
            ci2 = ((tot.ws - fam.ws.reindex(tot.index, fill_value=0)) /
                   (tot.w - fam.w.reindex(tot.index, fill_value=0))).rename("category_promo_intensity")
            s = s.merge(ci2, left_on="week_id", right_index=True, how="left")
        s = s.merge(traffic, on=["store", "week_id"], how="left").merge(cal, on="week_id", how="left")
        s = s[s.eq_volume > 0]
        s["log_eq_volume"] = np.log(s.eq_volume)
        out[label] = s
    return out


def store_week_weights(allp: pd.DataFrame, w: pd.Series, families: list[str]) -> pd.DataFrame:
    """Per store x week x PPG: the PPG's weight share in its family index and in the category index
    (normalised over PPGs with a price index in that store-week, as in _level_panel)."""
    a = allp[allp.log_price_index.notna()].merge(w, left_on="ppg_id", right_index=True)
    a["W_fam"] = a.groupby(["store", "week_id", "brand_family"]).w.transform("sum")
    a["W_cat"] = a.groupby(["store", "week_id"]).w.transform("sum")
    fam_vol = allp.groupby(["store", "week_id", "brand_family"]).eq_volume.sum().rename("fam_volume")
    cat_vol = allp.groupby(["store", "week_id"]).eq_volume.sum().rename("cat_volume")
    a = a.join(fam_vol, on=["store", "week_id", "brand_family"]).join(cat_vol, on=["store", "week_id"])
    a["omega_fam"], a["omega_cat"] = a.w / a.W_fam, a.w / a.W_cat
    return a[["store", "week_id", "ppg_id", "omega_fam", "omega_cat", "fam_volume", "cat_volume"]]


# ----------------------------------------------------------------------------- costs
def base_cost(p: pd.DataFrame, window: int = 8) -> pd.Series:
    """Cost scenario 'base': smoothed regular-week implied unit cost per store x PPG = median of
    unit_cost_per_eq over the prior `window` observed non-promo weeks (strictly before the week); before the
    first such week, the series' median non-promo cost (docs/margin_notes.md option B, at PPG level)."""
    out = pd.Series(np.nan, index=p.index)
    for (s, g), x in p.groupby(["store", "ppg_id"], sort=False):
        x = x.sort_values("week_id")
        reg = x[(~x.is_promo.astype(bool)) & (x.unit_cost_per_eq > 0)]
        if reg.empty:
            continue
        roll = reg.unit_cost_per_eq.rolling(window, min_periods=1).median()
        ref = pd.DataFrame({"week_id": reg.week_id.to_numpy() + 0.5, "c": roll.to_numpy()})   # usable next week on
        m = pd.merge_asof(x[["week_id"]].astype(float).reset_index(), ref, on="week_id", direction="backward")
        c = m.set_index("index").c.fillna(reg.unit_cost_per_eq.median())
        out.loc[c.index] = c.to_numpy()
    return out
