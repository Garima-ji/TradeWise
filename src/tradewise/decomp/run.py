"""Phase 6 driver: dynamic models, source of volume, promo events + money + bootstrap, backtest, depth curves.

    .venv\\Scripts\\python.exe -m tradewise.decomp.run [--ppgs N] [--draws B]

Outputs: data/processed/promo_events.parquet, promo_event_scenarios.parquet, depth_curves.parquet,
         decomp_coefficients.parquet; reports/phase6/*.csv (+ charts via tradewise.decomp.charts).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as BT
from . import data as D
from . import events as E
from . import model as M

ROOT = D.ROOT
OUT = ROOT / "data" / "processed"
REPORT = ROOT / "reports" / "phase6"
N_DRAWS = 200
MIN_STORES, MIN_WEEKS = 20, 52          # as Phase 4
CURVE_COST, CURVE_FUNDING = "base", 0.5
MIN_EVENT_DEPTH = 0.05
PCTS = (5, 50, 95)


def _pct(a: np.ndarray, name: str) -> dict:
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanpercentile(a, PCTS, axis=1) if a.shape[1] > 1 else np.full((3, a.shape[0]), np.nan)
    return {f"{name}_p{p:02d}": q[i] for i, p in enumerate(PCTS)}


def prepare(db: Path = D.DB) -> dict:
    d = D.load(db)
    cal, ev_cols = D.calendar_controls(d["dates"])
    w = D.ppg_weights(d["allp"])
    chain = D.chain_ppg_week(d["allp"])
    events = E.build_events(chain)
    types = D.week_types(chain, events)
    panel = D.ppg_panel(d, chain, w, cal)
    panel["cost_base"] = D.base_cost(panel)
    return dict(d=d, cal=cal, ev_cols=ev_cols, w=w, chain=chain, events=events, types=types, panel=panel)


def main(db: Path = D.DB, n_ppgs: int | None = None, draws: int = N_DRAWS, out: Path = OUT,
         report: Path = REPORT) -> dict:
    t0 = time.time()
    report.mkdir(parents=True, exist_ok=True)
    S = prepare(db)
    panel, chain, events, types, ev_cols, w = (S[k] for k in ("panel", "chain", "events", "types", "ev_cols", "w"))
    focal = S["d"]["focal"].sort_values("revenue_rank")
    ppgs = [p for p in focal.ppg_id if p in set(panel.ppg_id)][:n_ppgs]

    # ---------------- Step 1: dynamic PPG models + placebo
    cols_ppg = M.design_cols(panel, ["category_promo_intensity", "family_promo_intensity"], ev_cols)
    fits, placebo, skipped = {}, [], {}
    for p in ppgs:
        x = panel[panel.ppg_id == p]
        s, _ = M.sample(x, cols_ppg)
        if s.store.nunique() < MIN_STORES or s.week_id.nunique() < MIN_WEEKS:
            skipped[p] = f"{s.store.nunique()} stores, {s.week_id.nunique()} weeks"
            continue
        fits[p] = M.fit(x, cols_ppg, p)
        placebo.append(M.placebo_fit(x, cols_ppg, p))
    ppgs = list(fits)
    placebo = pd.DataFrame(placebo)

    # ---------------- Step 2: brand-family and category models
    fam_of = panel.drop_duplicates("ppg_id").set_index("ppg_id").brand_family
    families = sorted({fam_of[p] for p in ppgs})
    levels = D.level_panels(S["d"], chain, w, S["cal"], families)
    lfits = {}
    for lab, s in levels.items():
        extra = [] if lab == "category" else ["category_promo_intensity"]
        lfits[lab] = M.fit(s, M.design_cols(s, extra, ev_cols), lab)

    coef_rows = []
    for lvl, dct in (("ppg", fits), ("level", lfits)):
        for k, f in dct.items():
            t = f.table.copy()
            t["unit"], t["level"], t["n"], t["n_stores"] = k, ("ppg" if lvl == "ppg" else
                                                              ("category" if k == "category" else "family")), f.n, len(f.stores)
            coef_rows.append(t)
    coefs = pd.concat(coef_rows, ignore_index=True)

    # ---------------- bootstrap draws (shared store resampling across all models)
    all_stores = np.unique(np.concatenate([f.stores for f in list(fits.values()) + list(lfits.values())]))
    counts = M.store_draws(all_stores, draws)
    bdraw = {k: M.bootstrap_coefs(f, counts) for k, f in {**fits, **lfits}.items()}

    m2 = BT.phase4_m2(ppgs)
    m2_cutoffs = {p: c for p, (_, c) in m2.items()}

    # ---------------- Step 3: events, decomposition, money
    sww = D.store_week_weights(S["d"]["allp"], w, families)
    ev_out, scen_out, pair_cache, cross_rows = [], [], {}, []
    for p in ppgs:
        f, ff, fc = fits[p], lfits[fam_of[p]], lfits["category"]
        rows = panel[(panel.ppg_id == p) & panel.log_regular_price.notna()].copy()
        rows["p_reg"] = np.exp(rows.log_regular_price)
        rows["p_obs"] = rows.p_reg * np.exp(rows.idx_cur.fillna(0.0))
        rows["cost_alt"] = rows.unit_cost_per_eq.where(rows.unit_cost_per_eq > 0)
        rows["cost_base"] = rows.cost_base.fillna(rows.cost_alt)
        rows["cost_alt"] = rows.cost_alt.fillna(rows.cost_base)
        rows = rows.merge(sww, on=["store", "week_id", "ppg_id"], how="left")
        evp = events[events.ppg_id == p]
        ci = chain[chain.ppg_id == p].set_index("week_id").chain_idx
        pairs = E.window_pairs(rows, evp, ci)
        pairs = pairs.dropna(subset=["cost_base", "cost_alt"])
        pair_cache[p] = pairs
        # direct cross-check: other own-family PPGs' and other families' volume regressed on THIS PPG's index
        xr = rows.assign(vol_fam_others=rows.fam_volume - rows.eq_volume,
                         vol_other_fams=rows.cat_volume - rows.fam_volume)
        direct = {}
        for name, col in (("cannibalised", "vol_fam_others"), ("switched", "vol_other_fams")):
            xx = xr[xr[col] > 0].assign(y=lambda z, c=col: np.log(z[c]))
            if xx.store.nunique() >= MIN_STORES and xx.week_id.nunique() >= MIN_WEEKS:
                fx = M.fit(xx, cols_ppg, f"{p} | {name}", y="y")
                direct[name] = fx.idx_coefs()
                cross_rows.append(fx.table.assign(unit=p, level=f"direct_{name}", n=fx.n))
            else:
                direct[name] = np.zeros(len(D.IDX))
        b_idx = f.idx_coefs()[:, None]
        point = E.decompose(pairs, b_idx, ff.idx_coefs()[:, None], fc.idx_coefs()[:, None])
        point |= E.money(point)
        Bi = np.stack([f.idx_coefs(c) for c in bdraw[p]], axis=1)                     # (6, B)
        bf = np.stack([ff.idx_coefs(c) for c in bdraw[fam_of[p]]], axis=1)
        bc = np.stack([fc.idx_coefs(c) for c in bdraw["category"]], axis=1)
        boot = E.decompose(pairs, Bi, bf, bc)
        boot |= E.money(boot)
        promo = pairs[pairs.seg == "promo"]
        extra = promo.assign(rev=promo.eq_volume * np.exp(promo.log_avg_price)).groupby("event_id").agg(
            promo_volume=("eq_volume", "sum"), promo_revenue=("rev", "sum"), n_stores=("store", "nunique"))
        cover = pairs.groupby("event_id").week_id.nunique().rename("window_weeks_observed")
        cols = {"event_id": point["event_id"]}
        cols |= {k: v[:, 0] for k, v in point.items()
                 if k != "event_id" and isinstance(v, np.ndarray) and v.ndim == 2}
        for k in ["net_lift", "share_cannibalised", "share_category", "share_switch",
                  "share_cannibalised_window", "share_category_window", "share_switch_window"] + \
                 [c for c in boot if c.startswith(("incr_gp_", "roi_"))]:
            cols |= _pct(boot[k], k)
        e = pd.DataFrame(cols)
        dsplit = E.direct_split(pairs, direct["cannibalised"], direct["switched"])
        e = (evp.merge(e, on="event_id").merge(extra, on="event_id", how="left").merge(cover, on="event_id", how="left")
             .merge(dsplit, left_on="event_id", right_index=True, how="left"))
        e["category_incremental_direct"] = e.net_lift - e.cannibalised_direct - e.switched_direct
        flags = {"window_weeks_expected": e.n_weeks + D.PRE_WEEKS + D.POST_WEEKS, "brand_family": fam_of[p],
                 # flag-only events: sale flag set chain-wide but chain discount < 5% (Phase 3 promo_min_discount)
                 "is_price_event": e.depth >= MIN_EVENT_DEPTH,
                 "in_holdout": e.start_week >= m2_cutoffs.get(p, 10**6)}
        for sc in E.scenario_names():
            flags[f"is_profitable_{sc}"] = e[f"incr_gp_{sc}"] > 0
            flags[f"is_profitable_cat_{sc}"] = e[f"incr_gp_cat_{sc}"] > 0
        ev_out.append(pd.concat([e, pd.DataFrame(flags, index=e.index)], axis=1))
    ev_df = pd.concat(ev_out, ignore_index=True)

    # long scenario table (Power BI friendly)
    for sc in E.scenario_names():
        c, f = sc.split("_f")
        scen_out.append(pd.DataFrame({
            "event_id": ev_df.event_id, "ppg_id": ev_df.ppg_id, "cost_scenario": c, "funding_share": int(f) / 100,
            "incr_gp": ev_df[f"incr_gp_{sc}"], "incr_gp_p05": ev_df[f"incr_gp_{sc}_p05"],
            "incr_gp_p50": ev_df[f"incr_gp_{sc}_p50"], "incr_gp_p95": ev_df[f"incr_gp_{sc}_p95"],
            "incr_gp_category_adjusted": ev_df[f"incr_gp_cat_{sc}"], "retailer_spend": ev_df[f"spend_{sc}"],
            "roi": ev_df[f"roi_{sc}"], "is_profitable": ev_df[f"is_profitable_{sc}"],
            "is_profitable_category_adjusted": ev_df[f"is_profitable_cat_{sc}"]}))
    scen = pd.concat(scen_out, ignore_index=True)

    # ---------------- Step 1 (WAPE) + Step 4 (backtest)
    rows_all, bts, lifts = [], [], BT.rot_lift_table(events[events.ppg_id.isin(ppgs)], chain, types)
    for p in ppgs:
        pred_m2, cutoff = m2[p]
        x = panel[panel.ppg_id == p]
        pr = BT.dynamic_predictions(x, fits[p].cols, cutoff)
        r = x[["store", "week_id", "eq_volume"]].merge(pr, on=["store", "week_id"]).merge(pred_m2, on=["store", "week_id"],
                                                                                         how="left")
        r = r.merge(types[types.ppg_id == p], on="week_id", how="left")
        r["ppg_id"], r["cutoff_week"] = p, cutoff
        rows_all.append(r)
        bts.append(BT.event_backtest(r, events[events.ppg_id == p], lifts, cutoff, types[types.ppg_id == p]))
    rows_all = pd.concat(rows_all, ignore_index=True)
    hold = rows_all[(rows_all.week_id >= rows_all.cutoff_week)].dropna(subset=["pred_dyn", "pred_m2"])
    wape_cmp = BT.row_level_comparison(hold)
    bt = pd.concat(bts, ignore_index=True)
    bt_sum = BT.backtest_summary(bt)

    # ---------------- Step 5: depth curves
    curves = []
    for p in ppgs:
        f = fits[p]
        evp = ev_df[ev_df.ppg_id == p]
        wk = np.sort(chain.loc[chain.ppg_id == p, "week_id"].unique())
        first_recent = wk[-52:].min()
        # baseline = model counterfactual volume per promo week (stores in the panel), recent events; frequent
        # promotions leave few clean non-promo weeks (e.g. Miller Lite 24: none in its last 52 weeks)
        rec = evp[evp.start_week >= first_recent]
        rec = rec if len(rec) else evp
        base_vol = rec.baseline_volume.sum() / rec.n_weeks.sum()
        x = panel[(panel.ppg_id == p) & (panel.week_id >= first_recent) & panel.log_regular_price.notna()]
        x = x[~x.is_promo.astype(bool)]
        P = np.average(np.exp(x.log_regular_price), weights=x.eq_volume)
        C = np.average(x.cost_base.fillna(x.unit_cost_per_eq), weights=x.eq_volume)
        L = int(max(1, round(evp.n_weeks.median())))
        loss = float(np.nanmedian(1 - evp.share_category))
        Bi = np.column_stack([f.idx_coefs()] + [f.idx_coefs(cc) for cc in bdraw[p]])     # point + draws
        r = E.depth_curve(Bi, L, base_vol, P, C, CURVE_FUNDING, loss_share=loss)
        for i, dpt in enumerate(r["depth"]):
            row = dict(ppg_id=p, depth=round(float(dpt), 2), n_weeks=L, base_weekly_volume=base_vol,
                       regular_price=P, unit_cost=C, cost_scenario=CURVE_COST, funding_share=CURVE_FUNDING,
                       loss_share=loss, observed_depth_p10=evp.depth.quantile(.1),
                       observed_depth_median=evp.depth.median(), observed_depth_p90=evp.depth.quantile(.9),
                       observed_depth_max=evp.depth.max())
            for k in ("net_lift", "gross_lift", "incr_profit", "incr_profit_cat", "spend", "roi"):
                v = r[k][i]
                row[k] = v[0]
                for q, val in zip(PCTS, np.nanpercentile(v[1:], PCTS)):
                    row[f"{k}_p{q:02d}"] = val
            curves.append(row)
    curves = pd.DataFrame(curves)
    curves["within_observed_range"] = curves.depth <= curves.observed_depth_max + 1e-9
    best = curves.loc[curves.groupby("ppg_id").incr_profit.idxmax()]
    curves["is_max_profit"] = curves.index.isin(best.index)
    # best depth among depths no deeper than the deepest event actually run (constant-elasticity curves explode
    # beyond the data: (1-d)^beta with beta ~ -5)
    inr = curves[curves.within_observed_range]
    best_in = inr.loc[inr.groupby("ppg_id").incr_profit.idxmax()]
    curves["is_max_profit_observed_range"] = curves.index.isin(best_in.index)

    # ---------------- save
    ev_df.to_parquet(out / "promo_events.parquet", index=False)
    scen.to_parquet(out / "promo_event_scenarios.parquet", index=False)
    curves.to_parquet(out / "depth_curves.parquet", index=False)
    if cross_rows:
        coefs = pd.concat([coefs, pd.concat(cross_rows, ignore_index=True)], ignore_index=True)
    coefs.to_parquet(out / "decomp_coefficients.parquet", index=False)
    placebo.to_csv(report / "placebo_lead3.csv", index=False)
    wape_cmp.to_csv(report / "wape_vs_m2.csv", index=False)
    bt.to_csv(report / "backtest_events.csv", index=False)
    bt_sum.to_csv(report / "backtest_summary.csv", index=False)
    pd.Series(skipped, name="reason").to_csv(report / "not_estimated.csv")
    return dict(fits=fits, lfits=lfits, coefs=coefs, placebo=placebo, events=ev_df, scen=scen, wape=wape_cmp,
                backtest=bt, backtest_summary=bt_sum, curves=curves, skipped=skipped, types=types, chain=chain,
                hold=hold, pairs=pair_cache, seconds=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppgs", type=int, default=None)
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    a = ap.parse_args()
    res = main(n_ppgs=a.ppgs, draws=a.draws)
    from . import charts
    charts.make_all(res, REPORT)
    print(res["wape"].round(3).to_string())
    print(res["backtest_summary"].round(3).to_string())
    print(f"{len(res['events'])} events; {res['seconds']:.0f}s")
