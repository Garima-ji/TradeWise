"""Phase 6 out-of-time checks.

Hold-out = each PPG's last 52 observed weeks, with the SAME cutoff week as Phase 4 (computed on the Phase 4 M2
estimation sample), so the dynamic model and M2 are compared on identical store-week rows.

Step 1: row-level WAPE overall and by chain week type (promo / pre / post / other).
Step 4: event-window backtest. For each hold-out promo event (window = 2 pre + promo + 3 post weeks entirely in
the hold-out) predict the window's total volume with (i) the dynamic model, (ii) Phase 4 M2 and (iii) the rule
of thumb: this PPG's historical average lift in the same depth bucket (training events) x the store's recent
8-week non-promo baseline (pre/post weeks: baseline, i.e. no dips).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from tradewise.elasticity import data as ED
from tradewise.elasticity import models as EM
from tradewise.elasticity import validation as EV

from .data import POST_WEEKS, PRE_WEEKS
from .model import fit_predict

ROT_BASELINE_WEEKS = 8


def phase4_m2(ppg_ids: list[str]) -> dict[str, tuple[pd.DataFrame, int]]:
    """Phase 4 M2 refitted on each PPG's training weeks; predictions for all its design rows + the cutoff."""
    df, ev, cg = ED.prepare(ED.load_panel())
    out = {}
    for p in ppg_ids:
        d = ED.design_for(df, p, ev, cg)
        cutoff = EV.holdout_cutoff(d.data)
        tr = d.data[d.data.week_id < cutoff].reset_index(drop=True)
        f = EM.fit_m2(replace(d, data=tr))
        cols = ED.ENDOG + d.exog_m2
        pred = EV._predict_within(tr, d.data, cols, f.coef, f.resid)
        out[p] = (pd.DataFrame({"store": d.data.store, "week_id": d.data.week_id, "pred_m2": pred}), cutoff)
    return out


def dynamic_predictions(panel: pd.DataFrame, cols: list[str], cutoff: int) -> pd.DataFrame:
    tr = panel[panel.week_id < cutoff]
    t = fit_predict(tr, panel, cols)
    return t[["store", "week_id", "pred"]].rename(columns={"pred": "pred_dyn"})


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.abs(y - yhat).sum() / y.sum())


def row_level_comparison(rows: pd.DataFrame) -> pd.DataFrame:
    """rows: hold-out rows with eq_volume, pred_dyn, pred_m2, week_type (all PPGs). WAPE by subset."""
    out = []
    for sub, m in [("all", np.ones(len(rows), bool))] + [(t, rows.week_type.eq(t).to_numpy())
                                                        for t in ("promo", "pre", "post", "other")]:
        r = rows[m]
        out.append(dict(subset=sub, n_rows=len(r), volume=r.eq_volume.sum(),
                        wape_dynamic=wape(r.eq_volume.to_numpy(), r.pred_dyn.to_numpy()),
                        wape_m2=wape(r.eq_volume.to_numpy(), r.pred_m2.to_numpy())))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- rule of thumb
def rot_lift_table(events: pd.DataFrame, chain: pd.DataFrame, types: pd.DataFrame) -> pd.DataFrame:
    """Historical chain lift per event: mean weekly chain volume in promo weeks / mean over the last 8 observed
    non-promo weeks before the start - 1."""
    c = chain.merge(types, on=["ppg_id", "week_id"])
    rows = []
    for e in events.itertuples():
        h = c[(c.ppg_id == e.ppg_id)]
        base = h[(h.week_id < e.start_week) & (h.week_type != "promo")].nlargest(ROT_BASELINE_WEEKS, "week_id")
        pw = h[(h.week_id >= e.start_week) & (h.week_id <= e.end_week)]
        if len(base) == 0 or len(pw) == 0:
            continue
        rows.append(dict(event_id=e.event_id, ppg_id=e.ppg_id, depth_bucket=e.depth_bucket, end_week=e.end_week,
                         lift=pw.chain_vol.mean() / base.chain_vol.mean() - 1))
    return pd.DataFrame(rows)


def rot_lift(lifts: pd.DataFrame, ppg: str, bucket: str, cutoff: int) -> float:
    tr = lifts[lifts.end_week < cutoff]
    for m in ((tr.ppg_id == ppg) & (tr.depth_bucket == bucket), tr.ppg_id == ppg, tr.depth_bucket == bucket):
        if m.any():
            return float(tr.loc[m, "lift"].mean())
    return 0.0


def event_backtest(rows: pd.DataFrame, events: pd.DataFrame, lifts: pd.DataFrame, cutoff: int,
                   types: pd.DataFrame) -> pd.DataFrame:
    """rows: ALL rows of one PPG with eq_volume, pred_dyn, pred_m2 (predictions from training-only fits).
    events: this PPG's events. Returns one row per hold-out event with actual and predicted window volume."""
    t = types.set_index("week_id").week_type
    hist = rows.assign(week_type=rows.week_id.map(t))
    out = []
    for e in events[events.start_week >= cutoff + PRE_WEEKS].itertuples():
        lo, hi = e.start_week - PRE_WEEKS, e.end_week + POST_WEEKS
        w = rows[(rows.week_id >= lo) & (rows.week_id <= hi)].dropna(subset=["pred_dyn", "pred_m2"])
        if w.empty:
            continue
        lift = rot_lift(lifts, e.ppg_id, e.depth_bucket, cutoff)
        h = hist[(hist.week_id < lo) & (hist.week_type != "promo")]
        base = (h.sort_values("week_id").groupby("store").tail(ROT_BASELINE_WEEKS).groupby("store").eq_volume.mean())
        promo_wk = (w.week_id >= e.start_week) & (w.week_id <= e.end_week)
        rot = w.store.map(base).to_numpy() * np.where(promo_wk, 1 + lift, 1.0)
        keep = ~np.isnan(rot)
        w, rot = w[keep], rot[keep]
        out.append(dict(event_id=e.event_id, ppg_id=e.ppg_id, start_week=e.start_week, n_weeks=e.n_weeks,
                        depth=e.depth, rot_lift=lift, n_rows=len(w), actual=w.eq_volume.sum(),
                        pred_dynamic=w.pred_dyn.sum(), pred_m2=w.pred_m2.sum(), pred_rule_of_thumb=rot.sum()))
    return pd.DataFrame(out)


def backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    """Event-window WAPE and bias (sum(pred - actual) / sum(actual)) per method, volume-weighted."""
    out = []
    for m, col in (("dynamic model", "pred_dynamic"), ("Phase 4 M2", "pred_m2"),
                   ("rule of thumb", "pred_rule_of_thumb")):
        out.append(dict(method=m, n_events=len(bt), wape=wape(bt.actual.to_numpy(), bt[col].to_numpy()),
                        bias=float((bt[col] - bt.actual).sum() / bt.actual.sum()),
                        events_better_than_rot=int((np.abs(bt[col] - bt.actual) <
                                                    np.abs(bt.pred_rule_of_thumb - bt.actual)).sum())))
    return pd.DataFrame(out)
