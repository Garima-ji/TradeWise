"""Phase 4 validation: sanity checks, out-of-time WAPE, placebo (lead price index)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import engine
from .data import ENDOG, ENDOG_BY_SPEC, FAMILY, PLACEBO, PRICE_M1, RIVALS, Y, Design
from .models import fit_m1, fit_m2, fit_m3, pooled

HOLDOUT_WEEKS = 52


# ----------------------------------------------------------------------------- sanity checks
def sanity(coefs: pd.DataFrame) -> pd.DataFrame:
    """Flag every violation on the preferred model per PPG (and on M1/M2 for the own price).
    Rules: own elasticities < 0; |promo| > |base| (expected usually, listed when not); same-family cross > 0;
    rival cross-price elasticities significantly < 0 (substitutes should be >= 0); competitor-group
    price-index coefficients significantly < 0 (a deeper competitor discount should not raise own volume).
    """
    out = []
    sig = lambda r: (r.ci_lo > 0) or (r.ci_hi < 0)                       # noqa: E731
    for (ppg, model, spec), g in coefs.groupby(["ppg_id", "model", "spec"]):
        if model == "M3" and not g.is_preferred.any():
            continue
        label = f"{model}" + (f"({spec})" if model == "M3" else "") + (" [preferred]" if g.is_preferred.any() else "")
        t = g.set_index("term")
        own = [PRICE_M1] if model == "M1" else ENDOG
        for term in own:
            if term in t.index and t.at[term, "coef"] >= 0:
                out.append((ppg, label, "own elasticity not negative", term, t.at[term, "coef"], sig(t.loc[term])))
        if model == "M1" or not set(ENDOG) <= set(t.index):
            continue
        b, p = t.at["log_regular_price", "coef"], t.at["log_price_index", "coef"]
        if abs(p) <= abs(b):
            out.append((ppg, label, "|promo| <= |base|", "log_price_index vs log_regular_price", p - b, None))
        if not g.is_preferred.any():
            continue                                    # cross checks only on the preferred model
        if FAMILY in t.index and t.at[FAMILY, "coef"] <= 0:
            out.append((ppg, label, "same-family cross elasticity not positive", FAMILY, t.at[FAMILY, "coef"],
                        sig(t.loc[FAMILY])))
        for r in RIVALS:
            if r in t.index and t.at[r, "coef"] < 0 and sig(t.loc[r]):
                out.append((ppg, label, "rival cross elasticity significantly negative", r, t.at[r, "coef"], True))
        for c in [c for c in t.index if c.startswith("cg_")]:
            if t.at[c, "coef"] < 0 and sig(t.loc[c]):
                out.append((ppg, label, "competitor-group index coefficient significantly negative", c,
                            t.at[c, "coef"], True))
    return pd.DataFrame(out, columns=["ppg_id", "model", "violation", "term", "value", "significant"])


# ----------------------------------------------------------------------------- out-of-time
def holdout_cutoff(panel: pd.DataFrame, weeks: int = HOLDOUT_WEEKS) -> int:
    """First week of the hold-out: the last `weeks` weeks in which this panel (one PPG's estimation sample)
    is observed. Per PPG, because the major domestic PPGs end at week 317 while imports run to 399."""
    w = np.sort(panel.week_id.unique())
    return int(w[-weeks])


def _predict_within(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], coef: np.ndarray,
                    resid: np.ndarray) -> np.ndarray:
    """Fitted log volume in `test` from a store-FE model fitted on `train`: store FE = mean(y - Xb) in
    train; back-transformed with Duan smearing."""
    xb_tr = train[cols].to_numpy(float) @ coef
    fe = pd.Series(train[Y].to_numpy() - xb_tr).groupby(train.store.to_numpy()).mean()
    log_hat = test.store.map(fe).to_numpy() + test[cols].to_numpy(float) @ coef
    return np.exp(log_hat) * np.mean(np.exp(resid))


def _wape(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.abs(y - yhat).sum() / y.sum())


def out_of_time(design: Design, preferred: str | None, cutoff: int | None = None) -> pd.DataFrame:
    d = design.data
    cutoff = holdout_cutoff(d) if cutoff is None else cutoff
    train, test = d[d.week_id < cutoff], d[d.week_id >= cutoff]
    test = test[test.store.isin(train.store.unique())]
    if len(test) == 0 or len(train) < 100:
        return pd.DataFrame()
    dt = replace(design, data=train.reset_index(drop=True))
    preds = {}
    f1 = fit_m1(dt)
    preds["M1"] = _predict_within(dt.data, test, [PRICE_M1], f1.coef, f1.resid)
    f2 = fit_m2(dt)
    preds["M2"] = _predict_within(dt.data, test, ENDOG + design.exog_m2, f2.coef, f2.resid)
    if preferred is not None:
        f3 = fit_m3(dt, preferred, ar=False)
        # tsls residuals use the actual (not projected) regressors, as needed for smearing
        preds[f"M3({preferred})"] = _predict_within(dt.data, test, f3.names, f3.coef, f3.resid)
    # baseline: store x week-of-year mean volume in training, falling back to the store mean
    woy = train.groupby(["store", "week_of_year"]).eq_volume.mean()
    st = train.groupby("store").eq_volume.mean()
    base = pd.Series(list(zip(test.store, test.week_of_year))).map(woy).to_numpy()
    preds["baseline"] = np.where(np.isnan(base), test.store.map(st).to_numpy(), base)
    y = test.eq_volume.to_numpy()
    rows = []
    for m, yh in preds.items():
        for subset, mask in (("all", np.ones(len(test), bool)), ("promo", test.is_promo.to_numpy(bool)),
                             ("non-promo", ~test.is_promo.to_numpy(bool))):
            if mask.sum():
                rows.append(dict(ppg_id=design.ppg_id, cutoff_week=cutoff, model=m if not m.startswith("M3") else "M3 preferred",
                                 spec=m, subset=subset, n=int(mask.sum()), abs_err=float(np.abs(y - yh)[mask].sum()),
                                 volume=float(y[mask].sum()), wape=_wape(y[mask], yh[mask])))
    return pd.DataFrame(rows)


def wape_summary(oot: pd.DataFrame) -> pd.DataFrame:
    """Volume-weighted WAPE over all PPGs (sum |err| / sum volume) by model x subset. 'M3 preferred'
    falls back to M2 for PPGs where no IV specification passed, so all models cover the same rows."""
    o = oot.copy()
    ppgs_m3 = set(o.loc[o.model == "M3 preferred", "ppg_id"])
    fb = o[(o.model == "M2") & ~o.ppg_id.isin(ppgs_m3)].assign(model="M3 preferred")
    o = pd.concat([o, fb])
    s = o.groupby(["model", "subset"])[["abs_err", "volume", "n"]].sum()
    s["wape"] = s.abs_err / s.volume
    return s.wape.unstack("subset")[["all", "promo", "non-promo"]].loc[["baseline", "M1", "M2", "M3 preferred"]]


# ----------------------------------------------------------------------------- placebo
def placebo(designs: list[Design]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """M2 + NEXT week's own log price index. Next week's price cannot cause this week's demand, so the
    coefficient should be ~0 (a non-zero value signals anticipation/pull-forward or omitted timing).
    Run (i) with all M2 controls (incl. promo_next_week, as specified) and (ii) without promo_next_week."""
    per, subs = [], []
    for d in designs:
        s = d.data.dropna(subset=[PLACEBO]).reset_index(drop=True)
        ds = replace(d, data=s)
        subs.append(ds)
        for variant, drop in (("all controls", []), ("without promo_next_week", ["promo_next_week_f"])):
            dv = replace(ds, controls=[c for c in ds.controls if c not in drop])
            f = fit_m2(dv, extra=[PLACEBO])
            t = f.table().set_index("term")
            per.append(dict(ppg_id=d.ppg_id, variant=variant, n=f.n, coef=t.at[PLACEBO, "coef"],
                            se=t.at[PLACEBO, "se"], ci_lo=t.at[PLACEBO, "ci_lo"], ci_hi=t.at[PLACEBO, "ci_hi"],
                            own_price_index=t.at["log_price_index", "coef"]))
    pooled_rows = []
    for variant, drop in (("all controls", []), ("without promo_next_week", ["promo_next_week_f"])):
        dv = [replace(d, controls=[c for c in d.controls if c not in drop]) for d in subs]
        f, _ = pooled(dv, None, extra=[PLACEBO])
        t = f.table().set_index("term")
        r = t.loc[PLACEBO]
        pooled_rows.append(dict(variant=variant, n=f.n, coef=r.coef, se=r.se, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                                se_2way=r.se_2way, ci2_lo=r.ci2_lo, ci2_hi=r.ci2_hi))
    return pd.DataFrame(per), pd.DataFrame(pooled_rows)
