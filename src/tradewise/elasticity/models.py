"""Phase 4 models per focal PPG: M1 naive OLS, M2 OLS + controls, M3 IV (instrument sets a, b, c),
plus the preferred-specification rule. FE: store (within one PPG = store x PPG). Clustered by store;
two-way (store, week) reported alongside.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pyfixest as pf

from . import engine
from .data import ENDOG, ENDOG_BY_SPEC, INSTRUMENTS, PRICE_M1, Y, Design

F_MIN = 10.0        # weak-instrument threshold
J_P_MIN = 0.05      # Hansen J: do not reject at 5%
SPEC_ORDER = ["c", "a", "b"]   # prefer the overidentified (testable) set, then Hausman, then cost-only
AR_GRID = {"width": 10.0, "points": 61}


def _arrays(design: Design, cols: list[str], fe: str = "store") -> np.ndarray:
    return engine.demean(design.data, cols, fe)


def _rows(fit: engine.Fit, design: Design, model: str, spec: str, extra: dict | None = None) -> list[dict]:
    t = fit.table()
    t["ppg_id"], t["model"], t["spec"], t["n"], t["n_clusters"] = design.ppg_id, model, spec, fit.n, fit.n_clusters
    for k, v in {**fit.diag, **(extra or {})}.items():
        if k != "ar_ci":
            t[k] = v
    if "ar_ci" in fit.diag:
        names_endog = [n for n in fit.names if n in ENDOG]
        ar = dict(zip(names_endog, fit.diag["ar_ci"]))
        t["ar_lo"] = t.term.map(lambda x: ar.get(x, (np.nan, np.nan))[0])
        t["ar_hi"] = t.term.map(lambda x: ar.get(x, (np.nan, np.nan))[1])
    return t.to_dict("records")


def fit_m1(design: Design) -> engine.Fit:
    a = _arrays(design, [Y, PRICE_M1])
    return engine.ols(a[:, 0], a[:, 1:], [PRICE_M1], design.data.store.to_numpy(), design.data.week_id.to_numpy())


def fit_m2(design: Design, extra: list[str] | None = None) -> engine.Fit:
    cols = ENDOG + design.exog_m2 + (extra or [])
    a = _arrays(design, [Y, *cols])
    return engine.ols(a[:, 0], a[:, 1:], cols, design.data.store.to_numpy(), design.data.week_id.to_numpy())


def fit_m3(design: Design, spec: str, ar: bool = True) -> engine.Fit:
    endog = ENDOG_BY_SPEC[spec]
    exog = [c for c in ENDOG if c not in endog] + design.exog_m2
    z = INSTRUMENTS[spec]
    a = _arrays(design, [Y, *endog, *exog, *z])
    ne, nx = len(endog), len(exog)
    return engine.tsls(a[:, 0], a[:, 1:1 + ne], a[:, 1 + ne:1 + ne + nx], a[:, 1 + ne + nx:], endog, exog,
                       design.data.store.to_numpy(), design.data.week_id.to_numpy(),
                       ar_grid=AR_GRID if ar else None)


def effective_f_spec_b(design: Design) -> float:
    """Montiel Olea-Pflueger effective F for the single-endogenous spec (b), via pyfixest."""
    exog = " + ".join(["log_price_index", *design.exog_m2])
    fml = f"{Y} ~ {exog} + [log_regular_price ~ {INSTRUMENTS['b'][0]}] | store"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = pf.feols(fml, data=design.data, vcov={"CRV1": "store"})
            fit.IV_Diag()
    except Exception:                                   # e.g. no first-stage variation: not identified
        return np.nan
    d = fit.first_stage.diagnostics
    for key in ("eff_f", "effective_f", "eff_F"):
        try:
            return float(d[key])
        except (KeyError, TypeError, IndexError):
            continue
    return float(getattr(d, "eff_f", np.nan))


def weak_f(spec: str, diag: dict) -> float:
    """Weak-ID statistic used by the selection rule: min Sanderson-Windmeijer F over the endogenous
    regressors (two endogenous), or the effective F (one endogenous, spec b)."""
    if spec == "b":
        return diag.get("eff_F", diag.get("fs_F_log_regular_price", np.nan))
    return min(diag.get(f"sw_F_{e}", np.nan) for e in ENDOG)


def passes(spec: str, diag: dict) -> bool:
    f = weak_f(spec, diag)
    j_ok = diag.get("J_p", 1.0) >= J_P_MIN if "J_p" in diag else True
    return bool(np.isfinite(f) and f >= F_MIN and j_ok)


def estimate_ppg(design: Design) -> tuple[list[dict], dict]:
    """All models for one PPG. Returns (coefficient rows, per-spec diagnostics incl. preferred spec)."""
    rows, diags = [], {}
    rows += _rows(fit_m1(design), design, "M1", "-")
    rows += _rows(fit_m2(design), design, "M2", "-")
    for spec in INSTRUMENTS:
        fit = fit_m3(design, spec)
        if spec == "b":
            fit.diag["eff_F"] = effective_f_spec_b(design)
        fit.diag["weak_F"] = weak_f(spec, fit.diag)
        fit.diag["passes"] = passes(spec, fit.diag)
        diags[spec] = fit.diag
        rows += _rows(fit, design, "M3", spec)
    preferred = next((s for s in SPEC_ORDER if diags[s]["passes"]), None)
    for r in rows:
        r["is_preferred"] = (r["model"] == "M3" and r["spec"] == preferred) or (preferred is None and r["model"] == "M2")
        r["preferred_spec"] = preferred or "M2 (no IV passed)"
    return rows, {"preferred": preferred, **{f"{s}_{k}": v for s, d in diags.items() for k, v in d.items() if k != "ar_ci"}}


# ----------------------------------------------------------------------------- pooled model
def pooled(designs: list[Design], spec: str | None, extra: list[str] | None = None) -> tuple[engine.Fit, list[str]]:
    """All focal PPGs stacked; FE store x PPG; PPG-specific own-price slopes; common controls and
    competitor-group terms; PPG-specific linear trends (a common trend gave positive base elasticities for
    imports, whose regular prices and volumes both trended up); same-family cross price with a common
    slope (0 where not used).
    Rivals are left out (their identity differs by PPG). spec None -> OLS (M2), else IV with the
    spec's instruments interacted with PPG dummies."""
    frames = []
    for d in designs:
        x = d.data.copy()
        x["fe"] = x["store"].astype(str) + "|" + d.ppg_id
        if "xp_same_family_log_price" not in d.cross:
            x["xp_same_family_log_price"] = 0.0
        frames.append(x)
    df = pd.concat(frames, ignore_index=True)
    cg = sorted({c for d in designs for c in d.cross if c.startswith("cg_")})
    ev = sorted({c for d in designs for c in d.controls if c.startswith("ev_")})
    common = ([c for c in designs[0].controls if not c.startswith("ev_")] + ev + cg + ["xp_same_family_log_price"]
              + (extra or []))
    df[ev] = df[ev].fillna(0.0)
    ppgs = [d.ppg_id for d in designs]
    endog_cols, z_cols, new = [], [], {}
    endog = ENDOG if spec is None else ENDOG_BY_SPEC[spec]
    for i, p in enumerate(ppgs):
        m = (df.ppg_id == p).to_numpy(float)
        for e in endog:
            new[f"{e}__{i}"] = df[e].to_numpy(float) * m
            endog_cols.append(f"{e}__{i}")
        if spec is not None:
            for z in INSTRUMENTS[spec]:
                new[f"{z}__{i}"] = df[z].to_numpy(float) * m
                z_cols.append(f"{z}__{i}")
        if spec is not None and len(endog) < len(ENDOG):       # spec b: price index exogenous, PPG-specific
            new[f"log_price_index__x{i}"] = df["log_price_index"].to_numpy(float) * m
        new[f"trend_100w__t{i}"] = df["trend_100w"].to_numpy(float) * m      # PPG-specific trend
    if spec is not None and len(endog) < len(ENDOG):
        common = [f"log_price_index__x{i}" for i in range(len(ppgs))] + common
    common = [c for c in common if c != "trend_100w"] + [f"trend_100w__t{i}" for i in range(len(ppgs))]
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    a = engine.demean(df, [Y, *endog_cols, *common, *z_cols], "fe")
    ne, nc = len(endog_cols), len(common)
    cl, cl2 = df.store.to_numpy(), df.week_id.to_numpy()
    if spec is None:
        fit = engine.ols(a[:, 0], a[:, 1:1 + ne + nc], endog_cols + common, cl, cl2)
    else:
        fit = engine.tsls(a[:, 0], a[:, 1:1 + ne], a[:, 1 + ne:1 + ne + nc], a[:, 1 + ne + nc:],
                          endog_cols, common, cl, cl2, diagnostics=False)
    return fit, ppgs
