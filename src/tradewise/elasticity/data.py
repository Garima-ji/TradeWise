"""Load panel_ppg_store_week_v2 and build per-PPG design sets for Phase 4."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "data" / "processed" / "warehouse" / "tradewise.duckdb"

Y = "log_eq_volume"
PRICE_M1 = "log_avg_price"
ENDOG = ["log_regular_price", "log_price_index"]
FOURIER = [f"fourier_{f}_{k}" for k in (1, 2, 3) for f in ("sin", "cos")]
BASE_CONTROLS = ["log_store_traffic", "trend_100w", *FOURIER, "promo_last_week_f", "promo_next_week_f"]
RIVALS = ["xp_rival_1_log_price", "xp_rival_2_log_price", "xp_rival_3_log_price"]
FAMILY = "xp_same_family_log_price"
INSTRUMENTS = {
    "a": ["hz_log_regular_price_other_zone", "hz_log_avg_price_other_zone"],
    "b": ["log_unit_cost_lag4"],
    "c": ["hz_log_regular_price_other_zone", "hz_log_avg_price_other_zone", "log_unit_cost_lag4"],
}
# Endogenous regressors per instrument set: (b) has one instrument, so only the regular price is
# instrumented and the price index is treated as exogenous.
ENDOG_BY_SPEC = {"a": ENDOG, "b": ["log_regular_price"], "c": ENDOG}
PLACEBO = "log_price_index_lead1"
MIN_FAMILY_COVERAGE = 0.7   # use the same-family cross price only if observed in >= 70% of a PPG's rows
# A PPG is estimated only with >= 20 stores (= clusters; fewer makes cluster-robust inference unreliable)
# and >= 52 distinct weeks in its common estimation sample.
MIN_STORES, MIN_WEEKS = 20, 52


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def load_panel(db: Path = DB) -> pd.DataFrame:
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.sql("select * from panel_ppg_store_week_v2").df()
    finally:
        con.close()


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Add derived columns. Returns (df, event dummy columns, competitor-group columns)."""
    df = df.copy()
    df["trend_100w"] = df["trend"] / 100.0
    for c in ("promo_last_week", "promo_next_week"):
        df[c + "_f"] = df[c].astype("float")                      # null stays NaN (gap) -> row dropped
    events = sorted(df["special_event"].dropna().unique())
    ev_cols = []
    for e in events:
        col = "ev_" + slug(e)
        df[col] = (df["special_event"] == e).astype(float)
        ev_cols.append(col)
    cg_cols = [c for c in df.columns if c.startswith("cg_") and c.endswith("_log_price_index")]
    cg_cols = [c for c in cg_cols if df[c].notna().any()]          # drop groups with no PPGs
    # A competitor group with no sales in a store-week has no price index: treat as "no discount" (0).
    df[cg_cols] = df[cg_cols].fillna(0.0)
    return df, ev_cols, cg_cols


@dataclass
class Design:
    ppg_id: str
    data: pd.DataFrame          # common estimation sample (all models/specs use the same rows)
    controls: list[str]
    cross: list[str]
    n_dropped: int

    @property
    def exog_m2(self) -> list[str]:
        return self.controls + self.cross


def design_for(df: pd.DataFrame, ppg_id: str, ev_cols: list[str], cg_cols: list[str]) -> Design:
    d = df[df.ppg_id == ppg_id]
    cross = []
    if d[FAMILY].notna().mean() >= MIN_FAMILY_COVERAGE:
        cross.append(FAMILY)
    cross += [c for c in RIVALS if d[c].notna().mean() > 0.5] + cg_cols
    controls = BASE_CONTROLS + [c for c in ev_cols if d[c].sum() > 0]
    instr = sorted(set(sum(INSTRUMENTS.values(), [])))
    need = [Y, PRICE_M1, *ENDOG, *controls, *cross, *instr]
    s = d.dropna(subset=need)
    s = s[s.groupby("store")["week_id"].transform("size") >= 2]   # FE singletons carry no information
    # drop regressors without within-store variation in this sample (e.g. a group always 0)
    keep = [c for c in cross + controls if s.groupby("store")[c].transform(lambda v: v - v.mean()).abs().max() > 1e-12]
    return Design(ppg_id, s.reset_index(drop=True), [c for c in controls if c in keep],
                  [c for c in cross if c in keep], len(d) - len(s))


def estimable(design: Design) -> tuple[bool, str]:
    n_st, n_wk = design.data.store.nunique(), design.data.week_id.nunique()
    if n_st < MIN_STORES or n_wk < MIN_WEEKS:
        return False, f"insufficient data: {n_st} stores, {n_wk} weeks (min {MIN_STORES}, {MIN_WEEKS})"
    return True, ""
