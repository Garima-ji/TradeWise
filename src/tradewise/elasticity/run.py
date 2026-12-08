"""Phase 4 driver: estimate all focal PPGs + pooled model, validate, write outputs and charts.

    .venv\\Scripts\\python.exe -m tradewise.elasticity.run [--db PATH] [--ppgs N]

Outputs: data/processed/elasticities.parquet, reports/phase4/*.csv, reports/phase4/*.png
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import data as D
from . import models as M
from . import validation as V

ROOT = D.ROOT
OUT_PARQUET = ROOT / "data" / "processed" / "elasticities.parquet"
REPORT = ROOT / "reports" / "phase4"
POOLED_IV_SPEC = "a"     # pooled IV: Hausman instruments (just-identified; c is rejected by J for several PPGs)
CREDIT = ("Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, "
          "University of Chicago Booth School of Business")

# reference palette (dataviz skill, references/palette.md), light mode
C_SERIES = ["#257de0", "#f47230", "#00b894"]
C_TEXT, C_TEXT2, C_GRID = "#191919", "#666666", "#e5e5e5"


# ----------------------------------------------------------------------------- estimation
def estimate(df: pd.DataFrame, ev: list[str], cg: list[str], ppgs: list[str]):
    designs, rows, diags = [], [], []
    for p in ppgs:
        d = D.design_for(df, p, ev, cg)
        ok, why = D.estimable(d)
        if not ok:
            diags.append(dict(ppg_id=p, n=len(d.data), n_dropped=d.n_dropped, n_stores=d.data.store.nunique(),
                              preferred=None, not_estimated=why))
            continue
        designs.append(d)
        r, dg = M.estimate_ppg(d)
        rows += r
        diags.append(dict(ppg_id=p, n=len(d.data), n_dropped=d.n_dropped, n_stores=d.data.store.nunique(),
                          cross_terms=", ".join(d.cross), not_estimated="", **dg))
    coefs = pd.DataFrame(rows)
    coefs["scope"] = "per_ppg"
    return designs, coefs, pd.DataFrame(diags)


def pooled_rows(designs: list[D.Design]) -> pd.DataFrame:
    out = []
    for model, spec in (("M2", "-"), ("M3", POOLED_IV_SPEC)):
        fit, ppgs = M.pooled(designs, None if model == "M2" else spec)
        t = fit.table()
        m = t.term.str.extract(r"^(.*)__([xt]?)(\d+)$")
        own = m[0].notna()
        t["ppg_id"] = np.where(own, [ppgs[int(i)] if isinstance(i, str) else None for i in m[2]], "ALL (common)")
        t["term"] = np.where(own, m[0], t.term)
        t["model"], t["spec"], t["n"], t["n_clusters"] = model, spec, fit.n, fit.n_clusters
        t["scope"] = "pooled"
        out.append(t)
    return pd.concat(out, ignore_index=True)


def competitor_group_table(db: Path) -> pd.DataFrame:
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.sql("""
            with rev as (select ppg_id, sum(revenue) as revenue from int_ppg_price_week group by 1),
                 tot as (select sum(revenue) as t from rev)
            select c.competitor_group, count(*) as n_ppgs, round(sum(r.revenue)) as revenue,
                   round(100 * sum(r.revenue) / any_value(tot.t), 1) as pct_beer_revenue
            from int_competitor_ppg c join rev r using (ppg_id) cross join tot
            group by 1 order by revenue desc""").df()
    finally:
        con.close()


# ----------------------------------------------------------------------------- headline tables
def own_table(coefs: pd.DataFrame, diags: pd.DataFrame) -> pd.DataFrame:
    """Per PPG: M1, M2 and preferred-M3 own elasticities (base, promo) with CIs and weak-ID F."""
    c = coefs[coefs.scope == "per_ppg"]
    rows = []
    for p, g in c.groupby("ppg_id", sort=False):
        pref = diags.set_index("ppg_id").at[p, "preferred"]
        r = {"ppg_id": p, "preferred": pref if isinstance(pref, str) else "M2 (no IV passed)"}
        m1 = g[(g.model == "M1") & (g.term == D.PRICE_M1)].iloc[0]
        r.update(m1_coef=m1.coef, m1_lo=m1.ci_lo, m1_hi=m1.ci_hi)
        for lab, term in (("base", "log_regular_price"), ("promo", "log_price_index")):
            m2 = g[(g.model == "M2") & (g.term == term)].iloc[0]
            r.update({f"m2_{lab}": m2.coef, f"m2_{lab}_lo": m2.ci_lo, f"m2_{lab}_hi": m2.ci_hi})
            pr = g[g.is_preferred & (g.term == term)].iloc[0]
            r.update({f"pref_{lab}": pr.coef, f"pref_{lab}_lo": pr.ci_lo, f"pref_{lab}_hi": pr.ci_hi,
                      f"pref_{lab}_ar_lo": pr.get("ar_lo", np.nan), f"pref_{lab}_ar_hi": pr.get("ar_hi", np.nan)})
        pr = g[g.is_preferred].iloc[0]
        r["weak_F"] = pr.get("weak_F", np.nan)
        r["J_p"] = pr.get("J_p", np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def naive_bias(own: pd.DataFrame) -> dict:
    """M1 (one price) vs preferred: compared with the preferred promo and base elasticities."""
    iv = own[~own.preferred.str.startswith("M2")]
    return {
        "n_ppgs_iv": len(iv),
        "mean_m1": own.m1_coef.mean(),
        "mean_pref_promo": own.pref_promo.mean(), "mean_pref_base": own.pref_base.mean(),
        "mean_m1_minus_pref_promo": (own.m1_coef - own.pref_promo).mean(),
        "mean_m1_minus_pref_base": (own.m1_coef - own.pref_base).mean(),
        "median_m1_minus_pref_base": (own.m1_coef - own.pref_base).median(),
        "mean_m2_minus_pref_base": (own.m2_base - own.pref_base).mean(),
        "mean_m2_minus_pref_promo": (own.m2_promo - own.pref_promo).mean(),
    }


# ----------------------------------------------------------------------------- charts
def _style(ax):
    ax.grid(axis="x", color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(C_TEXT2)
    ax.tick_params(colors=C_TEXT2, labelcolor=C_TEXT, length=0)


def chart_forest(own: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    o = own.sort_values("pref_promo", ascending=False).reset_index(drop=True)
    y = np.arange(len(o))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.34 * len(o) + 2.2), sharey=True)
    series = [("M1 naive (one price)", "m1_coef", "m1_lo", "m1_hi"),
              ("M2 OLS + controls", "m2_{}", "m2_{}_lo", "m2_{}_hi"),
              ("Preferred (IV, or M2 if none passed)", "pref_{}", "pref_{}_lo", "pref_{}_hi")]
    for ax, lab in zip(axes, ("base", "promo")):
        for i, (name, c, lo, hi) in enumerate(series):
            cc, ll, hh = c.format(lab), lo.format(lab), hi.format(lab)
            off = (i - 1) * 0.24
            ax.errorbar(o[cc], y + off, xerr=[o[cc] - o[ll], o[hh] - o[cc]], fmt="o", ms=4.5, lw=1.4,
                        color=C_SERIES[i], ecolor=C_SERIES[i], capsize=0, label=name,
                        markeredgecolor="white", markeredgewidth=0.8)
        ax.axvline(0, color=C_TEXT2, lw=0.8)
        _style(ax)
        ttl = {"base": "Base (regular-price) elasticity", "promo": "Promo (price-index) elasticity"}[lab]
        ax.set_title(ttl, loc="left", color=C_TEXT, fontsize=11)
        ax.set_xlabel("elasticity (95% CI, clustered by store)", color=C_TEXT2)
    axes[0].set_yticks(y, [f"{p}{'' if not s.startswith('M2') else '  †'}" for p, s in zip(o.ppg_id, o.preferred)],
                       fontsize=8.5)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle("Own-price elasticities by focal PPG: naive vs M2 vs preferred IV", x=0.01, ha="left",
                 color=C_TEXT, fontsize=13)
    fig.text(0.01, 0.005, "M1 has one price, shown in both panels for reference.  † no IV spec passed (M2 shown "
             "as preferred).  " + CREDIT, fontsize=7.5, color=C_TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cross_matrix(coefs: pd.DataFrame, designs: list[D.Design]) -> pd.DataFrame:
    """Preferred-model cross-price elasticities among focal PPGs: rows = own PPG (whose volume),
    columns = the PPG whose price moves. Same-family terms are an average over siblings: the coefficient
    is the elasticity to a common move of all sibling prices, shown on each sibling cell."""
    ppgs = [d.ppg_id for d in designs]
    mat = pd.DataFrame(np.nan, index=ppgs, columns=ppgs)
    kind = pd.DataFrame("", index=ppgs, columns=ppgs)
    pref = coefs[(coefs.scope == "per_ppg") & coefs.is_preferred]
    for d in designs:
        t = pref[pref.ppg_id == d.ppg_id].set_index("term")
        for k in (1, 2, 3):
            term = f"xp_rival_{k}_log_price"
            if term in t.index:
                rv = d.data[f"rival_{k}_ppg_id"].dropna().unique()
                if len(rv) and rv[0] in mat.columns:
                    mat.at[d.ppg_id, rv[0]] = t.at[term, "coef"]
                    kind.at[d.ppg_id, rv[0]] = "R"
        if D.FAMILY in t.index:
            fam = d.data.brand_family.iloc[0]
            sibs = [x.ppg_id for x in designs if x.ppg_id != d.ppg_id and x.data.brand_family.iloc[0] == fam]
            for s in sibs:
                mat.at[d.ppg_id, s] = t.at[D.FAMILY, "coef"]
                kind.at[d.ppg_id, s] = "F"
    return mat, kind


def chart_heatmap(mat: pd.DataFrame, kind: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])   # red - gray - blue
    cmap.set_bad("white")
    v = np.nanmax(np.abs(mat.to_numpy())) if np.isfinite(mat.to_numpy()).any() else 1
    v = min(v, 3.0)
    fig, ax = plt.subplots(figsize=(12, 10.5))
    im = ax.imshow(np.ma.masked_invalid(mat.to_numpy(float)), cmap=cmap, norm=TwoSlopeNorm(0, -v, v))
    n = len(mat)
    for i in range(n):
        for j in range(n):
            if kind.iat[i, j]:
                val = mat.iat[i, j]
                ax.text(j, i, f"{val:.1f}\n{kind.iat[i, j]}", ha="center", va="center", fontsize=5.5, color=C_TEXT)
            elif i == j:
                ax.text(j, i, "·", ha="center", va="center", color=C_TEXT2)
    ax.set_xticks(range(n), mat.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(n), mat.index, fontsize=7)
    ax.set_xticks(np.arange(-.5, n), minor=True)
    ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color=C_GRID, lw=0.5)
    ax.tick_params(which="both", length=0, colors=C_TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("price of this PPG (log average price)", color=C_TEXT2)
    ax.set_ylabel("volume of this PPG", color=C_TEXT2)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("cross-price elasticity (preferred model); blue = substitutes", color=C_TEXT2)
    cb.outline.set_visible(False)
    ax.set_title("Cross-price elasticities among focal PPGs (preferred model)", loc="left", color=C_TEXT, fontsize=13)
    fig.text(0.01, 0.005, "R = top-3 co-occurring cross-family rival; F = same-family term (elasticity to a joint move "
             "of all sibling prices, repeated on each sibling).  Blank = restricted to 0 by design (the PPG's "
             "competitor-group indices carry the rest).  " + CREDIT, fontsize=7, color=C_TEXT2, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_scatter(own: pd.DataFrame, path: Path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.errorbar(own.pref_base, own.pref_promo, xerr=[own.pref_base - own.pref_base_lo, own.pref_base_hi - own.pref_base],
                yerr=[own.pref_promo - own.pref_promo_lo, own.pref_promo_hi - own.pref_promo], fmt="o", ms=7,
                color=C_SERIES[0], ecolor="#b6d5f8", lw=1, markeredgecolor="white", markeredgewidth=1)
    lo = min(own.pref_base_lo.min(), own.pref_promo_lo.min(), 0) - 0.5
    ax.plot([lo, 0.5], [lo, 0.5], color=C_TEXT2, lw=1, ls="--")
    ax.text(lo + 0.3, lo + 0.1, "promo = base", color=C_TEXT2, fontsize=8, rotation=38)
    ax.axhline(0, color=C_GRID, lw=0.8); ax.axvline(0, color=C_GRID, lw=0.8)
    # label the extremes only
    lab = pd.concat([own.nsmallest(3, "pref_promo"), own.nlargest(1, "pref_promo"),
                     own.nsmallest(1, "pref_base"), own.nlargest(2, "pref_base")]).drop_duplicates("ppg_id")
    # greedy label placement: above-right, else below-right, else above-left / below-left of the point,
    # whichever approximate text box (data units) does not overlap one already placed
    fig.canvas.draw()
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    bb = ax.get_window_extent()
    ux, uy = (x1 - x0) / bb.width, (y1 - y0) / bb.height            # data units per pixel
    char_w, txt_h = 4.6 * ux * fig.dpi / 100 * 1.5, 11 * uy * fig.dpi / 100 * 1.5
    placed = []
    for _, r in lab.sort_values("pref_promo", ascending=False).iterrows():
        w = len(r.ppg_id) * char_w
        for dx, dy, ha in ((6, 5, "left"), (6, -12, "left"), (-6, 5, "right"), (-6, -12, "right")):
            bx0 = r.pref_base + dx * ux * 1.5 - (w if ha == "right" else 0)
            by0 = r.pref_promo + dy * uy * 1.5
            box = (bx0, by0, bx0 + w, by0 + txt_h)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
        placed.append(box)
        ax.annotate(r.ppg_id, (r.pref_base, r.pref_promo), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color=C_TEXT, ha=ha)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=C_TEXT2, labelcolor=C_TEXT)
    ax.set_xlabel("base (regular-price) elasticity", color=C_TEXT2)
    ax.set_ylabel("promo (price-index) elasticity", color=C_TEXT2)
    ax.set_title("Base vs promo elasticity per focal PPG (preferred model, 95% CI)", loc="left", color=C_TEXT,
                 fontsize=12)
    fig.text(0.01, 0.005, "Below the dashed line: promo response stronger than base.\n" + CREDIT, fontsize=7,
             color=C_TEXT2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(db: Path = D.DB, n_ppgs: int | None = None, out_parquet: Path = OUT_PARQUET, report: Path = REPORT) -> dict:
    t0 = time.time()
    report.mkdir(parents=True, exist_ok=True)
    df, ev, cg = D.prepare(D.load_panel(db))
    ppgs = list(df.groupby("ppg_id").eq_volume.sum().sort_values(ascending=False).index)[:n_ppgs]
    designs, coefs, diags = estimate(df, ev, cg, ppgs)
    pool = pooled_rows(designs)
    allc = pd.concat([coefs, pool], ignore_index=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    allc.to_parquet(out_parquet, index=False)

    own = own_table(coefs, diags)
    bias = naive_bias(own)
    oot = pd.concat([V.out_of_time(d, diags.set_index("ppg_id").at[d.ppg_id, "preferred"])
                     for d in designs], ignore_index=True)
    wape = V.wape_summary(oot)
    plc_ppg, plc_pool = V.placebo(designs)
    sanity = V.sanity(coefs)
    groups = competitor_group_table(db)
    mat, kind = cross_matrix(coefs, designs)

    diags.to_csv(report / "iv_diagnostics.csv", index=False)
    own.to_csv(report / "own_elasticities.csv", index=False)
    oot.to_csv(report / "oot_wape_by_ppg.csv", index=False)
    wape.to_csv(report / "oot_wape.csv")
    plc_ppg.to_csv(report / "placebo_by_ppg.csv", index=False)
    plc_pool.to_csv(report / "placebo_pooled.csv", index=False)
    sanity.to_csv(report / "sanity_violations.csv", index=False)
    groups.to_csv(report / "competitor_groups.csv", index=False)
    mat.to_csv(report / "cross_elasticities.csv")
    pd.Series(bias).to_csv(report / "naive_bias.csv", header=["value"])
    chart_forest(own, report / "own_elasticities.png")
    chart_heatmap(mat, kind, report / "cross_elasticity_heatmap.png")
    chart_scatter(own, report / "base_vs_promo.png")
    return dict(coefs=allc, diags=diags, own=own, bias=bias, oot=oot, wape=wape,
                placebo_ppg=plc_ppg, placebo_pooled=plc_pool, sanity=sanity, groups=groups, cross=mat,
                seconds=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=D.DB)
    ap.add_argument("--ppgs", type=int, default=None, help="only the N largest focal PPGs (development)")
    a = ap.parse_args()
    res = main(a.db, a.ppgs)
    pd.set_option("display.width", 200)
    print(res["wape"].round(3))
    print(res["placebo_pooled"].round(4))
    print(f"{len(res['sanity'])} sanity flags; {res['seconds']:.0f}s")
