"""Phase 6 charts (static PNG; reference palette from the dataviz skill, light mode)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e5e5e5"
CREDIT = ("Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, "
          "University of Chicago Booth School of Business")


def _clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(TEXT2); ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)


def _credit(fig, note=""):
    fig.text(0.01, 0.005, (note + "\n" if note else "") + CREDIT, fontsize=7, color=TEXT2, va="bottom")


def example_events(ev: pd.DataFrame) -> pd.DataFrame:
    """Three illustrative events: complete windows, price events. (1) largest gross lift of the top PPG;
    (2) largest dip share among the other top-6 PPGs; (3) largest gross lift among non-domestic families."""
    e = ev[ev.is_price_event & (ev.window_weeks_observed == ev.window_weeks_expected) & (ev.gross_lift > 0)]
    order = e.groupby("ppg_id").promo_revenue.sum().sort_values(ascending=False).index
    a = e[e.ppg_id == order[0]].nlargest(1, "gross_lift")
    rest = e[e.ppg_id.isin(order[1:6])].assign(dip_share=lambda x: (x.pre_dip + x.post_dip) / x.gross_lift)
    b = rest.nlargest(1, "dip_share")
    dom = {"Miller", "Old Style", "Budweiser", "Michelob"}
    c = e[~e.brand_family.isin(dom)].nlargest(1, "gross_lift")
    return pd.concat([a, b, c])


def waterfall(ev: pd.DataFrame, path: Path):
    ex = example_events(ev)
    fig, axes = plt.subplots(1, len(ex), figsize=(5.2 * len(ex), 5.4))
    for ax, (_, r) in zip(np.atleast_1d(axes), ex.iterrows()):
        net = r.net_lift
        steps = [("Base-\nline", r.baseline_volume, "total"), ("Gross\nlift", r.gross_lift, "step"),
                 ("Pre-\npromo\ndip", -r.pre_dip, "step"), ("Post-\npromo\ndip", -r.post_dip, "step"),
                 ("Cannib-\nalised\n(family)", -net * r.share_cannibalised, "step"),
                 ("From\ncompet-\nitors", -net * r.share_switch, "step"),
                 ("Category\nincre-\nmental", net * r.share_category, "final")]
        level, xs = 0.0, np.arange(len(steps))
        for x, (lab, v, kind) in zip(xs, steps):
            if kind == "total":
                ax.bar(x, v, color=GREY, width=0.7); level = v; top = v
            elif kind == "final":
                ax.bar(x, v, bottom=r.baseline_volume, color=AQUA, width=0.7); top = r.baseline_volume + v
            else:
                ax.bar(x, v, bottom=level, color=BLUE if v >= 0 else ORANGE, width=0.7)
                top = max(level, level + v); level += v
            ax.text(x, top, f"{v / 1e3:+,.0f}k" if kind != "total" else f"{v / 1e3:,.0f}k", ha="center",
                    va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(xs, [s[0] for s in steps], fontsize=7.5, rotation=0)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}k"))
        _clean(ax)
        ax.set_ylabel("eq units (12-oz equivalents), chain total", color=TEXT2, fontsize=8)
        ax.set_title(f"{r.ppg_id}\nweeks {r.start_week}-{r.end_week}, depth {r.depth:.0%}", loc="left", fontsize=9.5,
                     color=TEXT, pad=14)
    fig.suptitle("Where the promoted volume came from: three example events", x=0.01, ha="left", fontsize=13,
                 color=TEXT)
    _credit(fig, "Grey = model baseline; blue adds volume, orange removes it; aqua = volume new to the beer category. "
                 "Net lift is split with the event's source-of-volume shares.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150); plt.close(fig)


def loss_share(ev: pd.DataFrame, path: Path):
    from .events import COSTS, FUNDING
    e = ev[ev.is_price_event]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, (lab, pre) in zip(axes, (("PPG P&L only", "is_profitable_"), ("Category-adjusted", "is_profitable_cat_"))):
        x = np.arange(len(FUNDING))
        for i, (c, col) in enumerate(zip(COSTS, (BLUE, ORANGE))):
            vals = [1 - e[f"{pre}{c}_f{int(f * 100):03d}"].mean() for f in FUNDING]
            bars = ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=col,
                          label={"base": "base cost (smoothed regular-week)", "alt": "alt cost (reported AAC)"}[c])
            for b, v in zip(bars, vals):
                txt = f"{v:.1%}" if (v > 0.99 or v < 0.01) else f"{v:.0%}"
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, txt, ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(x, [f"brewer funds {f:.0%}\nof the discount" for f in FUNDING], fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _clean(ax)
        ax.set_title(lab, loc="left", fontsize=10.5, color=TEXT)
    axes[0].set_ylabel("share of promo events with negative incremental gross profit", color=TEXT2, fontsize=8.5)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"How many promotions lose money for the retailer? ({len(e):,} price events)", x=0.01, ha="left",
                 fontsize=13, color=TEXT)
    _credit(fig, "Category-adjusted also charges the margin of volume cannibalised from the own family or switched "
                 "from competitors (valued at this PPG's regular unit margin).")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150); plt.close(fig)


def roi_by_ppg(ev: pd.DataFrame, path: Path, sc: str = "base_f050"):
    e = ev[ev.is_price_event & ev[f"roi_{sc}"].notna()]
    g = e.groupby("ppg_id")[f"roi_{sc}"].describe(percentiles=[.25, .5, .75]).sort_values("50%")
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(g) + 1.8))
    y = np.arange(len(g))
    ax.hlines(y, g["25%"], g["75%"], color="#9dc8f7", lw=4)
    ax.plot(g["50%"], y, "o", color=BLUE, ms=6, markeredgecolor="white")
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(y, [f"{p}  (n={int(n)})" for p, n in zip(g.index, g["count"])], fontsize=8)
    _clean(ax, "x")
    ax.set_xlabel("ROI = incremental gross profit / retailer promo spend", color=TEXT2)
    ax.set_title("Promo ROI by PPG (base cost, brewer funds 50%)\ndot = median event, bar = middle 50% of events",
                 loc="left", fontsize=10.5, color=TEXT)
    _credit(fig, "ROI below 0: the retailer loses money on the promotion even after the brewer's share.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150); plt.close(fig)


def depth_curves(curves: pd.DataFrame, ev: pd.DataFrame, path: Path, n: int = 6):
    top = ev.groupby("ppg_id").promo_revenue.sum().sort_values(ascending=False).index[:n]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, p in zip(axes.flat, top):
        c = curves[curves.ppg_id == p].sort_values("depth")
        k = 1e3
        ax.fill_between(c.depth, c.incr_profit_p05 / k, c.incr_profit_p95 / k, color="#cce3fd", lw=0)
        ins = c[c.within_observed_range]
        out = c[c.depth >= ins.depth.max()]
        ax.plot(ins.depth, ins.incr_profit / k, color=BLUE, lw=2)
        ax.plot(out.depth, out.incr_profit / k, color=BLUE, lw=2, ls="--")
        ax.axvspan(c.observed_depth_p10.iloc[0], c.observed_depth_p90.iloc[0], color="#efefef", zorder=0)
        b = c[c.is_max_profit].iloc[0]
        bo = c[c.is_max_profit_observed_range].iloc[0]
        ax.plot(b.depth, b.incr_profit / k, "o", color=BLUE, ms=7, markeredgecolor="white")
        if b.incr_profit < 0:
            ax.annotate("every depth loses money", (b.depth, b.incr_profit / k), xytext=(8, -14),
                        textcoords="offset points", fontsize=8, color=TEXT)
        else:
            ax.annotate(f"max at {b.depth:.0%}", (b.depth, b.incr_profit / k), xytext=(6, 6),
                        textcoords="offset points", fontsize=8, color=TEXT)
            if bo.depth != b.depth:
                ax.plot(bo.depth, bo.incr_profit / k, "o", mfc="white", mec=BLUE, mew=1.5, ms=7)
                ax.annotate(f"best run: {bo.depth:.0%}", (bo.depth, bo.incr_profit / k), xytext=(-8, 8),
                            textcoords="offset points", fontsize=8, color=TEXT, ha="right")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        _clean(ax)
        ax.set_title(f"{p}  ({int(c.n_weeks.iloc[0])}-week event)", loc="left", fontsize=9.5, color=TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("incremental gross profit, $k", color=TEXT2)
    for ax in axes[1]:
        ax.set_xlabel("discount depth", color=TEXT2)
    fig.suptitle("Depth response: incremental gross profit per event (base cost, brewer funds 50%), 5-95% bootstrap",
                 x=0.01, ha="left", fontsize=12.5, color=TEXT)
    _credit(fig, "Grey band = depths this PPG actually ran (10th-90th percentile); dashed = beyond the deepest "
                 "observed event (extrapolation); hollow dot = best depth within the range actually run.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150); plt.close(fig)


def make_all(res: dict, report: Path):
    report.mkdir(parents=True, exist_ok=True)
    waterfall(res["events"], report / "waterfall_examples.png")
    loss_share(res["events"], report / "share_events_losing_money.png")
    roi_by_ppg(res["events"], report / "roi_by_ppg.png")
    depth_curves(res["curves"], res["events"], report / "depth_curves_top6.png")
