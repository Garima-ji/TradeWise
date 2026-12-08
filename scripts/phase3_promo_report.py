"""Phase 3, step 2 report: flag vs price-drop confusion table (beer) and example price series.

Writes reports/phase3/promo_detection.md and reports/phase3/price_series_<n>.png.
Usage: python -I scripts/phase3_promo_report.py
"""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "processed" / "warehouse" / "tradewise.duckdb"
OUT = ROOT / "reports" / "phase3"
CREDIT = "Data: Dominick's Finer Foods, Kilts Center for Marketing, Chicago Booth"
COLORS = {"flag_and_price": "#c0392b", "flag_only": "#e67e22", "price_only": "#2980b9"}


def md_table(df) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)

    conf = con.sql("""
        select case when is_flagged_promo then 'flagged (B/C/S)' else 'not flagged' end as sale_flag,
               count(*) filter (where is_price_promo)     as price_drop_ge_5pct,
               count(*) filter (where not is_price_promo) as no_price_drop,
               count(*)                                   as total
        from int_price_promo
        where category = 'beer' and regular_price is not null
        group by 1 order by 1""").df()
    n = conf["total"].sum()
    agree = (conf.loc[conf.sale_flag == "flagged (B/C/S)", "price_drop_ge_5pct"].sum()
             + conf.loc[conf.sale_flag == "not flagged", "no_price_drop"].sum()) / n
    types = con.sql("""
        select promo_type, count(*) n, round(100.0 * count(*) / sum(count(*)) over (), 1) pct,
               round(median(discount_depth), 3) median_depth
        from int_price_promo where category = 'beer' group by 1 order by n desc""").df()
    no_ref = con.execute("""select count(*) filter (where regular_price is null) a, count(*) b
                        from int_price_promo where category = 'beer'""").fetchall()[0]

    # 6 examples: top UPC of each of the top 6 brands, in the store where it is observed most.
    ex = con.sql("""
        with b as (select p.brand, sum(f.revenue) rev from fact_sales_weekly f join dim_product p using(upc)
                   where f.category = 'beer' and p.brand is not null group by 1 order by rev desc limit 6),
        u as (select p.brand, f.upc, any_value(p.descrip) descrip, any_value(p.size_raw) size, sum(f.revenue) rev,
                     row_number() over (partition by p.brand order by sum(f.revenue) desc) rn
              from fact_sales_weekly f join dim_product p using(upc) join b using(brand)
              where f.category = 'beer' group by 1, 2),
        s as (select u.brand, u.upc, u.descrip, u.size, pp.store, count(*) n,
                     row_number() over (partition by u.upc order by count(*) desc, pp.store) rn
              from u join int_price_promo pp using(upc) where u.rn = 1 group by u.brand, u.upc, u.descrip, u.size, pp.store)
        select brand, upc, descrip, size, store from s where rn = 1 order by brand""").df()

    for i, r in enumerate(ex.itertuples(index=False), 1):
        df = con.sql(f"""select pp.week_id, d.start_date, pp.unit_price, pp.regular_price, pp.promo_type
                         from int_price_promo pp join dim_date d using(week_id)
                         where pp.store = {r.store} and pp.upc = {r.upc} order by pp.week_id""").df()
        fig, ax = plt.subplots(figsize=(11, 3.6))
        ax.plot(df.start_date, df.unit_price, color="#555", lw=1, marker=".", ms=3, label="shelf unit price")
        ax.step(df.start_date, df.regular_price, where="post", color="black", lw=1.6, label="regular price (8-wk, backward)")
        for t, c in COLORS.items():
            s = df[df.promo_type == t]
            ax.scatter(s.start_date, s.unit_price, color=c, s=22, zorder=3, label=t.replace("_", " "))
        ax.set_title(f"{r.brand} - {r.descrip.strip()} {r.size.strip()} (UPC {r.upc}), store {r.store}", loc="left", fontsize=11)
        ax.set_ylabel("$ per item")
        ax.legend(fontsize=8, ncol=5, loc="lower left", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.99, 0.01, CREDIT, ha="right", fontsize=7, color="#777")
        fig.tight_layout()
        fig.savefig(OUT / f"price_series_{i}.png", dpi=120)
        plt.close(fig)

    md = [
        "# Promo detection (beer)", "", CREDIT + ".", "",
        "Regular price = max unflagged shelf unit price over the prior 8 observed weeks (backward-looking), "
        "raised to the current price if higher. Price promo = discount depth >= 5%. Model: `int_price_promo`.", "",
        f"Rows without a regular price (no unflagged week in the window, mostly series starts): "
        f"{no_ref[0]:,} of {no_ref[1]:,} ({no_ref[0] / no_ref[1]:.1%}); they are excluded from the table below.", "",
        "## Sale flag vs price drop", "", md_table(conf), "",
        f"Agreement (flag and price drop say the same): {agree:.1%}.", "",
        "## Promo type (all observed beer rows)", "", md_table(types), "",
        "## Example price series", "",
    ]
    md += [f"![{r.brand}](price_series_{i}.png)" for i, r in enumerate(ex.itertuples(index=False), 1)]
    (OUT / "promo_detection.md").write_text("\n".join(md), encoding="utf-8")
    print(conf.to_string(index=False))
    print(f"agreement {agree:.3f}")
    print(ex.to_string(index=False))


if __name__ == "__main__":
    main()
