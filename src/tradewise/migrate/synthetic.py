"""Synthetic warehouse with the same tables and columns as the dbt marts, for testing the migration
without the (non-redistributable) Dominick's data.

Values are random but satisfy every error-severity data test in _marts.yml. On purpose it contains the
cases a CSV-based bulk load gets wrong: NULL vs empty string, commas, double quotes, newlines and
non-ASCII text, NaN and +/-0 doubles, 32-bit FLOAT columns (PostgreSQL real), very small and very large doubles, DECIMAL values, NULL booleans.
A few gross_margin_pct values are outside [-100, 100] so the warn-severity test fails on both sides.

  python -m tradewise.migrate.synthetic OUT.duckdb [--stores 90 --upcs 800 --weeks 300]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

MISSING_BEER_WEEKS = (219, 262, 263, 264, 265, 284, 285)


def build(path: Path, stores: int = 6, upcs: int = 40, weeks: int = 30, first_week: int = 215) -> dict:
    path = Path(path)
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    last_week = first_week + weeks - 1
    missing = ", ".join(map(str, MISSING_BEER_WEEKS))
    # u(x, salt): deterministic uniform [0, 1) from a hash
    con.execute("create macro u(x, salt) as (hash(x, salt) % 1000000) / 1000000.0")

    con.execute(f"""
        create table dim_date as
        select w as week_id,
               date '1989-09-14' + to_days(cast((w - 1) * 7 as integer)) as start_date,
               date '1989-09-14' + to_days(cast((w - 1) * 7 + 6 as integer)) as end_date,
               cast(year(date '1989-09-14' + to_days(cast((w - 1) * 7 as integer))) as bigint) as year,
               cast(quarter(date '1989-09-14' + to_days(cast((w - 1) * 7 as integer))) as bigint) as quarter,
               cast(month(date '1989-09-14' + to_days(cast((w - 1) * 7 as integer))) as bigint) as month,
               cast(weekofyear(date '1989-09-14' + to_days(cast((w - 1) * 7 as integer))) as bigint) as week_of_year,
               case when w % 13 = 0 then 'Christmas, "Eve" week'
                    when w % 17 = 0 then ''                       -- empty string, not NULL
                    when w % 11 = 0 then 'Fête nationale'
                    end as special_event,
               w % 13 = 0 or w % 11 = 0 as is_special_event_week,
               21 + w // 52 as source_page
        from range(1, {last_week + 1}) t(w)""")

    con.execute(f"""
        create table dim_store as
        select s as store,
               case s % 4 when 0 then 'Évanston' when 1 then 'Chicago, IL' when 2 then 'Oak "Park"' else null end as city,
               ['High', 'Medium', 'Low', 'CubFighter'][1 + s % 4] as price_tier,
               1 + s % 15 as zone,
               case when s % 5 = 0 then 'demographics' else 'manual' end as zone_source,
               lpad(cast(60000 + s as varchar), 5, '0') as zip,
               case when s % 7 = 0 then '12 Main St' || chr(10) || 'Suite 4' else cast(s as varchar) || ' Lake St' end as address,
               case when s % 9 = 0 then null else 'open' end as manual_status,
               case when s % 9 = 0 then null else 14 + s // 20 end as manual_page,
               s % 9 <> 0 as in_manual,
               s % 6 <> 0 as has_demographics,
               -- demographics are 32-bit FLOAT in the real warehouse (demo.dta); 7+ significant digits
               cast(case when s % 6 = 0 then null else 9.5 + u(s, 1) * 2 end as float) as income,
               cast(case when s % 6 = 0 then null else u(s, 2) * 0.3 + 1e-7 end as float) as age9,
               case when s % 4 = 0 then 'nan'::float else cast(2393108.79296875 + s * 1234.5678 as float) end as incsigma,
               case when s % 5 = 0 then 'nan'::double else u(s, 3) * 1e-12 end as density_tiny,
               case when s % 3 = 0 then -0.0 else 1e15 + s end as density_huge
        from range(2, {stores + 2}) t(s)""")

    con.execute(f"""
        create table dim_product as
        select 1000000000 + p as upc,
               case when p % 5 = 0 then 'soft drinks' else 'beer' end as category,
               case p % 6 when 0 then 'BUDWEISER 12 OZ' when 1 then 'MILLER LITE, 6PK' when 2 then 'O''DOULS N/A'
                          when 3 then 'BECK''S "DARK"' when 4 then 'Kölsch spécial' else 'OLD STYLE' end as descrip,
               case when p % 10 = 0 then null else cast(6 * (1 + p % 4) as varchar) || '/12O' end as size,
               ['Budweiser', 'Miller Lite', 'Old Style', 'Becks', 'Kolsch', 'Coors'][1 + p % 6] as brand,
               p % 10 <> 0 as is_brand_parsed,
               case when p % 10 = 0 then null else 6 * (1 + p % 4) end as pack_count,
               case when p % 10 = 0 then null else 12.0 end as unit_oz,
               p % 10 <> 0 as is_size_parsed,
               case when p % 10 = 0 then 'missing' else 'ok' end as size_parse_status,
               cast(round(u(p, 4) * 99, 4) as decimal(10, 4)) as list_price,
               case when p % 10 = 0 then null
                    else ['Budweiser', 'Miller Lite', 'Old Style', 'Becks', 'Kolsch', 'Coors'][1 + p % 6]
                         || ' | ' || cast(6 * (1 + p % 4) as varchar) || 'x12oz' end as ppg_id
        from range(1, {upcs + 1}) t(p)""")

    con.execute(f"""
        create table fact_sales_weekly as
        with g as (
            select s.store, p.upc, p.category, d.week_id, hash(s.store, p.upc, d.week_id) as h
            from dim_store s cross join dim_product p cross join dim_date d
            where d.week_id >= {first_week}
        ), v as (
            select *, cast(1 + h % 3 as integer) as qty,
                   case when h % 23 = 0 then 0.0 else round(0.99 + (h % 1000) / 100.0, 2) end as price,
                   cast(case when h % 23 = 0 then 0 else 1 + h % 400 end as integer) as move
            from g
        )
        select store, upc, week_id, category,
               move as units, qty, price as shelf_price,
               case when price > 0 then price / qty end as unit_price,
               price * move / qty as revenue,
               case when h % 997 = 0 then 140.0 else round(((h // 7) % 6000) / 100.0 - 20, 2) end as gross_margin_pct,
               price * move / qty * (((h // 7) % 6000) / 100.0 - 20) / 100 as gross_profit,
               case when h % 9 = 0 then 'B' when h % 31 = 0 then 'S' end as sale_code,
               h % 9 = 0 or h % 31 = 0 as is_flagged_promo,
               price > 0 as is_priced,
               move > 0 as has_sales
        from v""")

    con.execute(f"""
        create table fact_store_traffic_weekly as
        select s.store, d.week_id,
               cast(1 + hash(s.store, d.week_id) % 7 as bigint) as days_reported,
               cast(hash(s.store, d.week_id) % 7 as bigint) as days_with_customer_count,
               case when hash(s.store, d.week_id) % 7 = 0 then null else 1000 + hash(s.store, d.week_id) % 9000 end::double as customer_count,
               u(s.store * 1000 + d.week_id, 5) * 50000 as beer_sales_dollars,
               u(s.store * 1000 + d.week_id, 6) * 900000 as grocery_sales_dollars,
               cast(0 as bigint) as week_raw_mismatch_days
        from dim_store s cross join dim_date d where d.week_id >= {first_week}""")

    con.execute("""
        create table ppg_modelling_set as
        with r as (
            select ppg_id, sum(revenue) as revenue
            from fact_sales_weekly f join dim_product p using (upc)
            where p.category = 'beer' and p.ppg_id is not null group by ppg_id
        ), ranked as (
            select ppg_id, revenue, revenue / sum(revenue) over () as revenue_share,
                   sum(revenue) over (order by revenue desc, ppg_id rows unbounded preceding) / sum(revenue) over () as cum_share,
                   row_number() over (order by revenue desc, ppg_id) as revenue_rank
            from r
        )
        select * from ranked where revenue_rank <= 25""")

    con.execute(f"""
        create table panel_ppg_store_week as
        with b as (
            select s.store, m.ppg_id, d.week_id, hash(s.store, m.ppg_id, d.week_id) as h
            from dim_store s cross join ppg_modelling_set m cross join dim_date d
            where d.week_id >= {first_week} and d.week_id not in ({missing})
        )
        select store, ppg_id, week_id,
               (h % 5000) / 3.0 as volume_12oz,
               0.5 + (h % 100) / 100.0 as unit_price,
               0.6 + (h % 100) / 100.0 as regular_price,
               case when h % 4 = 0 then null else (h % 60) / 100.0 end as discount_depth,
               h % 3 = 0 as is_promo,
               case when h % 10 = 0 then null else h % 2 = 0 end as promo_last_week,
               case when h % 10 = 1 then null else h % 2 = 1 end as promo_next_week,
               case when h % 6 = 0 then null else cast(1 + h % 12 as integer) end as weeks_since_last_promo,
               0.8 + (h % 20) / 100.0 as series_coverage
        from b""")

    con.execute("""
        create table panel_ppg_store_week_v2 as
        select store, ppg_id, week_id,
               ln(1 + volume_12oz) as log_volume,
               ln(regular_price) as log_regular_price,
               case when discount_depth is null then null else ln(1 - discount_depth) end as log_price_index,
               case when week_id % 5 = 0 then null else ln(regular_price) - 0.3 end as log_unit_cost_lag4,
               case when week_id % 5 = 0 then null else week_id - 4 end as cost_lag_source_week,
               cast(regular_price * 0.7 as decimal(18, 6)) as implied_unit_cost
        from panel_ppg_store_week""")

    counts = {t: con.execute(f"select count(*) from {t}").fetchone()[0] for t in (
        "dim_date", "dim_store", "dim_product", "fact_sales_weekly", "fact_store_traffic_weekly",
        "ppg_modelling_set", "panel_ppg_store_week", "panel_ppg_store_week_v2")}
    con.execute("drop macro u")
    con.close()
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--stores", type=int, default=6)
    p.add_argument("--upcs", type=int, default=40)
    p.add_argument("--weeks", type=int, default=30)
    a = p.parse_args()
    for t, n in build(a.out, a.stores, a.upcs, a.weeks).items():
        print(f"{t:<28} {n:>12,}")


if __name__ == "__main__":
    main()
