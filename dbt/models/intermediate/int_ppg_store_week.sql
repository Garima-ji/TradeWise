-- Beer modelling-set PPGs aggregated to store x PPG x week, from observed (priced) UPC rows.
-- Volume unit: 12-oz equivalents, eq_units = units x total_oz / 12.
-- Competitor features use every modelling-set PPG observed in the same store-week.
with upc_rows as (
    select
        pp.store,
        pp.week_id,
        p.ppg_id,
        pp.upc,
        pp.units * p.total_oz / 12.0                          as eq_units,
        pp.revenue,
        pp.gross_margin_pct,
        pp.regular_price / (p.total_oz / 12.0)                as regular_price_per_eq,
        pp.discount_depth,
        pp.is_promo,
        pp.promo_type
    from {{ ref('int_price_promo') }} pp
    join {{ ref('dim_product') }} p using (upc)
    join {{ ref('ppg_modelling_set') }} m using (ppg_id)
    where pp.category = 'beer'
),

ppg_week as (
    select
        store,
        ppg_id,
        week_id,
        count(*)                                                        as n_upcs,
        sum(eq_units)                                                   as eq_volume,
        sum(revenue)                                                    as revenue,
        sum(revenue) / sum(eq_units)                                    as avg_price_per_eq,
        sum(regular_price_per_eq * eq_units) / sum(eq_units) filter (where regular_price_per_eq is not null)
                                                                        as regular_price_per_eq,
        sum(discount_depth * eq_units) / sum(eq_units) filter (where discount_depth is not null)
                                                                        as discount_depth,
        sum(eq_units) filter (where discount_depth is not null)        as eq_volume_with_depth,
        bool_or(is_promo)                                               as is_promo,
        avg(is_promo::int)                                              as share_of_upcs_on_promo,
        count(*) filter (where promo_type = 'flag_and_price')           as n_upcs_flag_and_price,
        count(*) filter (where promo_type = 'flag_only')                as n_upcs_flag_only,
        count(*) filter (where promo_type = 'price_only')               as n_upcs_price_only,
        count(*) filter (where promo_type = 'none')                     as n_upcs_no_promo,
        sum(gross_margin_pct * revenue) / nullif(sum(revenue), 0)       as gross_margin_pct
    from upc_rows
    group by store, ppg_id, week_id
),

competitors as (
    select
        *,
        count(*) over sw - 1                                            as n_other_ppgs_observed,
        sum(is_promo::int) over sw - is_promo::int                     as n_other_ppgs_on_promo,
        (sum(coalesce(discount_depth * eq_volume_with_depth, 0)) over sw
           - coalesce(discount_depth * eq_volume_with_depth, 0))
          / nullif(sum(coalesce(eq_volume_with_depth, 0)) over sw - coalesce(eq_volume_with_depth, 0), 0)
                                                                        as competitor_discount_depth
    from ppg_week
    window sw as (partition by store, week_id)
)

select
    c.*,
    t.customer_count                                                    as store_customer_count,
    t.days_reported                                                     as store_traffic_days,
    d.special_event,
    d.is_special_event_week,
    d.year,
    d.month
from competitors c
join {{ ref('dim_date') }} d using (week_id)
left join {{ ref('fact_store_traffic_weekly') }} t using (store, week_id)
