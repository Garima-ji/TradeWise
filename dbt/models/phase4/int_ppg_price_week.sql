-- All beer PPGs (focal and non-focal), store x PPG x week, observed rows only. Price features in logs per
-- 12-oz equivalent, volume-weighted over the PPG's UPCs:
--   log_avg_price      = log(revenue / eq_volume)
--   log_regular_price  = sum(eq * log(regular_price per eq)) / sum(eq)     (UPCs with a regular price)
--   log_price_index    = sum(eq * log(unit_price / regular_price)) / sum(eq)  (<= 0: promo depth in logs)
--   log_unit_cost      = log(sum(eq * cost per eq) / sum(eq)), cost = unit_price x (1 - margin/100)
with u as (
    select
        pp.store, pp.week_id, p.ppg_id,
        pp.units * p.total_oz / 12.0                                   as eq,
        pp.revenue,
        ln(pp.regular_price / (p.total_oz / 12.0))                     as log_reg,
        ln(pp.unit_price / pp.regular_price)                           as log_pi,
        pp.unit_price * (1 - pp.gross_margin_pct / 100) / (p.total_oz / 12.0) as cost_eq,
        pp.is_promo
    from {{ ref('int_price_promo') }} pp
    join {{ ref('dim_product') }} p using (upc)
    where pp.category = 'beer' and p.ppg_id is not null
)
select
    store, ppg_id, week_id,
    sum(eq)                                                            as eq_volume,
    sum(revenue)                                                       as revenue,
    ln(sum(revenue) / sum(eq))                                         as log_avg_price,
    sum(eq * log_reg) / sum(eq) filter (where log_reg is not null)     as log_regular_price,
    sum(eq * log_pi)  / sum(eq) filter (where log_pi is not null)      as log_price_index,
    sum(eq) filter (where log_pi is not null)                          as eq_volume_with_ref,
    ln(sum(eq * cost_eq) filter (where cost_eq > 0) / sum(eq) filter (where cost_eq > 0)) as log_unit_cost,
    bool_or(is_promo)                                                  as is_promo
from u
group by store, ppg_id, week_id
