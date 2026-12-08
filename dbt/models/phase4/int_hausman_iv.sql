-- Hausman-type instruments for focal PPGs: mean log prices of the SAME PPG in the SAME week
--   *_other_zone  : over stores in other price zones (own zone excluded; null if own zone unknown)
--   *_other_store : over all other stores (own store excluded)
-- Only stores with a known zone count towards the other-zone means.
with x as (
    select w.store, w.ppg_id, w.week_id, s.zone, w.log_regular_price, w.log_avg_price
    from {{ ref('int_ppg_price_week') }} w
    join {{ ref('ppg_modelling_set') }} m using (ppg_id)
    left join {{ ref('dim_store') }} s using (store)
),
tot as (
    select ppg_id, week_id,
           sum(log_regular_price) as s_reg, count(log_regular_price) as n_reg,
           sum(log_avg_price) as s_avg, count(log_avg_price) as n_avg,
           sum(log_regular_price) filter (where zone is not null) as sz_reg,
           count(log_regular_price) filter (where zone is not null) as nz_reg,
           sum(log_avg_price) filter (where zone is not null) as sz_avg,
           count(log_avg_price) filter (where zone is not null) as nz_avg
    from x group by 1, 2
),
zon as (
    select ppg_id, week_id, zone,
           sum(log_regular_price) as s_reg, count(log_regular_price) as n_reg,
           sum(log_avg_price) as s_avg, count(log_avg_price) as n_avg
    from x where zone is not null group by 1, 2, 3
)
select
    x.store, x.ppg_id, x.week_id, x.zone,
    (t.sz_reg - z.s_reg) / nullif(t.nz_reg - z.n_reg, 0)               as hz_log_regular_price_other_zone,
    (t.sz_avg - z.s_avg) / nullif(t.nz_avg - z.n_avg, 0)               as hz_log_avg_price_other_zone,
    t.nz_avg - z.n_avg                                                  as hz_n_stores_other_zone,
    (t.s_reg - coalesce(x.log_regular_price, 0)) / nullif(t.n_reg - (x.log_regular_price is not null)::int, 0)
                                                                        as hz_log_regular_price_other_store,
    (t.s_avg - x.log_avg_price) / nullif(t.n_avg - 1, 0)                as hz_log_avg_price_other_store
from x
join tot t using (ppg_id, week_id)
left join zon z on z.ppg_id = x.ppg_id and z.week_id = x.week_id and z.zone = x.zone
