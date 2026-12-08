-- Phase 4 modelling panel: panel_ppg_store_week (focal PPGs, coverage-filtered, observed weeks only)
-- plus prices in logs, implied cost and its exact 4-week lag, Hausman instruments, cross-price
-- regressors, controls. Lags/leads never cross a missing week (exact-week joins).
{% set groups = var('competitor_groups') %}
with fam as (
    select w.store, w.week_id, m.brand_family, w.ppg_id, w.log_avg_price
    from {{ ref('int_ppg_price_week') }} w join {{ ref('ppg_modelling_set') }} m using (ppg_id)
),
fam_tot as (
    select store, week_id, brand_family, sum(log_avg_price) as s, count(*) as n
    from fam group by 1, 2, 3
),
rivals as (
    select ppg_id,
           max(rival_ppg_id) filter (where rival_rank = 1) as rival_1_ppg_id,
           max(rival_ppg_id) filter (where rival_rank = 2) as rival_2_ppg_id,
           max(rival_ppg_id) filter (where rival_rank = 3) as rival_3_ppg_id
    from {{ ref('int_focal_rivals') }} group by 1
),
grp as (
    select store, week_id
    {%- for name, col in groups.items() %},
           max(group_log_price_index) filter (where competitor_group = '{{ name }}') as {{ col }}_log_price_index
    {%- endfor %}
    from {{ ref('int_group_price_week') }} group by 1, 2
)
select
    p.store, p.ppg_id, p.week_id,
    m.brand_family,
    -- outcome and own prices
    p.eq_volume,
    ln(p.eq_volume)                                         as log_eq_volume,
    w.log_avg_price,
    w.log_regular_price,
    w.log_price_index,
    p.is_promo, p.discount_depth,
    -- cost
    exp(w.log_unit_cost)                                    as unit_cost_per_eq,
    w.log_unit_cost,
    l.log_unit_cost_lag4,
    l.cost_lag_source_week,
    -- Hausman instruments
    h.zone,
    h.hz_log_regular_price_other_zone,
    h.hz_log_avg_price_other_zone,
    h.hz_n_stores_other_zone,
    h.hz_log_regular_price_other_store,
    h.hz_log_avg_price_other_store,
    -- cross prices: (i) same-family other focal PPGs (mean log avg price)
    (ft.s - w.log_avg_price) / nullif(ft.n - 1, 0)          as xp_same_family_log_price,
    ft.n - 1                                                as xp_same_family_n,
    -- (ii) top-3 cross-family focal rivals
    r.rival_1_ppg_id, r1.log_avg_price                      as xp_rival_1_log_price,
    r.rival_2_ppg_id, r2.log_avg_price                      as xp_rival_2_log_price,
    r.rival_3_ppg_id, r3.log_avg_price                      as xp_rival_3_log_price,
    -- (iii) competitor-group price indices
    {%- for name, col in groups.items() %}
    g.{{ col }}_log_price_index,
    {%- endfor %}
    -- controls
    case when p.store_customer_count > 0 and p.store_traffic_days > 0
         then ln(p.store_customer_count / p.store_traffic_days) end as log_store_traffic,
    p.special_event,
    p.is_special_event_week,
    d.week_of_year,
    {%- for k in [1, 2, 3] %}
    sin(2 * pi() * {{ k }} * d.week_of_year / 52.0)        as fourier_sin_{{ k }},
    cos(2 * pi() * {{ k }} * d.week_of_year / 52.0)        as fourier_cos_{{ k }},
    {%- endfor %}
    p.week_id                                               as trend,
    p.year,
    p.promo_last_week,
    p.promo_next_week,
    -- placebo only (future data): next week's own price index
    l.log_price_index_lead1,
    l.lead_source_week
from {{ ref('panel_ppg_store_week') }} p
join {{ ref('ppg_modelling_set') }} m using (ppg_id)
join {{ ref('int_ppg_price_week') }} w using (store, ppg_id, week_id)
join {{ ref('dim_date') }} d using (week_id)
left join {{ ref('int_hausman_iv') }} h using (store, ppg_id, week_id)
left join {{ ref('int_ppg_lag_features') }} l using (store, ppg_id, week_id)
left join fam_tot ft on ft.store = p.store and ft.week_id = p.week_id and ft.brand_family = m.brand_family
left join rivals r on r.ppg_id = p.ppg_id
left join {{ ref('int_ppg_price_week') }} r1 on r1.store = p.store and r1.week_id = p.week_id and r1.ppg_id = r.rival_1_ppg_id
left join {{ ref('int_ppg_price_week') }} r2 on r2.store = p.store and r2.week_id = p.week_id and r2.ppg_id = r.rival_2_ppg_id
left join {{ ref('int_ppg_price_week') }} r3 on r3.store = p.store and r3.week_id = p.week_id and r3.ppg_id = r.rival_3_ppg_id
left join grp g on g.store = p.store and g.week_id = p.week_id
