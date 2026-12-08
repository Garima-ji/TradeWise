-- Exact-week lags/leads per store x PPG. A lag/lead is taken only from the row at week_id - k / + k;
-- if that week is not observed it is null (never computed across a gap).
--   log_unit_cost_lag4      : implied unit cost 4 weeks earlier (instrument)
--   log_price_index_lead1   : NEXT week's own price index (placebo only - future data, never a regressor)
select
    w.store, w.ppg_id, w.week_id,
    l4.log_unit_cost          as log_unit_cost_lag4,
    l4.week_id                as cost_lag_source_week,
    n1.log_price_index        as log_price_index_lead1,
    n1.week_id                as lead_source_week
from {{ ref('int_ppg_price_week') }} w
left join {{ ref('int_ppg_price_week') }} l4
       on l4.store = w.store and l4.ppg_id = w.ppg_id and l4.week_id = w.week_id - 4
left join {{ ref('int_ppg_price_week') }} n1
       on n1.store = w.store and n1.ppg_id = w.ppg_id and n1.week_id = w.week_id + 1
where w.ppg_id in (select ppg_id from {{ ref('ppg_modelling_set') }})
