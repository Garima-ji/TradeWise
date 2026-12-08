-- Competitor-group promo intensity per store-week: volume-weighted log price index (<= 0) over the
-- group's non-focal PPGs observed that week, and the group's eq volume.
select
    w.store, w.week_id, g.competitor_group,
    sum(w.log_price_index * w.eq_volume_with_ref) / sum(w.eq_volume_with_ref) as group_log_price_index,
    sum(w.eq_volume)                                                          as group_eq_volume,
    count(*)                                                                  as group_n_ppgs
from {{ ref('int_ppg_price_week') }} w
join {{ ref('int_competitor_ppg') }} g using (ppg_id)
where w.log_price_index is not null
group by 1, 2, 3
