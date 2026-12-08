-- One row per store seen anywhere (manual store table, demographics, movement, customer count).
-- Stores missing from the manual/demographics keep null attributes and are flagged, not dropped.
with keys as (
    select store from {{ ref('stg_stores_manual') }}
    union select store from {{ ref('stg_demographics') }}
    union select distinct store from {{ ref('stg_movement') }}
    union select distinct store from {{ ref('stg_customer_count_daily') }} where store > 0
)
select
    k.store,
    m.city,
    m.price_tier,
    coalesce(m.zone, d.demo_zone)                        as zone,
    case when m.zone is not null then 'manual'
         when d.demo_zone is not null then 'demographics' end as zone_source,
    m.zip,
    m.address,
    m.status                                             as manual_status,
    m.source_page                                        as manual_page,
    m.store is not null                                  as in_manual,
    d.store is not null                                  as has_demographics,
    d.* exclude (store, demo_zone)
from keys k
left join {{ ref('stg_stores_manual') }} m on m.store = k.store
left join {{ ref('stg_demographics') }}  d on d.store = k.store
