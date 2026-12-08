-- Non-focal beer PPGs mapped to competitor groups (seed ppg_competitor_groups, editable).
-- pack_class: 'small' = pack_count < 12, 'multipack' = pack_count >= 12.
-- A PPG whose descriptions all say non-alcoholic (N/A, N.A., NON-ALC...) goes to 'Other non-alcoholic'
-- whatever its family (data rule, not judgment). Unmatched -> 'Other beer | unassigned'.
with ppg as (
    select
        ppg_id,
        any_value(brand_family)                                                    as brand_family,
        any_value(pack_count)                                                      as pack_count,
        bool_and(regexp_matches(upper(descrip), 'N/A|N\.A\.|NON-?ALC|NONALC|NON AL')) as is_non_alcoholic
    from {{ ref('dim_product') }}
    where category = 'beer' and ppg_id is not null
      and ppg_id not in (select ppg_id from {{ ref('ppg_modelling_set') }})
    group by ppg_id
),
m as (
    select *, case when pack_count >= 12 then 'multipack' else 'small' end as pack_class from ppg
)
select
    m.ppg_id,
    m.brand_family,
    m.pack_count,
    m.pack_class,
    m.is_non_alcoholic,
    case when m.is_non_alcoholic then 'Other non-alcoholic'
         else coalesce(g1.competitor_group, g2.competitor_group, 'Other beer | unassigned') end as competitor_group,
    case when m.is_non_alcoholic then 'description: non-alcoholic'
         when g1.competitor_group is not null then 'seed: family + pack class'
         when g2.competitor_group is not null then 'seed: family'
         else 'unassigned' end                                                     as group_rule
from m
left join {{ ref('ppg_competitor_groups') }} g1 on g1.brand_family = m.brand_family and g1.pack_class = m.pack_class
left join {{ ref('ppg_competitor_groups') }} g2 on g2.brand_family = m.brand_family and g2.pack_class = 'any'
