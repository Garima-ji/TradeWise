-- Modelling set: the smallest set of beer PPGs (ranked by revenue) whose cumulative revenue reaches
-- var ppg_revenue_target of TOTAL beer revenue (denominator includes UPCs without a PPG), capped at
-- var ppg_max_count PPGs.
with beer_total as (
    select sum(revenue) as total_revenue
    from {{ ref('fact_sales_weekly') }}
    where category = 'beer'
),

ppg_rev as (
    select p.ppg_id, any_value(p.brand) as brand, any_value(p.brand_family) as brand_family,
           any_value(p.pack_count) as pack_count, any_value(p.unit_oz) as unit_oz,
           any_value(p.total_oz) as total_oz, count(distinct p.upc) as n_upcs,
           sum(f.revenue) as revenue
    from {{ ref('fact_sales_weekly') }} f
    join {{ ref('dim_product') }} p using (upc)
    where f.category = 'beer' and p.ppg_id is not null
    group by p.ppg_id
),

ranked as (
    select
        r.*,
        r.revenue / t.total_revenue                                              as revenue_share,
        row_number() over (order by r.revenue desc, r.ppg_id)                    as revenue_rank,
        sum(r.revenue) over (order by r.revenue desc, r.ppg_id
                             rows between unbounded preceding and current row) / t.total_revenue as cum_share
    from ppg_rev r cross join beer_total t
)

select *
from ranked
where revenue_rank <= {{ var('ppg_max_count') }}
  -- include a PPG if the share BEFORE it was still below the target
  and cum_share - revenue_share < {{ var('ppg_revenue_target') }}
