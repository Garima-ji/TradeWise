-- Store traffic, daily customer counts rolled up to dim_date weeks (Thu-Wed).
-- Days are assigned to a week by date range (start_date..end_date), not by the file's own week
-- column; week_raw_mismatch_days counts days where the two disagree.
-- Dropped: store 0, unparseable/blank dates, days outside the week table.
with daily as (
    select c.*, d.week_id
    from {{ ref('stg_customer_count_daily') }} c
    join {{ ref('dim_date') }} d
      on c.date_day between d.start_date and d.end_date
    where c.store > 0
)
select
    store,
    week_id,
    count(distinct date_day)                                   as days_reported,
    count(customer_count)                                      as days_with_customer_count,
    sum(customer_count)                                        as customer_count,
    sum(beer_sales)                                            as beer_sales_dollars,
    sum(grocery_sales)                                         as grocery_sales_dollars,
    count(*) filter (where week_raw is distinct from week_id)  as week_raw_mismatch_days
from daily
group by store, week_id
