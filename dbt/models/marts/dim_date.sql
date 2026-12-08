-- One row per Dominick's week (manual pp. 21-28). Weeks run Thursday-Wednesday; calendar
-- attributes (year, quarter, month, week_of_year) are taken from the week's start date.
select
    week_id,
    start_date,
    end_date,
    year(start_date)          as year,
    quarter(start_date)       as quarter,
    month(start_date)         as month,
    weekofyear(start_date)    as week_of_year,
    special_event,
    special_event is not null as is_special_event_week,
    source_page
from {{ ref('stg_weeks') }}
