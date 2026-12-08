-- Weeks in which any beer sales were observed (chain-wide). Used as the calendar for series coverage:
-- weeks with no beer data anywhere (e.g. 219, 262-265, 284, 285) do not count against a series.
select distinct week_id
from {{ ref('fact_sales_weekly') }}
where category = 'beer' and is_priced
