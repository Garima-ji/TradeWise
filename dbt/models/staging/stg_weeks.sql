-- Week decode table extracted from the manual (pp. 21-28) by scripts/extract_reference.py.
select
    cast(week as integer)       as week_id,
    cast(start_date as date)    as start_date,
    cast(end_date as date)      as end_date,
    nullif(special_event, '')   as special_event,
    cast(source_page as integer) as source_page
from read_csv({{ reference('weeks.csv') }}, header = true, all_varchar = true)
