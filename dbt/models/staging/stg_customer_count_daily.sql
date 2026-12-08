-- Customer count (ccount.dta), daily. Renamed and typed; date parsed from the raw YYMMDD string
-- (null when it does not parse - junk/blank values exist in the file). No rows dropped here.
select
    cast(store as integer)                           as store,
    date                                             as date_raw,
    cast(try_strptime(date, '%y%m%d') as date)       as date_day,
    cast(week as integer)                            as week_raw,
    custcoun                                         as customer_count,
    beer                                             as beer_sales,
    grocery                                          as grocery_sales
from read_parquet({{ processed('customer_count_daily.parquet') }})
where {{ store_sample('store') }}
