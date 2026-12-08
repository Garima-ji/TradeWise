-- Store table extracted from the manual (pp. 14-19).
select
    cast(store as integer)        as store,
    city,
    price_tier,
    try_cast(zone as integer)     as zone,
    zip,
    address,
    status,
    cast(source_page as integer)  as source_page
from read_csv({{ reference('stores.csv') }}, header = true, all_varchar = true)
