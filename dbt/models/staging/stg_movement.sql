-- Movement (wber/wsdr) from Parquet: renamed and typed, all rows kept (ok==0 and price==0 included).
-- Only the dev store sample is applied here.
select
    cast(store as integer)                     as store,
    cast(upc as bigint)                        as upc,
    cast(week as integer)                      as week_id,
    case category when 'ber' then 'beer' when 'sdr' then 'soft drinks' end as category,
    cast(move as integer)                      as move,
    cast(qty as integer)                       as qty,
    cast(price as double)                      as price,
    nullif(trim(sale), '')                     as sale_code,
    cast(profit as double)                     as profit,
    cast(ok as integer)                        as ok
from read_parquet({{ processed('movement/*/*.parquet') }}, hive_partitioning = true)
where {{ store_sample('store') }}
