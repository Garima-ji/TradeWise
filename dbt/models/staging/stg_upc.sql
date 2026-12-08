-- UPC files (upcber, upcsdr), renamed and typed.
select
    cast(upc as bigint)       as upc,
    category,
    cast(com_code as integer) as com_code,
    cast(nitem as bigint)     as nitem,
    descrip,
    size                      as size_raw,
    cast("case" as integer)   as case_pack
from (
    select *, 'beer' as category from read_parquet({{ processed('upc_ber.parquet') }})
    union all
    select *, 'soft drinks' as category from read_parquet({{ processed('upc_sdr.parquet') }})
)
