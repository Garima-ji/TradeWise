-- Sale codes extracted from the manual (p. 10). Codes seen in the data but not defined in the
-- manual are present with documented_in_pdf = false and no definition.
select
    sale_code,
    nullif(definition, '')                    as definition,
    cast(documented_in_pdf as boolean)        as documented_in_pdf,
    try_cast(try_cast(source_page as double) as integer) as source_page,
    note
from read_csv({{ reference('sale_codes.csv') }}, header = true, all_varchar = true)
