-- Store demographics (demo.dta). Keeps the store key, the file's zone, and the 39 variables
-- documented in the manual (pp. 7-8). The ~470 undocumented columns are not carried forward
-- (meaning unknown; see docs/data_dictionary.md).
select
    cast(store as integer) as store,
    cast(zone as integer)  as demo_zone,
    age9, age60, ethnic, educ, nocar, income, incsigma, hsizeavg, hsize1, hsize2, hsize34, hsize567,
    hh3plus, hh4plus, hhsingle, hhlarge, workwom, sinhouse, density, hval150, hval200, hvalmean,
    single, retired, unemp, wrkch5, wrkch17, nwrkch5, nwrkch17, wrkch, nwrkch, wrkwch, wrkwnch,
    telephn, mortgage, nwhite, poverty, shopindx, shpindx
from read_parquet({{ processed('demographics.parquet') }})
where store is not null
