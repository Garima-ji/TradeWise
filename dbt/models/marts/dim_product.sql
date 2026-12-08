-- One row per UPC (beer + soft drinks).
-- brand: longest matching prefix rule from seeds/brand_map.csv, on the description with the
--   manual's special characters (~ # < $ *, p. 9) stripped. A rule matches only at a word boundary.
--   No rule -> brand null, is_brand_parsed = false (never guessed).
-- size: parsed from the 6-char size string. Units read literally (O/OZ/Z = oz, ML, LT/L/LTR, GA).
--   Status 'unit_missing' when no unit is written (e.g. '15/120', '4/14.9'), 'count_only' for CT/PACK,
--   'unparsed' otherwise. Volume is null unless status = 'ok'.
with upc as (
    select
        *,
        upper(trim(regexp_replace(descrip, '^[~#<$*\s]+', ''))) as descrip_clean,
        upper(trim(size_raw))                                    as size_clean
    from {{ ref('stg_upc') }}
),

brand_match as (
    select
        u.upc,
        b.brand_family,
        b.brand,
        b.pattern,
        row_number() over (partition by u.upc order by length(b.pattern) desc) as rn
    from upc u
    join {{ ref('brand_map') }} b
      on b.category = u.category
     and starts_with(u.descrip_clean, b.pattern)
     and (length(u.descrip_clean) = length(b.pattern)
          or not regexp_matches(substr(u.descrip_clean, length(b.pattern) + 1, 1), '[A-Z]'))
),

size_parts as (
    select
        upc,
        size_clean,
        -- multipack: N/size[unit]   e.g. 6/12 O, 24/12O, 6/12OZ, 15/120 (no unit)
        regexp_extract(size_clean, '^(\d+)\s*/\s*(\d*\.?\d+)\s*([A-Z]*)\.?$', ['n', 'v', 'u']) as mp,
        -- single: size unit          e.g. 22 OZ, 750 ML, 2 LT, 5.16GA, 16.0 (no unit)
        regexp_extract(size_clean, '^(\d*\.?\d+)\s*([A-Z]*)\.?$', ['v', 'u'])              as sg,
        -- count: N CT / N PACK
        regexp_extract(size_clean, '^(\d+)\s*(CT|PACK|PK)$', ['n', 'u'])                    as ct
    from upc
),

size_parsed as (
    select
        upc,
        case
            when size_clean is null or size_clean = ''        then 'missing'
            when ct.n <> ''                                   then 'count_only'
            when mp.n <> '' then case when mp.u = '' then 'unit_missing' end
            when sg.v <> '' then case when sg.u = '' then 'unit_missing' end
            else 'unparsed'
        end                                                    as status_pre,
        case when ct.n <> '' then ct.n::integer
             when mp.n <> '' then mp.n::integer
             when sg.v <> '' then 1 end                        as pack_size,
        case when mp.n <> '' then mp.v when sg.v <> '' then sg.v end::double as unit_value,
        case when mp.n <> '' then mp.u when sg.v <> '' then sg.u end         as unit_raw
    from size_parts
),

size_final as (
    select
        upc,
        pack_size,
        unit_raw,
        case unit_raw
            when 'O' then 1.0 when 'OZ' then 1.0 when 'Z' then 1.0
            when 'ML' then 0.033814
            when 'L' then 33.814 when 'LT' then 33.814 when 'LTR' then 33.814
            when 'GA' then 128.0 when 'GAL' then 128.0
        end                                                       as oz_per_unit,
        unit_value,
        coalesce(status_pre,
                 case when unit_raw in ('O','OZ','Z','ML','L','LT','LTR','GA','GAL') then 'ok' else 'unparsed' end
        )                                                         as size_parse_status
    from size_parsed
),

base as (
    select
        u.upc,
        u.category,
        u.com_code,
        u.descrip,
        u.size_raw,
        u.case_pack,
        u.nitem,
        b.brand_family,
        b.brand,
        b.pattern                                   as brand_rule,
        b.brand is not null                         as is_brand_parsed,
        case when s.size_parse_status in ('ok', 'count_only') then s.pack_size end            as pack_count,
        case when s.size_parse_status = 'ok' then round(s.unit_value * s.oz_per_unit, 3) end  as unit_oz,
        case when s.size_parse_status = 'ok'
             then round(s.pack_size * s.unit_value * s.oz_per_unit, 3) end                    as total_oz,
        s.unit_raw                                  as size_unit_raw,
        s.size_parse_status,
        s.size_parse_status = 'ok'                  as is_size_parsed,
        -- Container only from explicit words in the (20-char, truncated) description; else null.
        case
            when regexp_matches(u.descrip_clean, '\bCANS?\b')                                   then 'can'
            when regexp_matches(u.descrip_clean, '\bBTLS?\b|BOTTLE|LONGNE|\bLNNR\b|\bLN\b|\bNR\b|N\.R\b|\bN\.R\.')
                                                                                                 then 'bottle'
            when regexp_matches(u.descrip_clean, '\bKEG\b|PARTY BALL|DRAFT BALL|BALL TAP')     then 'keg'
        end                                         as container
    from upc u
    left join brand_match b on b.upc = u.upc and b.rn = 1
    left join size_final  s on s.upc = u.upc
)

select
    *,
    -- Promoted product group: brand + pack configuration. Null (excluded from PPGs) when the
    -- brand or the size could not be parsed.
    case when is_brand_parsed and is_size_parsed
         then brand || ' | ' || pack_count || 'x'
              || regexp_replace(cast(round(unit_oz, 1) as varchar), '\.0$', '') || 'oz'
    end                                             as ppg_id
from base
