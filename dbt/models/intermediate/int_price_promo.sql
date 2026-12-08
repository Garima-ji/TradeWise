-- Regular price and promo detection. Grain: store x upc x week, observed (priced) rows only,
-- beer and soft drinks. Backward-looking only: no future weeks are used.
--
-- trailing_regular_price = max unit_price over the prior N observed weeks of the same store x UPC,
--   ignoring weeks flagged with a sale code (N = var promo_regular_price_window).
-- regular_price = greatest(trailing_regular_price, unit_price): a price above the trailing reference
--   is a new regular price, not a promotion. Null when the window has no unflagged week.
-- discount_depth = 1 - unit_price / regular_price, clipped at 0.
-- is_price_promo = discount_depth >= var promo_min_discount.
{% set window = var('promo_regular_price_window') | int %}
{% set min_disc = var('promo_min_discount') %}

with priced as (
    select store, upc, week_id, category, units, unit_price, revenue, gross_margin_pct,
           sale_code, is_flagged_promo
    from {{ ref('fact_sales_weekly') }}
    where is_priced
),

trail as (
    select
        *,
        max(case when not is_flagged_promo then unit_price end) over w   as trailing_regular_price,
        count(case when not is_flagged_promo then 1 end) over w          as n_unflagged_in_window,
        min(week_id) over w                                              as window_first_week
    from priced
    window w as (partition by store, upc order by week_id
                 rows between {{ window }} preceding and 1 preceding)
),

priced_ref as (
    select
        *,
        case when trailing_regular_price is not null
             then greatest(trailing_regular_price, unit_price) end      as regular_price
    from trail
),

depth as (
    select
        *,
        case when regular_price is not null
             then greatest(0, 1 - unit_price / regular_price) end        as discount_depth
    from priced_ref
)

select
    store,
    upc,
    week_id,
    category,
    units,
    unit_price,
    revenue,
    gross_margin_pct,
    sale_code,
    is_flagged_promo,
    trailing_regular_price,
    regular_price,
    n_unflagged_in_window,
    window_first_week,
    discount_depth,
    coalesce(discount_depth >= {{ min_disc }}, false)                    as is_price_promo,
    case
        when is_flagged_promo and coalesce(discount_depth >= {{ min_disc }}, false) then 'flag_and_price'
        when is_flagged_promo                                                       then 'flag_only'
        when coalesce(discount_depth >= {{ min_disc }}, false)                      then 'price_only'
        else 'none'
    end                                                                  as promo_type,
    is_flagged_promo or coalesce(discount_depth >= {{ min_disc }}, false) as is_promo
from depth
