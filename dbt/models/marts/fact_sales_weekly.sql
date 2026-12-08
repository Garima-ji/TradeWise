-- Grain: store x upc x week. ok == 1 only (manual p. 10: ok=0 marks suspect data).
-- price == 0 rows are kept with is_priced = false: they mean "not observed", not zero demand.
-- revenue = price * move / qty (manual p. 10); gross_profit = revenue * margin% / 100.
select
    store,
    upc,
    week_id,
    category,
    move                                                       as units,
    qty,
    price                                                      as shelf_price,
    case when price > 0 and qty > 0 then price / qty end       as unit_price,
    case when qty > 0 then price * move / qty end              as revenue,
    profit                                                     as gross_margin_pct,
    case when qty > 0 then price * move / qty * profit / 100 end as gross_profit,
    sale_code,
    sale_code is not null                                      as is_flagged_promo,
    price > 0                                                  as is_priced,
    move > 0                                                   as has_sales
from {{ ref('stg_movement') }}
where ok = 1
