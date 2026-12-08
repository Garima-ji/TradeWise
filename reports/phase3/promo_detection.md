# Promo detection (beer)

Data: Dominick's Finer Foods, Kilts Center for Marketing, Chicago Booth.

Regular price = max unflagged shelf unit price over the prior 8 observed weeks (backward-looking), raised to the current price if higher. Price promo = discount depth >= 5%. Model: `int_price_promo`.

Rows without a regular price (no unflagged week in the window, mostly series starts): 53,715 of 1,966,148 (2.7%); they are excluded from the table below.

## Sale flag vs price drop

| sale_flag | price_drop_ge_5pct | no_price_drop | total |
|---|---|---|---|
| flagged (B/C/S) | 492970 | 28900 | 521870 |
| not flagged | 123677 | 1266886 | 1390563 |

Agreement (flag and price drop say the same): 92.0%.

## Promo type (all observed beer rows)

| promo_type | n | pct | median_depth |
|---|---|---|---|
| none | 1297715 | 66.0 | 0.0 |
| flag_and_price | 492970 | 25.1 | 0.172 |
| price_only | 123677 | 6.3 | 0.111 |
| flag_only | 51786 | 2.6 | 0.0 |

## Example price series

![Budweiser](price_series_1.png)
![Heineken](price_series_2.png)
![Miller Genuine Draft](price_series_3.png)
![Miller High Life](price_series_4.png)
![Miller Lite](price_series_5.png)
![Old Style](price_series_6.png)