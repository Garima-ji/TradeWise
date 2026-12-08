# What `profit` means, and which margin to use

Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth School
of Business (academic use only). Page numbers are pages of
`docs/Dominicks-Manual-and-Codebook_KiltsCenter.pdf`. All tables are reproduced by
`scripts/margin_evidence.py` (full output: `reports/phase3/margin_tables.md`).

## 1. Definition (manual)

`profit` is mentioned on three pages only (full-text search of all 524 pages for profit, margin,
acquisition, AAC, wholesale and cost):

- **p. 11** (variable list): `profit` — "Gross margin", Numeric 8.
- **p. 3**: the database covers "price, unit sold, profit margin, deal code"; the CSV files also carry
  PROFIT_HEX (full precision).
- **p. 10**, remark 3 — the definition:
  > "Profit: This variable indicates the gross margin in percent that DFF makes on the sale of the UPC.
  > A profit of 25.3 means that DFF makes 25.3 cents on the dollar for each item sold. This yields a cost
  > of good sold of 74.7 cents."

  and 3a, on what the cost is:
  > "the wholesale costs in the data do not correspond to replacement cost or the last transaction price.
  > Instead we have the average acquisition cost (AAC) of the items in inventory."
  > "AACt+1 = (Inventory bought in t) Price paidt + (Inventory, end of t-l-salest) AACt"
  > "A wholesale price cut today only gradually works itself into AAC as old, higher priced inventory is
  > sold off. The second arises from the occasional practice of manufacturers to inform the buyer in
  > advance of an impending temporary price reduction. This permits the buyer to completely deplete
  > inventory and then "overstock" at the lower price. In this case AAC declines precipitously to the
  > lower price and stays there until the large inventory acquired at that price runs off. Thus, the
  > accounting cost shows the low price for some time after the replacement cost has gone back up."
  > (Source cited on p. 10: Peltzman, *Prices Rise Faster Than They Fall*, Working Paper No. 142.)

So: implied unit cost = unit_price × (1 − profit/100), where cost is a *lagged inventory average*,
not the cost of the goods actually bought for the promotion.

## 2. Why promo-week margins can be negative

From p. 10 alone: the shelf price drops in the promo week but AAC only follows the wholesale price
with a lag (old inventory at the old cost is still being sold). If the promoted price is below the
average cost of inventory on hand, the reported margin is negative. The data agrees:

- The implied unit cost does **not** move in promo weeks. Versus the same store × UPC's trailing 12-week
  regular-week cost, 83% of B weeks and 77% of S weeks have a cost within ±2%; the median ratio is 1.00
  in every year. The price falls ~15–20%, the cost does not, so the margin is squeezed.
- Some promotions do show the forward-buy effect p. 10 describes: in 10.6% of B weeks (16.4% of S) the
  cost is >2% *below* the trailing regular cost.
- Result for beer: promo-week rows (flagged) earn **$0.10M reported gross profit on $37.7M revenue**
  (≈0.3%), versus $6.6M on $40.4M in unflagged weeks.

Nothing in the manual mentions trade funding (off-invoice allowances, scan-backs, bill-backs). Whether
such money is inside AAC, partly inside it, or not in the data at all is **not documented**.

## 3. The 1993 change — not explained by the manual

| | first week with a negative margin | date |
|---|---|---|
| soft drinks | 149 | 1992-07-16 |
| beer | 178 | 1993-02-04 |

- Beer: weeks 91–177 have **no** negative margin at all (minimum exactly 0.00); from week 178 negatives
  appear at once (324 rows in week 178, about 500 a week after). Soft drinks switch at a different week.
- Before week 178, flagged beer rows pile up at the floor: 321 rows at exactly 0 and 8.9% in (0, 1]
  versus 39 rows and 2.7% from week 178 on.
- An abrupt switch in one week, at different weeks per category, plus excess mass at zero, looks like a
  **recording change** (e.g. negative margins floored at 0 earlier), not a change in promo behaviour
  (the share of flagged rows rises only from 23% to 30%; the median B margin is 5.3% before vs 4.9% after).
- **The manual does not mention any such change** (no page says so). This is an inference from the data,
  not a documented fact. Consequence: pre-178 promo-week margins are probably biased upward
  (censored at 0).

### Median reported margin (%) by year × sale code, beer

| year | B | C | S | none |
|---|---|---|---|---|
| 1991 | 5.1 | 11.0 | 5.8 | 19.8 |
| 1992 | 5.3 | — | 7.8 | 20.3 |
| 1993 | 1.3 | 9.9 | −6.5 | 21.8 |
| 1994 | 2.0 | — | 1.6 | 22.7 |
| 1995 | 5.2 | — | 2.9 | 21.3 |
| 1996 | 7.8 | — | 14.7 | 23.0 |
| 1997 | 9.7 | — | — | 24.1 |

Share of rows with a negative margin (%): B 0 / 0 / 38.9 / 43.7 / 27.0 / 12.1 / 8.1 and unflagged
0 / 0 / 2.3 / 3.1 / 1.4 / 0.7 / 0.3 for 1991–1997. C has only 333 rows in total (1991, 1993); S is rare
(≤ 2,900 rows a year, none in 1997).

## 4. Options for Phase 7 (optimiser) — not decided here

| option | cost used | pro | con |
|---|---|---|---|
| A. Reported margin as-is | AAC in the week | Exactly what the chain booked; captures forward-buy cost drops (10.6% of B weeks) | Pre-week-178 values look censored at 0; AAC lag makes cost depend on past buying, which the optimiser does not control |
| B. Smoothed regular-week cost | per store × UPC, median of price × (1 − margin) over prior non-promo weeks | Stable, forward-looking, comparable across years; unaffected by the 1993 recording change | Ignores any deal money that does reach AAC; makes promos look worse (beer promo GP −$0.51M vs +$0.10M reported) |
| C. Both as scenarios | A and B | Shows how sensitive the promo calendar is to the cost assumption | Two answers to explain |

**Evidence-based recommendation: C (both as scenarios), with B as the base case** — the optimiser needs
a cost it can treat as fixed when it moves a promotion, and B is that; A is kept as the "chain's books"
scenario. Optionally a third scenario adds an assumed trade-funding rate per promo week, clearly labelled
as an assumption (the data has none). **This is a recommendation for you to confirm, not a decision.**
