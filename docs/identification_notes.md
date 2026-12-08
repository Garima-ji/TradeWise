# Sources of price variation — what the manual says

Source: `docs/Dominicks-Manual-and-Codebook_KiltsCenter.pdf` (Kilts Center for Marketing, University of
Chicago Booth School of Business). Full-text search of all 524 pages for: experiment, randomi(zed), research,
test, treatment, control store, zone, tier, Cub-Fighter, elastic. Page numbers = PDF pages = printed pages.

## (a) Pricing experiments

The only mention is **p. 3** (Introduction):

> "From 1989 to 1994, Chicago Booth and Dominick's Finer Foods entered into a partnership for store-level
> research into shelf management and pricing. Randomized experiments were conducted in more than 25 different
> categories throughout all stores in this 100-store chain."

The manual does **not** say:
- which categories had experiments (no list anywhere; the category pages, e.g. beer p. 95 and soft drinks
  p. 445, contain only acronym, last update, file size, observation count, first/last week and the UPC list —
  no mention of experiments);
- which weeks or which stores were treated, or what the treatments were.

**Conclusion: the manual gives no evidence that beer was part of the experiments, and no way to identify
experiment store-weeks.** No experiment flag was built (Phase 4 instrument set (d) is not available). Any
statement about which categories were tested would have to come from outside sources, which are not used here.

## (b) Zones and price tiers

**p. 19** (after the store table):

> "When the Dominick's data was collected, DFF priced products by 16 zones. Within each zone, there was
> supposed to be a uniform regular price (promoted prices are the same, chainwide). However, these 16 zones
> amounted to four price tiers: Cub-Fighter, low, medium, and high. Some stores in the database do not have a
> zone assignment as these stores came on-line after 1992 when the zone information was obtained."

**pp. 14-19**: the store table gives each store's price tier and zone (`data/reference/stores.csv`). The
manual does not say how zones or tiers were chosen, nor define "Cub-Fighter".

Implications for identification:
1. **Promoted prices are chainwide** (p. 19) → the promo-depth variation is common to all stores in a week, so
   other-store / other-zone price instruments for the promo index are close to the own price index. They are
   strong instruments but carry the same timing as the promotion; they remove only store-specific demand
   shocks, not chain-wide ones (holidays, weather, chain advertising).
2. **Regular prices should differ only across zones** (p. 19), but in the beer data 87.4% of same-UPC
   same-week prices are identical within a zone vs 86.8% across zones (Phase 3, EDA f): beer regular prices
   are near-uniform chain-wide, so zone variation adds little independent variation.
3. Zone information dates from 1992 (p. 19): stores opened later have no zone in the manual
   (`dim_store.zone_source` uses the demographics file where available). Stores without any zone get no
   other-zone instrument.

## Instruments used in Phase 4 (consequence of the above)
- (a) Hausman: mean log regular price and mean log price of the same PPG in the same week in **other zones**
  (own zone excluded), plus an other-stores variant (own store excluded) kept in the panel.
- (b) Lagged implied unit cost (4 weeks): cost = price × (1 − margin/100) (margin definition: p. 10; see
  docs/margin_notes.md). Cost is average acquisition cost (p. 10), which lags wholesale prices — a supply-side
  shifter, but also affected by forward buying ahead of promotions (p. 10).
- (c) (a) + (b).
- (d) Experiments: **not available** (see (a) above).
