# Phase 3 — EDA, promo detection, modelling panel (beer)

Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth School of
Business (academic use only). All lifts and correlations below are **raw, not causal**.

| file | content |
|---|---|
| `../../docs/margin_notes.md` | what `profit` is (manual pp. 3, 10, 11), negative promo margins, the 1993 break, Phase 7 cost options |
| `margin_tables.md` | evidence tables for the margin note (`scripts/margin_evidence.py`) |
| `promo_detection.md`, `price_series_1..6.png` | flag vs price-drop confusion table, 6 example price series (`scripts/phase3_promo_report.py`) |
| `eda.html` | executed EDA notebook (`notebooks/03_eda.ipynb`, built by `scripts/build_eda_notebook.py`) |

## Promo detection (`int_price_promo`)
- Regular price = max unflagged shelf unit price over the prior 8 observed weeks, raised to the current price if
  higher (price rises are new regular prices, not promos). Price promo = depth >= 5%. Both are dbt vars.
- Beer, rows with a regular price (1.91M): flag & price drop 25.8%, neither 66.2%, **price drop without flag 6.5%**,
  flag without price drop 1.5%. Agreement 92%. 53,715 rows (2.7%) have no regular price (series starts / all-flagged windows).
- Caveat: with back-to-back promotions an 8-week window can let a long unflagged low price become the "regular"
  price (visible early 1994 in `price_series_3.png` and `_6.png`).

## PPGs and modelling set
- `dim_product`: `pack_count`, `unit_oz`, `total_oz`, `container` (from explicit words only: 171 of 790 beer UPCs),
  `ppg_id` = brand + pack (e.g. `Miller Lite | 24x12oz`). 393 beer PPGs.
- Beer revenue without a PPG: **1.64%** (size unparsed 1.26%, brand unparsed 0.38%).
- **The 25-PPG cap binds: the 25 largest PPGs cover 62.3% of beer revenue, not 80%** (`ppg_modelling_set`).
  Reaching 80% needs many more small PPGs — decide in Phase 4/5 whether to raise the cap or pool small PPGs.

## Panel (`panel_ppg_store_week`)
- Store x PPG x week, observed weeks only, 12-oz equivalents. Lags/leads null across any missing week.
- Coverage rule (>= 80% of beer weeks in the series' active span): **1,538 of 1,902 series kept, 88.1% of
  modelling-set revenue, 318,441 rows**, 82 stores.
- Large packs sold mainly on promotion are gappy (a week without sales is unobservable): Old Style 24x12oz keeps
  13 stores, Old Style 30x12oz 4, Old Style Light 24x12oz 4.
- 44.6% of PPG-weeks have at least one UPC on promo.

## EDA highlights (`eda.html`)
- a) Promo weeks carry 42–83% of PPG volume while being 24–64% of weeks.
- b) Raw lift (median across stores): 1.4–3.3x by PPG; by depth 1.19x (flag only, <5%), 1.70x (5–15%),
  2.31x (15–25%), 2.72x (25%+) — monotone in depth.
- c) Event study (12,073 isolated promos): week 0 = 2.2x baseline. **No post-promo dip in the raw data**: for the
  253 clean single-week promos volume stays 1.15–1.33x the pre-promo baseline for 6 weeks; week −1 is already
  1.12x. Most likely promo timing (seasonality / rising demand), not absence of pull-forward — needs controls.
- d) Cross-brand (top 5 PPGs, all Miller): promoting a Miller 12- or 24-pack lowers MGD 6-pack volume to
  0.79–0.91x; 24-pack and 12-pack volumes rise slightly (1.06–1.12x) when another large pack is on promo
  (likely common timing). First sign of within-brand cannibalisation from large packs onto 6-packs.
- e) Holidays: promo rate 52% in event weeks vs 44% otherwise; volume index 1.54 vs 1.28. Memorial Day 65% of
  PPG-weeks on promo; 4th of July volume 2.2x. Promos are timed to demand → naive elasticities biased upward.
- f) **Zone pricing barely differentiates beer**: 87.4% of same-UPC same-week regular prices are identical within
  a zone vs 86.8% across zones (shelf price 87.8% vs 87.2%). Beer prices are near-uniform chain-wide, so
  zone-based (other-zone price) instruments will carry little independent variation in Phase 4.
- g) Store traffic vs beer volume: r = 0.26 pooled, 0.28 between stores, **0.35 within store-week (two-way
  demeaned)** → keep traffic as a control.
