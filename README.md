# Tradewise: do beer promotions pay?

Trade-promotion analytics (Revenue Growth Management) on six years of store-level scanner data from
Dominick's Finer Foods, a Chicago supermarket chain.

> **Data credit and academic-use notice.** This project uses the **Dominick's Finer Foods dataset** from the
> **James M. Kilts Center for Marketing, University of Chicago Booth School of Business**. The data are provided
> for **academic research use only** and are **not included in this repository**. To reproduce, download them
> from the [Kilts Center](https://www.chicagobooth.edu/research/kilts/datasets/dominicks) under its terms. All
> results and charts here are derived from that data and credit the Kilts Center.

## The business problem

A retailer and its suppliers spend a large share of revenue on temporary price promotions. Two questions
decide whether that money is well spent. How much extra volume does a promotion really create, once you
subtract what would have sold anyway and the sales borrowed from the weeks before and after? And who pays for
the discount: the retailer or the brewer?

This project answers those questions for **beer at Dominick's (June 1991 to May 1997; 89 stores, 788 UPCs)**.
It covers price elasticities, promo lift, a decomposition of every promotion (baseline, lift, pre/post dips,
source of volume), promo profit and ROI under several cost and trade-funding scenarios, discount-depth curves
and an out-of-time backtest. The analysis covers the **top 25 beer products** (brand x pack, "PPGs"), which
make up 62% of beer revenue; 22 have enough data to model.

## Headline results

1. **Shoppers react far more to promotions than to regular price changes.** The average promo elasticity is
   **-4.8** (per product: -3.1 to -9.5): a 10% temporary discount lifts volume by about 65% for the average
   product (roughly +40% to +170% across products). A single
   "price" coefficient mixes the two and understates the promo response by 0.84 on average.
   ([Phase 4](reports/phase4/README.md))
2. **Promotions nearly double volume while they run, and some of it is borrowed.** In promo weeks, volume is
   **78% above the model's baseline**. About **11% of that lift is lost** to lower sales in the 2 weeks before
   and 3 weeks after. **Half the discount money ($2.0M of $4.1M) is spent on beer that would have sold
   anyway.** ([Phase 6](reports/phase6/README.md))
3. **Without brewer funding, almost every promotion loses money for the retailer.** The retailer loses money
   on **99.8%** of 812 promo events if it pays the whole discount, **42%** if the brewer pays half, and
   **0.1%** if the brewer pays all of it. Beer margins are thin: the regular margin on a Miller Lite 24-pack
   is about 9%.
4. **Pack size matters more than brand.** With 50% brewer funding, the big 24-packs (Miller Lite, MGD,
   Budweiser, Bud Light, Michelob) **lose money at every discount depth from 5% to 40%** (median ROI as low
   as -0.50). 6-packs earn a positive return (MGD 6-pack median ROI **+0.70**, O'Doul's +0.51). Several
   profitable 6- and 12-packs are run shallower than their profit-maximising depth.
5. **Better models don't forecast better.** Instrumental-variable estimates are almost identical to OLS
   (forecast error 0.363 vs 0.359 WAPE). The dynamic model with pre/post-promo effects forecasts promo-event
   windows better than a simple rule of thumb (**WAPE 0.178 vs 0.237**). It does not beat the simpler Phase 4
   model (0.175) and wins only **100 of 199** individual events.

![Share of promotions that lose money for the retailer, by brewer funding share and cost scenario](reports/phase6/share_events_losing_money.png)

## What's in the repo

| phase | what | report |
|---|---|---|
| 1-2 | Ingestion (DuckDB -> Parquet) and a dbt star schema with tests | `dbt/`, `src/tradewise/ingest.py` |
| 3 | EDA, promo detection, margin evidence | [reports/phase3](reports/phase3/README.md) |
| 4 | Own- and cross-price elasticities: naive vs instrumented (own FE-2SLS engine) | [reports/phase4](reports/phase4/README.md) |
| 6 | Dynamic model, promo decomposition, ROI, backtest, depth curves | [reports/phase6](reports/phase6/README.md) |
| 8 | Warehouse migration DuckDB -> PostgreSQL in cohorts, with source-vs-target validation, dbt-test regression, sign-off and rollback; CI | [docs/migration.md](docs/migration.md) |

Executed notebooks are in `notebooks/` with HTML exports in each `reports/phaseN/` folder. Phases 5 (Bayesian
hierarchical model), 7 (promo-calendar optimiser), the rest of 8 (orchestration) and 9 (Power BI scenario
planner) are planned but not built yet.

## How to reproduce

Requires Python 3.12 and about 3 GB of disk. Commands are for Windows; on macOS/Linux use `.venv/bin/python`
and forward slashes.

```bat
:: 1. environment
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .[dev,eda,model]

:: 2. data (read the Kilts Center's terms first)
.venv\Scripts\python.exe -I scripts\download_data.py
::    then download by hand from https://www.chicagobooth.edu/research/kilts/datasets/dominicks
::    (the script lists them): data\raw\demo_stata\demo.dta, data\raw\ccount_stata\ccount.dta,
::    docs\Dominicks-Manual-and-Codebook_KiltsCenter.pdf

:: 3. reference tables from the manual, raw -> Parquet, dbt warehouse
.venv\Scripts\python.exe -I scripts\extract_reference.py
.venv\Scripts\python.exe -m tradewise.ingest
cd dbt
set PYTHONIOENCODING=utf-8
..\.venv\Scripts\dbt.exe build --profiles-dir . --target prod
cd ..

:: 4. analysis (each also rebuilds its notebook and HTML report)
.venv\Scripts\python.exe -I scripts\phase3_promo_report.py
.venv\Scripts\python.exe -I scripts\build_eda_notebook.py
.venv\Scripts\python.exe -I scripts\build_phase4_notebook.py
.venv\Scripts\python.exe -I scripts\build_phase6_notebook.py

:: 5. tests (warehouse checks skip if the warehouse isn't built)
.venv\Scripts\python.exe -m pytest
```

`--target dev` in step 3 builds a 5% store sample for quick development.

To move the warehouse into PostgreSQL (cohort by cohort, validated, promoted only on sign-off):

```bat
.venv\Scripts\python.exe -m pip install -e .[migrate]
set TRADEWISE_PG_URL=postgresql://user:password@localhost:5432/tradewise
.venv\Scripts\python.exe -m tradewise.migrate run --cohort all
```

See [docs/migration.md](docs/migration.md) for the checks, the sign-off report, rollback and the runbook.

## Limitations: read before using the numbers

- **Promo lifts are associations, not clean causal effects.** Dominick's chose when to promote, and it
  promoted more in holiday weeks. A placebo test (does the price index 3 weeks ahead "predict" this week's
  sales?) still fails for 10 of 22 products after adding pre- and post-promo terms. Some timing bias remains.
- **The instrumental variables are strong but not valid.** Promo prices are set chain-wide (manual p. 19),
  so prices in other zones (the Hausman instruments) carry the same demand shocks. The instruments are
  strong (F in the thousands), but the overidentification test rejects them for 10 of 22 products, and the
  IV estimates are almost identical to OLS. Treat the elasticities as well-controlled OLS, not causal IV.
- **Where the extra volume comes from cannot be identified with this data.** The decomposition into new
  category volume, switching from other brands and cannibalisation of the brand's own packs gives shares
  outside 0-100% for many events, and two cross-checks disagree with it. Brand families run coordinated
  promotions, so their effects cannot be separated. The "new to beer" share is probably overstated.
- **Costs and trade funding are scenarios.** Costs come from Dominick's reported margins. The brewer's share
  of the discount is not observed, so results are shown at 0%, 50% and 100% funding.
- **Base (regular-price) elasticities are fragile**, unlike promo elasticities. Feature and display support
  cannot be separated from price: the sale flag is inconsistent (manual p. 10).
- **Data break:** the major domestic brands disappear from the beer file after week 317 (October 1995). The
  manual does not explain it, so each product's hold-out period is its own last 52 weeks.
- **Depth curves beyond the deepest discount a product actually ran are extrapolation.**

## Credit

Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth School of
Business. Used for academic research only; the data are not redistributed here. Download them from the
[Kilts Center](https://www.chicagobooth.edu/research/kilts/datasets/dominicks).
