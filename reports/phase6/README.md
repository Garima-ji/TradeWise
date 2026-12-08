# Phase 6 - Promo decomposition, promo ROI and backtest

*Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth School of Business.
Academic use only.*

## In plain English

- **Promotions sell a lot more beer while they run.** In promo weeks, volume is on average about 1.8x what the
  model expects without the promotion (gross lift = 78% of baseline).
- **Some of that is borrowed from the weeks around the promotion.** Shoppers buy a little less in the two weeks
  before a promotion (about 5% of the lift) and in the three weeks after it (about 6%). That leaves a net lift of
  about 89% of the gross lift.
- **Half of the discount money goes on beer that would have sold anyway.** That share is $2.0M of $4.1M
  discount money ("subsidised volume cost").
- **Without brewer funding, almost every promotion loses money for the retailer.** The retailer loses money on
  99.8% of events when it pays the whole discount. If the brewer pays half, about 40% of events still lose money
  (55% once volume taken from other beers is charged). Beer margins are thin: the regular margin on a Miller
  Lite 24-pack is about 9%.
- **24-packs are the worst.** For the big 24-packs (Miller Lite, MGD, Budweiser, Bud Light, Michelob) every
  depth from 5% to 40% loses money, even with 50% brewer funding. 6-packs and 12-packs of MGD, Budweiser,
  imports and O'Doul's earn a positive return.
- **We cannot reliably say where the extra volume comes from.** The model says most of it is new to the beer
  category. Two cross-checks disagree strongly with that, and many individual events have shares outside 0-100%.
  Treat the source-of-volume split as unreliable (details below).
- **Forecasting.** The new dynamic model forecasts promo-event windows better than a simple rule of thumb
  overall (error 18% vs 24%), but it wins only about half of individual events. It is no better than the
  Phase 4 model.

## What was done

| step | output |
|---|---|
| 1. Dynamic demand model per focal PPG | `data/processed/decomp_coefficients.parquet` (level `ppg`), `placebo_lead3.csv`, `wape_vs_m2.csv` |
| 2. Same model for brand family and category | `decomp_coefficients.parquet` (levels `family`, `category`, `direct_*`) |
| 3. Promo events, decomposition, money, bootstrap | `data/processed/promo_events.parquet` (wide), `promo_event_scenarios.parquet` (long) |
| 4. Hold-out backtest | `backtest_events.csv`, `backtest_summary.csv` |
| 5. Depth curves | `data/processed/depth_curves.parquet` |
| 6. Charts, notebook, tests | `*.png`, `decomposition.html`, `notebooks/06_decomposition.ipynb`, `tests/test_phase6_decomp.py` |

Code: `src/tradewise/decomp/`. Run: `python -m tradewise.decomp.run` (or `scripts/build_phase6_notebook.py`).

22 focal PPGs are estimated. Old Style 24, Old Style Light 24 and Old Style 30 are not estimated (the same
minimum-data rule as Phase 4: at least 20 stores and 52 weeks), see `not_estimated.csv`.

## 1. Dynamic demand model

Per focal PPG, on store-week rows (`panel_ppg_store_week_v2` plus chain features), OLS with store fixed
effects:

```
log eq_volume = b_-2 I(t+2) + b_-1 I(t+1) + b_0 i_s(t) + b_1 I(t-1) + b_2 I(t-2) + b_3 I(t-3)
              + g log regular price + category promo intensity + family promo intensity
              + log store traffic + holiday dummies + Fourier(k=3) + PPG trend + post-week-317 dummy + a_store
```

- `i_s(t)` is the store's own log price index (log of avg price / regular price, <= 0).
- `I(t+-k)` is the **chain** index of the PPG in that week: volume-weighted over stores. Promo prices are
  chain-wide (manual p. 19), and a chain index survives a store's missing week.
- **Category promo intensity** = volume-weighted share of OTHER beer PPGs on chain promo, excluding the own
  brand family. **Family intensity** = the same over the other PPGs of the own family. Weights are fixed (each
  PPG's mean weekly chain volume), so the intensities move only with promo status.
- **Chain promo week**: at least 50% of the PPG's selling stores are on promo. The distribution of that share
  is mostly bimodal.
- **Standard errors**: clustered by store, with two-way (store, week) also reported.

**Price-index coefficients.** Lead 2 is positive for every PPG (0.17 to 0.69). Since the index is negative in
a promo week, a positive lead-2 coefficient means lower volume two weeks before a promotion. Lead 1 is about 0.
The current-week coefficients are large and negative (strong promo response, as in Phase 4).

### Placebo (lead 3, not in the model)

| | lead-3 placebo (Phase 6) | lead-1 placebo (Phase 4 M2) |
|---|---|---|
| inverse-variance-weighted mean | **0.151** (se 0.015) | 0.373 |
| median across PPGs | -0.007 | 0.564 |
| significant at 5%, store clusters | 10 / 22 | 17 / 22 |
| significant at 5%, two-way clusters | 6 / 22 | - |

**Honest reading:** adding leads removes most of the anticipation problem. The median PPG now passes. But a
pooled positive effect remains, and 10 PPGs still fail with store clusters. Some timing endogeneity (promos
placed in weeks that were going to be weak or strong) is still in the model. The lift estimates are therefore
**associations conditional on the calendar, not clean causal effects**.

### Out-of-time WAPE vs Phase 4 M2

Same hold-out rows as Phase 4 (each PPG's last 52 observed weeks; cutoff taken from the Phase 4 M2 sample).
Week type is set at chain level: promo, pre (1-2 weeks before), post (1-3 weeks after), other.

| subset | dynamic | Phase 4 M2 |
|---|---|---|
| all | 0.386 | 0.361 |
| promo | 0.372 | 0.353 |
| pre | 0.354 | 0.349 |
| post | 0.415 | 0.398 |
| other | 0.725 | 0.488 |

The dynamic model is **not** better than M2 row by row. Most of the gap comes from Miller High Life 30
(WAPE 1.07 vs 0.63): its series starts at week 197, so it has few training weeks for 13 extra parameters.
Both models carry large level biases for some PPGs in the hold-out year. The "other" subset is small, and few
weeks are free of promos.

## 2. Source of volume

The same dynamic specification is fitted at store x week for (a) the brand family's total volume and (b)
total beer category volume. For level L, the "own index" is the volume-weighted index of the PPGs in L. An
event of PPG p moves that index by `omega_L x i_p`, where omega_L is p's weight share in L at that store-week.

For each event, sum over its promo weeks:

```
gain_PPG = sum V_p   (1 - exp(-b0_PPG x i_p))
gain_FAM = sum V_fam (1 - exp(-b0_FAM x omega_fam x i_p))
gain_CAT = sum V_cat (1 - exp(-b0_CAT x omega_cat x i_p))

category incremental share = gain_CAT / gain_PPG
switched share             = (gain_FAM - gain_CAT) / gain_PPG    (taken from other brand families)
cannibalised share         = (gain_PPG - gain_FAM) / gain_PPG    (taken from the PPG's own family)
```

The three shares add to 1 by construction and are applied to the event's **net** lift.

**Assumptions:**
- The family and category responses to one PPG's promo are the response to their own index moved by that
  PPG's share. The same elasticity applies whichever member of the group is promoted.
- The current-week coefficient carries the split (the primary version, as specified). Dips are attributed in
  the same proportions.
- Family and category models control for the rest of the category's promo activity through the intensity
  terms. Category-wide events, though, are planned together with the PPG's own events.
- **Nothing forces the shares into [0, 1], and they are not clipped.** A share above 1 or below 0 means the
  three levels' estimated responses are inconsistent for that event.

### Results (price events, net-lift weighted)

| version | category incremental | switched | cannibalised |
|---|---|---|---|
| **current week (primary)** | **0.945** | **0.036** | **0.019** |
| window (each level's full lead/lag effect) | 0.697 | 0.696 | -0.393 |
| direct cross-check regressions | 1.024 | 0.323 | -0.347 |

| top-6 PPG by promo revenue | category | switched | cannibalised |
|---|---|---|---|
| Miller Genuine Draft 24 | 0.752 | 0.012 | 0.236 |
| Miller Lite 24 | 0.848 | 0.012 | 0.140 |
| Miller Genuine Draft 12 | 1.113 | -0.038 | -0.075 |
| Miller Lite 12 | 1.369 | -0.033 | -0.336 |
| Miller Genuine Draft 6 | 1.072 | -0.013 | -0.059 |
| Miller Lite 6 | 1.259 | -0.010 | -0.249 |

Price events with a share outside [0, 1]: 372 (category), 406 (switched) and 286 (cannibalised) of 812.

**Why the split is unreliable:**
1. Shares above 1 (category grows by more than the PPG) and negative cannibalisation (the family gains more
   than the PPG) are not plausible substitution patterns. They are the same artefact Phase 4 found: brand
   families and the category run coordinated events, so the family and category models pick up the joint
   calendar, not one PPG's promotion.
2. The window version and the direct cross-check (regress siblings' and other families' volume on this PPG's
   index terms) disagree strongly with the primary version, and with each other. Per-PPG direct shares range
   to +-10.
3. The category model's own coefficients show the timing problem: current -3.61, lag 2 +1.39.

The share of lift that is new to the category is most likely **overstated**. These shares should not feed the
optimiser (Phase 7) without informative priors from the hierarchical model (Phase 5).

## 3. Events and money

**Event** = PPG x run of consecutive chain promo weeks. A gap (week not observed for the PPG) or an
observed non-promo week ends the event. 855 events: 812 **price events** (depth >= 5%) and 43 flag-only
events (depth < 5%, kept in the parquet, excluded from headline numbers). Depth = 1 - exp(volume-weighted mean
chain log index over the promo weeks).

**Counterfactual**: the event's price index is set to 0 in its promo weeks, and only there. For every
store-week row in the window (2 pre weeks + promo weeks + 3 post weeks) the model's log effect is
`delta = sum_k b_k x index(week - k)` if week - k is a promo week of this event, else 0. The counterfactual
volume is `V_cf = V_obs x exp(-delta)`. It keeps everything else, including the row's residual, so no fixed
effect or smearing is needed.

```
gross lift   = sum_promo V - V_cf          baseline = sum_promo V_cf
pre dip      = sum_{-2..-1} V_cf - V       post dip = sum_{+1..+3} V_cf - V
net lift     = gross - pre dip - post dip
```

**Money** is the retailer's P&L per 12-oz equivalent. P = regular price, p = shelf price, d = P - p,
c = unit cost, f = brewer funding share of the discount.

```
promo revenue           = sum_promo V p
baseline revenue        = sum_promo V_cf P
subsidised volume cost  = sum_promo d V_cf     (discount given on volume that would have sold anyway)
incremental GP          = sum_promo [V (p - c + f d) - V_cf (P - c)] + sum_dips (V - V_cf)(p - c)
retailer promo spend    = (1 - f) x sum_promo d V
ROI                     = incremental GP / retailer promo spend     (undefined at f = 1: no spend)
is_profitable           = incremental GP > 0
```

**Deviation from the brief:** the brief's "spend = discount x total promo volume x funding share" gives zero
spend at f = 0. Here f is the **brewer's** share, the analysis takes the retailer's view, and the retailer's
spend is the part it pays itself: (1 - f). At f = 0.5 the two readings coincide.

**Cost scenarios** (Phase 3 decision):
- **base** = the store x PPG median implied unit cost over the prior 8 non-promo weeks (strictly before the
  week; before the first such week, the series' non-promo median).
- **alt** = reported AAC cost (price x (1 - margin)).
- Where one is missing, the other fills it.

A **category-adjusted** GP also charges the regular margin of the volume not new to the category:
net lift x (1 - category share) x the PPG's regular unit margin. In this measure **the category share is
clipped to [0, 1]**, explicitly, so that a share above 1 does not credit profit. The raw shares in the parquet
are unclipped.

**Bootstrap**: 200 store-block draws (stores resampled with replacement, one shared draw across the PPG, family
and category models), via per-store X'X / X'y blocks. Event p5 / p50 / p95 for net lift, the three shares,
incremental GP (both versions) and ROI. The bands cover coefficient uncertainty only. The counterfactual
keeps observed residuals.

### Totals (812 price events)

| | |
|---|---|
| promo revenue | $26.0M |
| baseline revenue | $16.5M |
| discount money | $4.08M |
| subsidised volume cost | $1.99M (49% of discount money) |
| gross lift / baseline | 78% |
| pre dip / gross, post dip / gross | 5%, 6% |

### Share of events with negative incremental GP

| scenario | PPG P&L | category-adjusted | total incr. GP (PPG P&L) |
|---|---|---|---|
| base cost, f = 0 | 99.8% | 99.9% | -$2.06M |
| base cost, f = 0.5 | 41.7% | 55.7% | -$0.02M |
| base cost, f = 1 | 0.1% | 0.1% | +$2.02M |
| alt cost, f = 0 | 99.6% | 99.8% | |
| alt cost, f = 0.5 | 36.7% | 49.4% | +$0.20M |
| alt cost, f = 1 | 0.6% | 0.6% | |

The two cost scenarios lead to the same conclusion. Funding matters far more than the cost definition: whether
the brewer funds the discount decides whether a promotion pays.

### ROI by PPG (base cost, f = 0.5, median event)

| top 5 | ROI | bottom 5 | ROI |
|---|---|---|---|
| Miller Genuine Draft 6 | 0.70 | Miller High Life 30 | -0.66 |
| O'Doul's 6 | 0.51 | Budweiser Light 24 | -0.50 |
| Augsburger 6 | 0.32 | Budweiser 24 | -0.42 |
| Budweiser 12 | 0.31 | Miller Lite 24 | -0.39 |
| Budweiser 6 | 0.31 | Miller Genuine Draft 24 | -0.32 |

## 4. Backtest (hold-out event windows)

Hold-out events start at least 2 weeks after the PPG's cutoff (so the whole window is in the hold-out). Each
window is 2 pre weeks + promo weeks + 3 post weeks; volume is summed over the window's store-week rows.

- **Dynamic model**: trained on weeks before the cutoff; prediction = exp(store FE + x b) x Duan smearing,
  using the actual hold-out prices and calendar.
- **Phase 4 M2**: refitted on the same training weeks.
- **Rule of thumb**: this PPG's historical average chain lift in the same depth bucket (training events:
  promo-week chain volume / mean of the last 8 non-promo chain weeks - 1) x the store's recent 8-week non-promo
  baseline. Pre and post weeks get the baseline (no dips).
  - Depth buckets: 5-10, 10-15, 15-20, 20-30, 30%+.
  - Fallbacks: PPG x bucket -> PPG -> bucket.

| method | events | WAPE | bias | events closer than rule of thumb |
|---|---|---|---|---|
| dynamic model | 199 | 0.178 | -0.049 | 100 |
| Phase 4 M2 | 199 | 0.175 | -0.095 | 106 |
| rule of thumb | 199 | 0.237 | -0.060 | - |

**Verdict:** the dynamic model beats the rule of thumb in aggregate: a quarter less window error. That is
enough to prefer it for total-volume planning. But it is closer than the rule of thumb in only half of
individual events, and it does not beat Phase 4 M2. Its value is the dip and source-of-volume structure, not
better forecasts.

## 5. Depth curves

Standard isolated event per PPG:
- length = median event length;
- weekly baseline = recent events' counterfactual baseline per promo week (some PPGs have no clean non-promo
  weeks in their last year);
- P and c = volume-weighted over recent non-promo rows;
- base cost, f = 0.5;
- depths 5% to 40% in 5-point steps;
- dips via the lead and lag coefficients;
- bootstrap bands from the same 200 draws.

The model is constant-elasticity in the index, so volume scales as (1 - d)^b with b around -5. **Beyond the
deepest depth a PPG has actually run, the curve is extrapolation** (dashed in the chart). The table therefore
also gives the best depth within the observed range.

| PPG | profit-max depth | best within observed range | median depth run | deepest run | max profit / event |
|---|---|---|---|---|---|
| Miller Lite 24 | every depth loses | - | 8.3% | 15.4% | -$721 (at 5%) |
| Miller Genuine Draft 24 | every depth loses | - | 8.4% | 18.3% | -$652 |
| Budweiser 24 | every depth loses | - | 8.3% | 16.5% | -$175 |
| Miller High Life 30 | every depth loses | - | 8.3% | 15.1% | -$153 |
| Budweiser Light 24 | every depth loses | - | 8.3% | 16.5% | -$106 |
| Miller Lite 12 | every depth loses | - | 15.0% | 23.1% | -$100 |
| Michelob Golden Draft 24 | every depth loses | - | 8.3% | 16.6% | -$52 |
| Old Style 6 | every depth loses | - | 10.6% | 16.9% | -$8 |
| Miller Sharp's 6 | every depth loses | - | 20.0% | 21.1% | -$6 |
| Heineken 12 | 10% | 10% | 18.9% | 28.4% | $65 |
| Old Style 12 | 15% | 15% | 18.2% | 32.7% | $277 |
| O'Doul's 6 | 35% | 25% | 18.0% | 25.0% | $439 |
| Miller Lite 6 | 20% | 20% | 13.3% | 20.4% | $469 |
| Budweiser 6 | 30% | 15% | 11.2% | 15.6% | $762 |
| Samuel Adams 6 | 20% | 15% | 10.7% | 19.7% | $780 |
| Heineken 6 | 25% | 20% | 20.6% | 23.1% | $849 |
| Budweiser 12 | 30% | 25% | 15.2% | 26.9% | $1,293 |
| Corona 6 | 30% | 25% | 20.4% | 28.4% | $1,331 |
| Miller Genuine Draft 12 | 25% | 20% | 15.4% | 22.3% | $1,411 |
| Beck's 6 | 30% | 20% | 19.6% | 21.6% | $1,443 |
| Augsburger 6 | 40% | 25% | 19.0% | 25.1% | $2,176 |
| Miller Genuine Draft 6 | 30% | 20% | 13.8% | 20.3% | $2,510 |

"Every depth loses" = the curve is negative from 5% to 40%; the shallowest grid depth (5%) loses least.

**Reading:**
- For most profitable PPGs the curve keeps rising up to the deepest depth actually run. Deeper may pay, but the
  data cannot show it.
- Two PPGs (Old Style 12, Heineken 12) are run deeper than their profit maximum.
- The large 24-packs lose money at every depth with 50% funding.

## Assumptions (complete list)

1. Chain promo week = at least 50% of the PPG's selling stores on promo (Phase 3 promo definition per store).
2. Leads and lags use the chain index; the current week uses the store index.
3. Intensities and family/category indices use fixed volume weights (mean weekly chain volume per PPG).
4. Post-week-317 dummy for the domestic-brand break; PPG-specific trend.
5. Rows whose lag window falls on a missing week are dropped (listwise); events are not bridged across gaps.
6. Minimum data rule from Phase 4 (20 stores, 52 weeks).
7. Counterfactual keeps the observed residual; index set to 0 only in the event's own promo weeks.
8. Retailer perspective. f = brewer funding share; retailer spend = (1 - f) x d x promo volume.
9. Base cost = prior-8-non-promo-week median implied cost per store x PPG. Alt = reported AAC. Each fills the
   other's gaps.
10. Source-of-volume split uses current-week coefficients and is applied to net lift. The shares are not
    clipped. The category-adjusted GP clips the category share to [0, 1] and values lost volume at the PPG's
    regular unit margin.
11. Flag-only events (depth < 5%) are excluded from headline numbers.
12. Depth curves: median event length, isolated event, baseline from the event counterfactual,
    constant-elasticity extrapolation beyond observed depths.
13. Rule of thumb: depth buckets and fallbacks as above; store baseline = last 8 non-promo observed weeks.
14. Hold-out cutoff = Phase 4 per-PPG cutoff. M2 is refitted on training weeks only.
15. Bootstrap: store blocks, shared draws across levels, coefficient uncertainty only.

## Limitations

- Promo timing is still partly endogenous: the lead-3 placebo fails for 10 of 22 PPGs. The lifts are
  conditional associations.
- The source-of-volume split is not identified with this design (section 2).
- Costs come from DFF's reported AAC margins. Trade funding is not observed, so f is a scenario.
- Store-level effects of feature and display are not separable from price (the sale flag is inconsistent,
  manual p. 10).

*Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth School of
Business, for academic research only.*
