# Phase 4 — Demand elasticities, naive vs instrumented (beer)

*Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth School of
Business. Academic use only.*

Notebook: `notebooks/04_elasticities.ipynb` (HTML export: `elasticities.html`). Code: `src/tradewise/elasticity/`.
Coefficients: `data/processed/elasticities.parquet` (one row per PPG × model × spec × term).
Reproduce: `.venv\Scripts\python.exe -m tradewise.elasticity.run` (≈ 45 s) or rebuild the notebook with
`.venv\Scripts\python.exe -I scripts\build_phase4_notebook.py`.

## 1. Method

**Data.** `panel_ppg_store_week_v2`: store × focal PPG × week, observed weeks only (gaps are missing, never
zero). Volume = 12-oz equivalents. Prices are per 12-oz equivalent:
- `log_regular_price`: the backward-looking regular price (Phase 3 `int_price_promo`);
- `log_price_index = log(avg price / regular price) ≤ 0`: the depth of the temporary discount.

**Models** (per focal PPG; FE = store, i.e. store × PPG; SEs clustered by store, two-way store + week reported
alongside in the parquet):

| | regressors |
|---|---|
| M1 naive | log average price |
| M2 | log regular price (base) + log price index (promo) + controls + cross terms |
| M3 | M2 with the prices instrumented |

- **Controls**: log store traffic, holiday dummies (`special_event`), Fourier seasonality (k = 1..3, 52-week
  period), linear trend, `promo_last_week`, `promo_next_week`.
- **Cross terms**: see §3.
- **Instrument sets**:
  - **(a)** Hausman, other-zone: mean log regular price and mean log price of the same PPG in the same week in
    other zones, own zone excluded. Two instruments for two endogenous prices: just-identified.
  - **(b)** 4-week-lagged log implied unit cost. One instrument, so only the regular price is instrumented and
    the price index is treated as exogenous.
  - **(c)** (a) + (b): three instruments for two endogenous prices, so overidentified and Hansen J is
    available.
  - **(d)** experiments: **not available**. Manual p. 3 is the only mention of experiments and names no
    categories, weeks or stores; the beer page (p. 95) has no mention. See `docs/identification_notes.md`.
- **Weak-ID statistic**:
  - two endogenous prices (a, c): the **minimum Sanderson-Windmeijer conditional F** over the two
    (cluster-robust). The Kleibergen-Paap rk Wald F was not computed; SW is the per-regressor analogue.
  - one endogenous price (b): the **Montiel Olea-Pflueger effective F** (pyfixest `IV_Diag`).
- **Other diagnostics**: Hansen J from two-step GMM with a cluster weight matrix (exogenous regressors
  partialled out). **Anderson-Rubin** weak-IV-robust 95% confidence sets, projected per coefficient (grid
  ± 10 SE, 61 points per axis, so the bounds are accurate to about 1/3 SE).
- **Engine.** Our own FE-2SLS (`engine.py`), because pyfixest allows only one endogenous regressor. It matches
  pyfixest to 1e-8 (coefficients) and 1e-6 (SEs) in the tests.
- **Preferred spec rule**:
  - Take the first of **c → a → b** with weak-ID F ≥ 10 and, if overidentified, J p ≥ 0.05.
  - If none passes, the preferred spec is M2, labelled "best available, likely biased". This never happened.
- **Common sample.** Every model and spec for a PPG uses the same rows: listwise deletion over all
  regressors and instruments, and FE singletons dropped.
- **Minimum data.** A PPG is estimated only with ≥ 20 stores (clusters) and ≥ 52 weeks. Three PPGs fail this
  and are **not estimated**:
  - Old Style | 24x12oz: 13 stores;
  - Old Style Light | 24x12oz: 3 stores;
  - Old Style | 30x12oz: 4 stores, 14 weeks, and no within-store regular-price variation.
- **Pooled model.** All 22 estimated PPGs stacked:
  - store × PPG FE and PPG-specific own slopes (44 price slopes);
  - PPG-specific linear trends;
  - common controls, common group indices and a common same-family slope; rivals omitted;
  - M2, plus M3 with instrument set (a) interacted with PPG.

  A first version with one common trend gave **positive** base elasticities for the imports (Samuel Adams
  +8.5, Corona +4.4). Their regular prices and volumes both trended up over the period, so the trends had to
  be PPG-specific.

## 2. Identification argument, in plain English

The worry is that DFF sets prices *knowing* demand. It promotes beer more in holiday weeks: 52% of
holiday-week rows are on promo vs 44% otherwise (Phase 3). Volume in the weeks before a promo was +12% raw. So
a naive regression credits the price cut with the volume a holiday would have produced anyway, and the
elasticity looks too large.

How each tool addresses this:
- **Splitting the price into base and promo (M2)** separates two very different kinds of price change:
  - rare, persistent shifts in the regular price;
  - short, deep, advertised temporary discounts.

  One "price" coefficient (M1) averages these two responses.
- **Controls** absorb the predictable part of the demand timing: holidays, season, trend, store traffic, and
  the weeks either side of a promo.
- **Hausman instruments** use the *same PPG's price in other zones*. That price moves with cost and trade-deal
  shocks common to the chain, but not with a demand shock local to this store.
- **Lagged cost** is a supply-side shifter. The retailer's average acquisition cost four weeks earlier should
  affect today's price, not today's demand.

What the instruments **cannot** do here:
- DFF's **promoted prices are chainwide** (manual p. 19). Regular prices are near-uniform across zones too:
  87.4% of same-UPC same-week prices are identical within a zone vs 86.8% across zones (Phase 3). So the
  other-zone price is almost the own price. That is why the first-stage F statistics run into the thousands.
- They remove only store-specific endogeneity. A **chain-wide** demand shock that coincides with the promo
  calendar (holidays, weather, chain advertising) moves the instrument too. Only the controls deal with it.
- The cost instrument has its own problem. Average acquisition cost falls when DFF forward-buys on a trade
  deal (manual p. 10), and trade deals are tied to promo timing.
  - The overidentification test rejects the combined set (c) at 5% for 10 of 22 PPGs. For those PPGs the two
    instrument sets disagree, and at least one is invalid.
  - The rule then falls back to (a).

Bottom line:
- **The IV estimates are "M2 with store-level shocks removed", not experimental estimates.** Strong
  instruments are not the same as valid instruments.
- Instrumenting moves the base elasticity by only +0.04 on average and the promo elasticity by −0.33. Most of
  the correction comes from the base/promo split and the controls, not from IV.
- The placebo test (§5) shows that timing confounding remains.

## 3. Cross-price terms: what is included and why

The full 24-PPG cross matrix is not estimable PPG by PPG. Promotions run on a common chain calendar, so focal
prices are highly collinear. Each PPG therefore gets a restricted set:

1. **Same brand family (i)**: the mean log price of the other focal PPGs in the same brand family (e.g. Miller
   Lite 24 ← the other Miller PPGs). Cannibalisation inside a family is the most likely substitution and the
   one Phase 6 needs. It is used only if observed in ≥ 70% of the PPG's rows, which drops PPGs without a
   focal sibling.

   Caveat: the coefficient is the response to a *joint* move of all sibling prices. The heatmap repeats it on
   each sibling cell.
2. **Top-3 cross-family rivals (ii)**: focal PPGs of other families that are sold in ≥ 90% of the same
   store-weeks, ranked by:
   - co-occurrence in 5-point bands;
   - then same pack size;
   - then revenue.

   Rivals are chain-level (`int_focal_rivals`). Because co-occurrence ties are common, the 6-packs Beck's and
   Heineken become rivals of Miller 24-packs. Examples:
   - MGD 24 → Beck's 6, Heineken 6, Bud 12;
   - Miller Lite 24 → Beck's 6, Heineken 6, Bud 12;
   - Bud 24 → Miller Lite 6, Miller Lite 24, MGD 24.

   This is a mechanical rule, not a judgement about which brands compete.
3. **Competitor groups (iii)**: the volume-weighted log price index of each of the 8 non-focal groups
   (`dbt/seeds/ppg_competitor_groups.csv`, editable). These capture discounting by the rest of the category.
   Groups enter only as regressors, never as dependent variables. When a group has no sales in a store-week,
   its index is set to 0 (no discount). "Other beer | unassigned" has no PPGs and is dropped.

Cross prices are **not instrumented**. They are controls whose coefficients are reported, not causal
cross-elasticities.

### Competitor groups

| competitor group | PPGs | revenue | % of beer revenue |
|---|---|---|---|
| Other major domestic \| multipack | 56 | $7.28M | 9.3% |
| Other imports | 88 | $5.98M | 7.6% |
| Other major domestic \| small | 67 | $5.13M | 6.5% |
| Other craft/specialty | 67 | $2.68M | 3.4% |
| Other Miller \| multipack | 8 | $2.48M | 3.2% |
| Other Miller \| small | 20 | $2.30M | 2.9% |
| Other domestic value | 47 | $1.93M | 2.5% |
| Other non-alcoholic | 15 | $0.98M | 1.3% |

## 4. Results

### IV diagnostics and preferred specification

| PPG | n | stores | weak-ID F (a) | eff. F (b) | weak-ID F (c) | Hansen J p (c) | preferred |
|---|---|---|---|---|---|---|---|
| Miller Lite \| 24x12oz | 11,747 | 72 | 2,522 | 1,474 | 1,730 | 0.027 | a |
| Miller Genuine Draft \| 24x12oz | 11,802 | 72 | 2,775 | 1,296 | 1,798 | 0.141 | c |
| Miller Genuine Draft \| 12x12oz | 12,520 | 73 | 5,678 | 186 | 3,326 | 0.004 | a |
| Miller Lite \| 12x12oz | 12,462 | 73 | 4,016 | 223 | 2,503 | 0.299 | c |
| Miller Genuine Draft \| 6x12oz | 12,537 | 73 | 300 | 39 | 244 | 0.974 | c |
| Budweiser \| 24x12oz | 10,260 | 61 | 2,292 | 69 | 2,553 | 0.016 | a |
| Miller Lite \| 6x12oz | 12,538 | 73 | 532 | 17 | 390 | 0.000 | a |
| Budweiser \| 12x12oz | 12,350 | 72 | 2,410 | 335 | 1,266 | 0.464 | c |
| Samuel Adams \| 6x12oz | 11,398 | 61 | 16,209 | 821 | 8,270 | 0.000 | a |
| Beck's \| 6x12oz | 15,440 | 71 | 6,935 | 401 | 3,468 | 0.001 | a |
| Budweiser \| 6x12oz | 12,940 | 73 | 441 | 114 | 419 | 0.883 | c |
| Michelob Golden Draft \| 24x12oz | 5,540 | 46 | 237 | 35 | 182 | 0.721 | c |
| Old Style \| 12x12oz | 12,110 | 72 | 5,466 | 1,618 | 4,586 | 0.037 | a |
| Old Style \| 24x12oz | 1,696 | 13 | – | – | – | – | **not estimated** (13 stores, 192 weeks (min 20, 52)) |
| Budweiser Light \| 24x12oz | 7,240 | 48 | 882 | 50 | 1,090 | 0.074 | c |
| Miller High Life \| 30x12oz | 3,728 | 55 | 464 | 54 | 321 | 0.004 | a |
| Heineken \| 6x12oz | 15,071 | 70 | 37,136 | 579 | 28,447 | 0.748 | c |
| Old Style \| 6x12oz | 12,568 | 73 | 1,361 | 1,126 | 1,049 | 0.000 | a |
| Miller Sharp's \| 6x12oz | 11,126 | 72 | 66,841 | 56,825 | 40,576 | 0.569 | c |
| Corona \| 6x12oz | 15,003 | 70 | 124,117 | 189 | 129,596 | 0.006 | a |
| O'Doul's \| 6x12oz | 15,642 | 73 | 7,332 | 1,076 | 3,933 | 0.180 | c |
| Augsburger \| 6x12oz | 10,884 | 68 | 21,555 | 5,575 | 14,014 | 0.731 | c |
| Heineken \| 12x12oz | 3,182 | 23 | 6,290 | 200 | 3,296 | 0.308 | c |
| Old Style Light \| 24x12oz | 196 | 3 | – | – | – | – | **not estimated** (3 stores, 126 weeks (min 20, 52)) |
| Old Style \| 30x12oz | 39 | 4 | – | – | – | – | **not estimated** (4 stores, 14 weeks (min 20, 52)) |

Preferred spec: **c** for 12 PPGs, **a** for 10 (c rejected by J), and **M2 for none**.
- Weakest first stages: spec (b) for Miller Lite 6 (F = 17) and Michelob 24 (35).
- Every spec (a) and (c) has F ≥ 182.

### Own elasticities (preferred = M3 by the rule; 95% CI clustered by store; AR = Anderson-Rubin set)

| PPG | pref. | M1 [95% CI] | M2 base | M2 promo | pref. base [95% CI] | base AR set | pref. promo [95% CI] | promo AR set | weak-ID F | J p |
|---|---|---|---|---|---|---|---|---|---|---|
| Miller Lite \| 24x12oz | M3(a) | -4.31 [-4.60, -4.01] | -3.36 | -5.26 | **-2.35** [-3.02, -1.68] | [-3.15, -1.55] | **-5.28** [-5.58, -4.97] | [-5.64, -4.92] | 2,522 |  |
| Miller Genuine Draft \| 24x12oz | M3(c) | -5.30 [-5.60, -5.00] | -4.02 | -6.30 | **-3.28** [-3.87, -2.69] | [-3.98, -2.58] | **-6.42** [-6.73, -6.11] | [-6.68, -5.99] | 1,798 | 0.14 |
| Miller Genuine Draft \| 12x12oz | M3(a) | -3.90 [-4.06, -3.74] | -3.76 | -4.37 | **-5.14** [-5.93, -4.36] | [-6.08, -4.21] | **-4.59** [-4.75, -4.43] | [-4.78, -4.40] | 5,678 |  |
| Miller Lite \| 12x12oz | M3(c) | -3.26 [-3.44, -3.08] | -3.61 | -3.53 | **-4.75** [-5.55, -3.95] | [-5.56, -3.66] | **-3.66** [-3.85, -3.47] | [-3.88, -3.40] | 2,503 | 0.30 |
| Miller Genuine Draft \| 6x12oz | M3(c) | -4.96 [-5.17, -4.75] | -3.53 | -4.14 | **-3.58** [-4.35, -2.80] | [-4.63, -2.52] | **-4.46** [-4.69, -4.23] | [-4.77, -4.14] | 244 | 0.97 |
| Budweiser \| 24x12oz | M3(a) | -4.19 [-4.56, -3.82] | -3.42 | -5.44 | **-1.39** [-2.30, -0.49] | [-2.47, -0.32] | **-5.71** [-6.12, -5.29] | [-6.20, -5.21] | 2,292 |  |
| Miller Lite \| 6x12oz | M3(a) | -4.27 [-4.48, -4.06] | -2.78 | -3.58 | **-3.28** [-4.04, -2.53] | [-4.18, -2.38] | **-4.06** [-4.31, -3.81] | [-4.35, -3.76] | 532 |  |
| Budweiser \| 12x12oz | M3(c) | -3.51 [-3.71, -3.31] | -4.19 | -3.34 | **-5.43** [-6.45, -4.41] | [-6.82, -4.04] | **-3.63** [-3.85, -3.40] | [-3.89, -3.33] | 1,266 | 0.46 |
| Samuel Adams \| 6x12oz | M3(a) | -2.51 [-2.85, -2.18] | -2.88 | -5.33 | **-4.50** [-5.74, -3.27] | [-5.97, -3.03] | **-5.51** [-5.79, -5.23] | [-5.84, -5.17] | 16,209 |  |
| Beck's \| 6x12oz | M3(a) | -5.26 [-5.45, -5.06] | -4.63 | -5.93 | **-3.73** [-4.59, -2.87] | [-4.76, -2.71] | **-6.25** [-6.45, -6.06] | [-6.49, -6.02] | 6,935 |  |
| Budweiser \| 6x12oz | M3(c) | -3.45 [-3.75, -3.16] | -1.89 | -3.50 | **-2.03** [-2.96, -1.10] | [-3.14, -0.92] | **-4.11** [-4.40, -3.82] | [-4.50, -3.72] | 419 | 0.88 |
| Michelob Golden Draft \| 24x12oz | M3(c) | -6.70 [-7.13, -6.27] | -5.03 | -7.37 | **-5.98** [-7.59, -4.37] | [-8.45, -4.06] | **-9.46** [-10.70, -8.22] | [-11.36, -7.98] | 182 | 0.72 |
| Old Style \| 12x12oz | M3(a) | -3.46 [-3.72, -3.19] | -6.69 | -3.65 | **-7.71** [-8.64, -6.79] | [-8.81, -6.62] | **-3.98** [-4.18, -3.79] | [-4.22, -3.75] | 5,466 |  |
| Budweiser Light \| 24x12oz | M3(c) | -3.57 [-4.02, -3.13] | -2.39 | -5.00 | **0.13** [-1.40, 1.66] | [-1.69, 1.17] | **-5.55** [-6.09, -5.01] | [-6.01, -5.00] | 1,090 | 0.07 |
| Miller High Life \| 30x12oz | M3(a) | -3.98 [-4.52, -3.44] | -4.20 | -3.35 | **-3.03** [-4.51, -1.55] | [-4.79, -1.27] | **-3.07** [-3.68, -2.46] | [-3.80, -2.35] | 464 |  |
| Heineken \| 6x12oz | M3(c) | -3.56 [-3.80, -3.33] | -0.39 | -4.89 | **-0.08** [-0.76, 0.61] | [-0.90, 0.86] | **-5.09** [-5.35, -4.82] | [-5.45, -4.72] | 28,447 | 0.75 |
| Old Style \| 6x12oz | M3(a) | -3.16 [-3.47, -2.85] | -3.14 | -3.49 | **-3.18** [-3.89, -2.47] | [-4.03, -2.34] | **-4.12** [-4.39, -3.84] | [-4.44, -3.79] | 1,361 |  |
| Miller Sharp's \| 6x12oz | M3(c) | -2.03 [-2.21, -1.86] | -2.07 | -3.66 | **-2.06** [-2.32, -1.80] | [-2.42, -1.75] | **-3.80** [-4.03, -3.58] | [-4.07, -3.50] | 40,576 | 0.57 |
| Corona \| 6x12oz | M3(a) | -3.18 [-3.36, -2.99] | -1.50 | -3.44 | **-1.55** [-2.29, -0.81] | [-2.43, -0.67] | **-3.50** [-3.67, -3.33] | [-3.71, -3.30] | 124,117 |  |
| O'Doul's \| 6x12oz | M3(c) | -3.42 [-3.58, -3.25] | -2.42 | -3.11 | **-1.98** [-2.99, -0.97] | [-2.84, -0.61] | **-3.22** [-3.37, -3.07] | [-3.37, -3.04] | 3,933 | 0.18 |
| Augsburger \| 6x12oz | M3(c) | -4.73 [-4.94, -4.52] | -4.45 | -4.93 | **-4.42** [-5.08, -3.76] | [-5.31, -3.64] | **-5.07** [-5.30, -4.83] | [-5.38, -4.75] | 14,014 | 0.73 |
| Heineken \| 12x12oz | M3(c) | -4.74 [-5.23, -4.25] | -3.25 | -5.11 | **-3.34** [-4.73, -1.95] | [-4.52, -1.45] | **-5.44** [-5.97, -4.90] | [-5.98, -4.70] | 3,296 | 0.31 |

Chart: `own_elasticities.png` (headline), `base_vs_promo.png`, `cross_elasticity_heatmap.png`.

**Summary**
- **Promo** elasticities (preferred): mean **−4.82**, range −3.07 (Miller High Life 30) to −9.46 (Michelob
  Golden Draft 24). All 22 are significantly negative, and AR sets are tight because the instruments are
  strong.
- **Base** elasticities (preferred): mean **−3.30**, range +0.13 to −7.71.
  - Budweiser Light 24 (+0.13) and Heineken 6 (−0.08) are not distinguishable from 0. For these two the
    regular price barely varies within store, given the trend.
  - Old Style 12 (−7.71) is implausibly elastic.
- **|promo| > |base|** for 18 of 22 PPGs, consistent with deal-sensitive, stockpiling demand.
- **Two-way (store, week) clustering** inflates SEs by a median 1.65× (base) and 1.70× (promo).
  - Under two-way clustering, the base CIs of Budweiser Light 24 and Heineken 6 include 0 (as before).
  - Every other own elasticity stays significant.
- **Magnitudes** of −3 to −6 are large. They are typical for brand-pack, store-week scanner data, where a
  promo also steals volume from other weeks and other stores. Read them as **short-run, store-level**
  responses, not category or long-run elasticities.

### Average naive bias (M1 vs preferred)

M1 fits one price, which mixes base and promo responses:
- M1 mean −3.98 vs preferred promo −4.82: **M1 understates the promo elasticity by 0.84 on average**
  (in 18 of 22 PPGs).
- M1 vs preferred base −3.30: **M1 overstates the base elasticity by 0.67** on average (median 1.18; in 15 of
  22 PPGs).
- Instrumenting adds little on top of M2:
  - preferred − M2 = +0.04 (base) and −0.33 (promo);
  - so the M2 → M3 correction makes promo elasticities slightly *more* negative, not less.

### Pooled model

All own elasticities are negative in pooled M2 and in pooled M3(a).
- The PPG-specific values are close to the per-PPG fits for most PPGs.
- |promo| ≤ |base| for 4 PPGs (M2) and 5 PPGs (M3).
- Common same-family coefficient: **+0.84** (SE 0.04).
- Competitor-group indices are mostly positive, as expected: a deeper competitor discount lowers own volume.
  The largest are value (+0.20) and domestic multipack (+0.19).
- Holiday effects (log points): Thanksgiving +0.27, 4th of July +0.25, Memorial Day +0.19, Labor Day +0.18.

## 5. Validation

### Out-of-time WAPE on volume (hold-out = each PPG's last 52 observed weeks; volume-weighted over 22 PPGs)

| model | all weeks | promo weeks | non-promo weeks |
|---|---|---|---|
| baseline | 0.557 | 0.480 | 0.742 |
| M1 | 0.425 | 0.415 | 0.447 |
| M2 | 0.359 | 0.352 | 0.378 |
| M3 preferred | 0.363 | 0.357 | 0.377 |

- Baseline = store × PPG × week-of-year mean in the training weeks (store mean where that week-of-year is
  missing).
- The models refit on training weeks only and predict with store FE from training plus Duan smearing.
- **The hold-out is per PPG** because of a data break: the major domestic brands disappear from the beer file
  after **week 317** (1995-10-05..10-11, manual p. 26).
  - Miller revenue falls from $3.15M to $0.07M between weeks 300-317 and 318-335.
  - Old Style, Budweiser, Michelob and Busch go to zero.
  - Distinct beer UPCs fall from 413 to 234, while imports and craft continue to week 399.
  - The manual does not explain this.
  - So for 16 of 22 PPGs the hold-out is weeks 250/251–317. This includes Miller Sharp's, which loses its
    post-317 rows in listwise deletion because its same-family price is missing once the other Miller PPGs
    stop. The 6 import/craft PPGs use weeks 347–399.
- Both price models beat the seasonal baseline overall: by 0.20 WAPE, and most strongly in non-promo weeks,
  where the baseline does not know the price.
- The base/promo split (M2) beats one price (M1) by 0.07.
- **IV does not improve forecasts** (0.363 vs 0.359 for M2). That is expected: IV trades fit for bias
  reduction.
- M2 beats the baseline in 20 of 22 PPGs.

### Placebo: next week's own price index added to M2

| variant | pooled coef | SE (store) | 95% CI (two-way) | per-PPG median | PPGs significant (of 22) |
|---|---|---|---|---|---|
| all controls | +0.338 | 0.027 | [0.206, 0.469] | +0.56 | 17 |
| without promo_next_week | +0.104 | 0.015 | [0.005, 0.202] | +0.14 | 15 |

**The placebo fails.** Next week's price index should have no effect on this week's volume, but its pooled
coefficient is **+0.34**, significant even with two-way clustering.

The sign means that when next week's promo is deeper (index lower), this week's volume is lower. Possible
reasons:
- shoppers postpone purchases ahead of known or advertised promotions;
- the promo calendar is correlated with chain-wide demand that the controls miss.

Most of the effect sits in the *depth* of next week's promo given that there is one. Dropping the
`promo_next_week` control shrinks it to +0.10.

Consequence:
- Contemporaneous elasticities partly absorb intertemporal substitution, so they are not clean causal
  effects.
- Phase 5/6 should model leads and lags of the price index explicitly (pull-forward and anticipation)
  instead of treating each week as independent.

## 6. Sanity checks — every violation (preferred model; M2 also listed for the |promo| vs |base| check)

| PPG | model | violation | term | value | significant |
|---|---|---|---|---|---|
| Beck's \| 6x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_3_log_price | -0.13 | yes |
| Budweiser Light \| 24x12oz | M3(c) [preferred] | own elasticity not negative | log_regular_price | 0.13 | no |
| Budweiser Light \| 24x12oz | M3(c) [preferred] | same-family cross elasticity not positive | xp_same_family_log_price | -0.41 | no |
| Budweiser Light \| 24x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.22 | yes |
| Budweiser \| 12x12oz | M2 | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 0.85 |  |
| Budweiser \| 12x12oz | M3(c) [preferred] | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 1.80 |  |
| Budweiser \| 12x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_imports_log_price_index | -0.33 | yes |
| Budweiser \| 24x12oz | M3(a) [preferred] | same-family cross elasticity not positive | xp_same_family_log_price | -0.65 | yes |
| Budweiser \| 24x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_miller_small_log_price_index | -0.30 | yes |
| Budweiser \| 24x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_non_alcoholic_log_price_index | -0.30 | yes |
| Corona \| 6x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_3_log_price | -0.12 | yes |
| Heineken \| 12x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_craft_log_price_index | -0.41 | yes |
| Heineken \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_craft_log_price_index | -0.26 | yes |
| Michelob Golden Draft \| 24x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_domestic_small_log_price_index | -0.77 | yes |
| Michelob Golden Draft \| 24x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_craft_log_price_index | -0.20 | yes |
| Miller Genuine Draft \| 12x12oz | M3(a) [preferred] | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 0.55 |  |
| Miller Genuine Draft \| 12x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.16 | yes |
| Miller Genuine Draft \| 12x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_3_log_price | -0.19 | yes |
| Miller Genuine Draft \| 12x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_non_alcoholic_log_price_index | -0.28 | yes |
| Miller Genuine Draft \| 24x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.40 | yes |
| Miller Genuine Draft \| 24x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_2_log_price | -0.24 | yes |
| Miller Genuine Draft \| 24x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_3_log_price | -0.44 | yes |
| Miller Genuine Draft \| 24x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_miller_small_log_price_index | -0.16 | yes |
| Miller Genuine Draft \| 24x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_imports_log_price_index | -0.14 | yes |
| Miller Genuine Draft \| 24x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_craft_log_price_index | -0.13 | yes |
| Miller Genuine Draft \| 24x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_non_alcoholic_log_price_index | -0.29 | yes |
| Miller Genuine Draft \| 6x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.11 | yes |
| Miller Genuine Draft \| 6x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_2_log_price | -0.13 | yes |
| Miller High Life \| 30x12oz | M2 | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 0.85 |  |
| Miller High Life \| 30x12oz | M3(a) [preferred] | same-family cross elasticity not positive | xp_same_family_log_price | -1.41 | yes |
| Miller High Life \| 30x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_2_log_price | -0.60 | yes |
| Miller Lite \| 12x12oz | M2 | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 0.08 |  |
| Miller Lite \| 12x12oz | M3(c) [preferred] | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 1.09 |  |
| Miller Lite \| 12x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_3_log_price | -0.18 | yes |
| Miller Lite \| 12x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_non_alcoholic_log_price_index | -0.23 | yes |
| Miller Lite \| 24x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.36 | yes |
| Miller Lite \| 24x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_2_log_price | -0.17 | yes |
| Miller Lite \| 24x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_3_log_price | -0.31 | yes |
| Miller Lite \| 24x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_domestic_small_log_price_index | -0.22 | yes |
| Miller Lite \| 24x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_non_alcoholic_log_price_index | -0.17 | yes |
| Miller Lite \| 6x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.19 | yes |
| Miller Sharp's \| 6x12oz | M3(c) [preferred] | same-family cross elasticity not positive | xp_same_family_log_price | -0.42 | yes |
| Miller Sharp's \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_domestic_multipack_log_price_index | -0.30 | yes |
| Miller Sharp's \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_value_log_price_index | -0.62 | yes |
| Miller Sharp's \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_craft_log_price_index | -0.31 | yes |
| O'Doul's \| 6x12oz | M3(c) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.44 | yes |
| O'Doul's \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_miller_small_log_price_index | -0.29 | yes |
| O'Doul's \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_miller_multipack_log_price_index | -0.47 | yes |
| O'Doul's \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_domestic_multipack_log_price_index | -0.59 | yes |
| O'Doul's \| 6x12oz | M3(c) [preferred] | competitor-group index coefficient significantly negative | cg_craft_log_price_index | -0.27 | yes |
| Old Style \| 12x12oz | M2 | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 3.04 |  |
| Old Style \| 12x12oz | M3(a) [preferred] | \|promo\| <= \|base\| | log_price_index vs log_regular_price | 3.73 |  |
| Old Style \| 12x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_imports_log_price_index | -0.29 | yes |
| Old Style \| 6x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_miller_small_log_price_index | -0.25 | yes |
| Old Style \| 6x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_imports_log_price_index | -0.20 | yes |
| Samuel Adams \| 6x12oz | M3(a) [preferred] | rival cross elasticity significantly negative | xp_rival_1_log_price | -0.20 | yes |
| Samuel Adams \| 6x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_value_log_price_index | -0.39 | yes |
| Samuel Adams \| 6x12oz | M3(a) [preferred] | competitor-group index coefficient significantly negative | cg_non_alcoholic_log_price_index | -0.24 | yes |

Summary of the 58 flags:
- **Own elasticity ≥ 0**: 1 (Budweiser Light 24 base, +0.13, not significant).
- **|promo| ≤ |base|**: 4 PPGs under the preferred model (Budweiser 12, MGD 12, Miller Lite 12, Old Style 12)
  and 4 under M2. Mostly 12-packs, whose regular-price changes may coincide with pack-price restructuring
  rather than a demand response.
- **Same-family cross ≤ 0**: 4. Three are significant:
  - Budweiser 24: −0.65;
  - Miller High Life 30: −1.41. Its "family" is the other Miller PPGs (Lite, MGD, Sharp's), which are
    different sub-brands;
  - Miller Sharp's 6: −0.42. Sharp's is non-alcoholic ("N/A" in its UPC descriptions) but sits in the
    Miller family.

  The 4th is Budweiser Light 24 (−0.41, not significant).
- **Rival cross elasticity significantly < 0**: 18 terms across 12 PPGs.
- **Competitor-group index coefficient significantly < 0**: 27 terms across 14 PPGs. A deeper competitor discount is
  associated with *higher* own volume.

The last two are complements-like signs, which are implausible for beer. The most likely explanation is
promo co-scheduling: rival and group prices are not instrumented, and DFF runs category events in which
several brands are discounted together while the category's traffic rises. These cross coefficients should not
be used as substitution parameters until Phase 5 pools them with sign-informed priors.

## 7. Limitations

- **Instrument validity, not strength, is the binding problem** (§2). Treat M3 as a robustness check on M2,
  not as a causal gold standard.
- **Dynamics are missing** (placebo, §5). Elasticities mix within-week response with intertemporal shifting.
- **Cross terms** are restricted by design (§3) and not instrumented. Their signs are often wrong (§6).
- **Week-317 break**: domestic PPGs have no data after 1995-10; the manual gives no explanation. Elasticities
  for those PPGs come from 1989-1995 only.
- **Not estimated**: Old Style 24, Old Style Light 24 and Old Style 30 (too few stores). Phase 5 can borrow
  strength for them hierarchically.
- **Inference details**:
  - Kleibergen-Paap was not computed (the SW conditional F is used for two endogenous prices).
  - AR sets come from a grid of ± 10 SE with 61 points. They are not analytic.
  - Two-way SEs are about 1.7× larger; week-level shocks are common to stores.
- **Functional form**: constant elasticity (log-log), one elasticity per PPG over 1989-1997, and
  volume-weighted price aggregation within a PPG (pack mix shifts within a PPG show up as price variation).
- **Sample**: gaps are missing, never zero (Phase 3). Weeks where a PPG did not sell are not in the data, which
  biases toward the weeks it did sell.
- Everything here remains **raw/associational in the causal sense** until Phase 5+ handles timing and pooling.
