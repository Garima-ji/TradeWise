# Warehouse migration: DuckDB -> PostgreSQL

`python -m tradewise.migrate` moves the dbt marts from the DuckDB warehouse into PostgreSQL one **cohort**
at a time. A cohort goes live only after every table in it passes a source-vs-target validation; otherwise
nothing changes in the live tables and the report says what failed. Code: `src/tradewise/migrate/`.
Tests: `tests/test_migrate.py`.

## Cohorts

| cohort | tables | depends on |
|---|---|---|
| `dimensions` | dim_date, dim_store, dim_product | - |
| `facts` | fact_sales_weekly, fact_store_traffic_weekly | dimensions |
| `modelling` | ppg_modelling_set, panel_ppg_store_week, panel_ppg_store_week_v2 | dimensions |

A cohort is refused (BLOCKED) until the cohorts it depends on are live in the target, because its
relationships tests check against them.

## One run

```
plan      read source schemas, map DuckDB -> PostgreSQL types, check dependencies   (--dry-run stops here)
load      COPY each table in batches into <table>__incoming                         (live tables untouched)
validate  source vs target, per table (below)
sign-off  all tables PASS  -> whole cohort goes live in ONE transaction, previous version kept
          any table FAIL   -> nothing goes live; incoming tables kept for inspection
report    data/migration/<run_id>/signoff.json, signoff.md, run.log.jsonl
```

Promotion adds the primary key (from the dbt unique / unique_combination tests) inside the same transaction,
so a duplicate that got past validation still aborts it.

## Checks

| check | what it compares | catches |
|---|---|---|
| `schema` | column names, order and mapped types | dropped/renamed columns, wrong types |
| `row_count` | `count(*)` | lost or duplicated rows |
| `key` | key columns not null and unique in the target | duplicates, null keys |
| `profile` | per column: non-null count; integer/decimal sum, min, max (exact); double sum (relative tolerance 1e-9), min, max, NaN count; boolean true count; text byte length and min/max (C collation); date min/max | changed, nulled or truncated values |
| `fingerprint` | sum over rows of md5 of every exact-typed column (integers, decimals, text, booleans, dates), computed by each engine | any change in those columns, order-independent |
| `sample_rows` | 200 rows drawn by key from the source (repeatable), compared value by value (doubles to 1e-12) | value-level drift, encoding problems |

32-bit FLOAT columns (PostgreSQL `real`; the store demographics in `dim_store`) are widened to 64-bit on both
sides before profiling and sampling. Without that, PostgreSQL returns `real` as short text (`0.0950895`), ~1e-8
off the stored value, and sums it in 32-bit, so identical data failed validation.
| `data_tests` | the 43 dbt data tests on these models in `dbt/models/marts/_marts.yml`, run on both sides | **regressions**: a test that fails on the target but not the source |

Data-test results: `PASS`; `REGRESSION` (blocks sign-off for error-severity tests); `WARN` (warn-severity test
failing equally on both sides, e.g. `fact_sales_margin_between_minus100_and_100`); `PRE_EXISTING` (error test
already failing on the source, so not caused by the migration); `SKIP` (the test references
`stg_sale_codes`, an ephemeral model that is not in the warehouse).

The CSV bulk load keeps `NULL` and `''` apart (non-null values are quoted), and the tests check commas,
quotes, newlines, non-ASCII text, NaN, -0.0, 1e-12 / 1e15 doubles and DECIMAL columns.

## Runbook

```bat
.venv\Scripts\python.exe -m pip install -e .[migrate]
set TRADEWISE_PG_URL=postgresql://user:password@host:5432/tradewise

:: 1. plan only (no writes)
.venv\Scripts\python.exe -m tradewise.migrate plan --cohort dimensions

:: 2. migrate a cohort, or all three in dependency order (stops at the first one not promoted)
.venv\Scripts\python.exe -m tradewise.migrate run --cohort dimensions
.venv\Scripts\python.exe -m tradewise.migrate run --cohort all

:: 3. sign-off: read data\migration\<run_id>\signoff.md

:: 4. later: re-check the live tables against the source (post-migration audit)
.venv\Scripts\python.exe -m tradewise.migrate validate --cohort facts

:: 5. undo: swap live and previous (run again to roll forward)
.venv\Scripts\python.exe -m tradewise.migrate rollback --cohort facts
.venv\Scripts\python.exe -m tradewise.migrate status
```

Exit codes: `0` promoted / validated / dry run, `1` validation failed (nothing promoted), `2` blocked or error.
Rolling back a cohort that a later-promoted cohort depends on (dimensions after facts went live) is
refused unless `--force`.

Options: `--source` (default `data/processed/warehouse/tradewise.duckdb`), `--schema` (default
`tradewise`), `--batch-size` (default 250,000 rows), `--sample-rows` (default 200), `--out`.

Every run is also recorded in the target table `<schema>._migration_log` (load, validate, promote,
rollback, with details as jsonb). `run.log.jsonl` has one JSON event per batch, table and decision.

### When a run fails

1. `signoff.md` -> Findings lists each FAIL with its detail; `signoff.json` has the mismatched column
   stats, the differing sample rows and the failing tests.
2. The loaded data is still in `<table>__incoming`; query it next to the source.
3. Fix the cause and rerun the cohort: incoming tables are recreated, the live ones were never touched.

## Measured (synthetic data, not Dominick's)

Full-size synthetic warehouse (`python -m tradewise.migrate.synthetic big.duckdb --stores 90 --upcs 800
--weeks 300`, 21.6M fact rows, close to the 21.4M real ones), PostgreSQL 16 on the same 2-vCPU Linux VM:

| cohort | rows | load | validate | promote |
|---|---|---|---|---|
| dimensions | 1.4k | <0.1 s | 0.1 s | <0.1 s |
| facts | 21.6M + 27k | 47 s (~457k rows/s, 87 batches) | 88 s | 30 s (set logged + primary key) |
| modelling | 633k | 1.4 s | 3.4 s | 0.7 s |

All three cohorts PASS end to end in 2 min 51 s. Rerun on the real warehouse for real numbers.

## Tests

`tests/test_migrate.py`: unit tests (type mapping, dbt test parsing, batching, URL masking) plus end-to-end
tests against a real PostgreSQL when `TRADEWISE_TEST_PG_URL` is set (CI sets it). The end-to-end tests
inject one defect at a time into the loaded tables and assert which check catches it and that nothing goes live:

| injected defect | caught by |
|---|---|
| one row deleted | row_count, profile, fingerprint |
| one row duplicated | row_count, key, profile, fingerprint, data_tests |
| a not-null value set to NULL | profile, data_tests (regression) |
| one text value changed (`Évanston` -> `Evanston`) | profile, fingerprint, sample_rows |
| doubles off by 1e-6 relative | profile, sample_rows |
| orphan foreign key | profile, fingerprint, data_tests (relationships) |
| a 32-bit FLOAT value changed | profile, sample_rows |
| column type changed | schema |

Plus: dependency blocking, dry run writes nothing, a failed run leaves the live version untouched,
rollback / roll-forward and the `--force` guard, re-validation of live tables, the CLI and its JSON logs.
