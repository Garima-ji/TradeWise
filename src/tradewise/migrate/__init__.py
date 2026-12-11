"""DuckDB warehouse -> PostgreSQL migration, in cohorts, with validation and sign-off.

Flow for one cohort (python -m tradewise.migrate run --cohort <name>):

  plan      read source schemas, map types, check cohort dependencies          (--dry-run stops here)
  load      copy every table in batches into <table>__incoming                  (live tables untouched)
  validate  source vs target: row counts, schema, keys, column profiles, sampled rows,
            and the dbt data tests from dbt/models/marts/_marts.yml run on both sides (regression)
  sign-off  every table PASS -> all tables of the cohort go live in one transaction (previous kept);
            any FAIL -> nothing goes live, incoming tables are kept for inspection
  report    data/migration/<run_id>/signoff.json + signoff.md + run.log.jsonl

rollback swaps the live and previous versions of a cohort back (again in one transaction).
"""
