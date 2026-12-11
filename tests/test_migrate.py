"""Migration DuckDB -> PostgreSQL (src/tradewise/migrate).

Unit tests run everywhere. Tests marked `pg` need a PostgreSQL server: set TRADEWISE_TEST_PG_URL
(e.g. postgresql://postgres@localhost:5432/postgres); each test uses its own schema and drops it.
The source is the synthetic warehouse (tradewise.migrate.synthetic), never the Dominick's data.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import duckdb
import pytest

pytest.importorskip("psycopg", reason="install the migrate extra: pip install -e .[migrate]")

from tradewise.migrate import synthetic  # noqa: E402
from tradewise.migrate.__main__ import main as cli  # noqa: E402
from tradewise.migrate.cohorts import COHORTS  # noqa: E402
from tradewise.migrate.datatests import keys_from_tests, load_data_tests  # noqa: E402
from tradewise.migrate.run import EXIT_BLOCKED, EXIT_FAILED, EXIT_OK, rollback_cohort, run_cohort, status  # noqa: E402
from tradewise.migrate.source import Source, qd  # noqa: E402
from tradewise.migrate.target import mask_url  # noqa: E402
from tradewise.migrate.typemap import UnsupportedType, pg_type  # noqa: E402

PG_URL = os.environ.get("TRADEWISE_TEST_PG_URL")
pg = pytest.mark.skipif(not PG_URL, reason="set TRADEWISE_TEST_PG_URL to run the PostgreSQL tests")


# ---- fixtures -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def warehouse(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("wh") / "synthetic.duckdb"
    synthetic.build(path)
    return path


@pytest.fixture
def schema():
    psycopg = pytest.importorskip("psycopg")
    name = "mig_test_" + uuid.uuid4().hex[:8]
    yield name
    with psycopg.connect(PG_URL, autocommit=True) as con:
        con.execute(f'drop schema if exists "{name}" cascade')


def pg_rows(schema: str, query: str, params=None):
    import psycopg
    with psycopg.connect(PG_URL) as con:
        return con.execute(query.replace("{s}", f'"{schema}"'), params).fetchall()


def pg_exec(schema: str, statement: str):
    import psycopg
    with psycopg.connect(PG_URL, autocommit=True) as con:
        con.execute(statement.replace("{s}", f'"{schema}"'))


def migrate(warehouse, schema, cohort, tmp_path, **kw):
    return run_cohort(cohort, warehouse, PG_URL, schema, out_root=tmp_path / "runs", **kw)


def check_table(outcome, table: str) -> list[dict]:
    return next(t for t in outcome.report["tables"] if t["table"] == table)["checks"]


def check(outcome, table: str, name: str) -> dict:
    t = next(t for t in outcome.report["tables"] if t["table"] == table)
    return next(c for c in t["checks"] if c["name"] == name)


# ---- unit tests (no database server) ------------------------------------------------------------
def test_type_mapping():
    assert pg_type("INTEGER") == "integer"
    assert pg_type("UBIGINT") == "numeric(20,0)"          # widened: no unsigned types in PostgreSQL
    assert pg_type("DECIMAL(18,6)") == "numeric(18,6)"
    assert pg_type("TIMESTAMP WITH TIME ZONE") == "timestamptz"
    with pytest.raises(UnsupportedType):
        pg_type("INTEGER[]")


def test_data_tests_and_keys_come_from_marts_yml():
    tests = load_data_tests()
    assert {t.model for t in tests} == {t for c in COHORTS.values() for t in c.tables}
    assert len(tests) == 43
    keys = keys_from_tests(tests)
    assert keys["fact_sales_weekly"] == ("store", "upc", "week_id")
    assert keys["dim_store"] == ("store",)
    # jinja vars from dbt_project.yml are rendered
    exprs = {t.name: t.expression for t in tests if t.kind == "expression_true"}
    assert exprs["ppg_modelling_set_rank_within_cap"] == "revenue_rank <= 25"
    assert "219, 262" in exprs["panel_no_rows_in_missing_beer_weeks"]


def test_synthetic_warehouse_passes_every_error_test(warehouse):
    """The test source must be valid, otherwise regressions could hide behind pre-existing failures."""
    con = duckdb.connect(str(warehouse), read_only=True)
    tables = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
    resolve = lambda t: qd(t) if t in tables else None  # noqa: E731
    for t in load_data_tests():
        q = t.sql(resolve, qd)
        if q is None:
            assert t.to == "stg_sale_codes"           # ephemeral model, not in the warehouse
            continue
        failures = con.execute(q).fetchone()[0]
        if t.severity == "error":
            assert failures == 0, t.name
        else:
            assert failures > 0                        # synthetic data trips the warn test on purpose
    con.close()


def test_batches_are_regrouped_to_batch_size(warehouse):
    src = Source(warehouse)
    cols = src.columns("fact_sales_weekly")
    sizes = [b.num_rows for b in src.batches("fact_sales_weekly", cols, 3000)]
    src.close()
    assert sizes == [3000, 3000, 1200]


def test_mask_url_hides_password():
    assert mask_url("postgresql://me:s3cret@db:5432/x") == "postgresql://me:***@db:5432/x"


# ---- end to end ---------------------------------------------------------------------------------
@pg
def test_all_cohorts_migrate_and_go_live(warehouse, schema, tmp_path):
    for c in ("dimensions", "facts", "modelling"):
        o = migrate(warehouse, schema, c, tmp_path, batch_size=2000)
        assert (o.decision, o.exit_code) == ("PROMOTED", EXIT_OK), o.report.get("reason")
        assert all(t["status"] == "PASS" for t in o.report["tables"])
        assert (o.out_dir / "signoff.json").exists() and (o.out_dir / "signoff.md").exists()
    con = duckdb.connect(str(warehouse), read_only=True)
    for c in COHORTS.values():
        for t in c.tables:
            assert pg_rows(schema, f"select count(*) from {{s}}.{t}")[0][0] == con.execute(f"select count(*) from {t}").fetchone()[0]
    con.close()
    s = status(PG_URL, schema)
    assert all(v["live"] and not v["incoming_pending"] for v in s["cohorts"].values())


@pg
def test_csv_edge_cases_survive_the_copy(warehouse, schema, tmp_path):
    assert migrate(warehouse, schema, "dimensions", tmp_path).exit_code == EXIT_OK
    # '' stays '' and NULL stays NULL
    rows = dict(pg_rows(schema, "select week_id, special_event from {s}.dim_date where week_id in (13, 17, 1)"))
    assert rows == {13: 'Christmas, "Eve" week', 17: "", 1: None}
    store = dict(pg_rows(schema, "select store, address from {s}.dim_store where store = 7"))
    assert store[7] == "12 Main St\nSuite 4"
    cities = {r[0] for r in pg_rows(schema, "select city from {s}.dim_store")}
    assert {"Évanston", 'Oak "Park"', "Chicago, IL", None} <= cities
    nan = pg_rows(schema, "select count(*) from {s}.dim_store where density_tiny = 'NaN'::float8")[0][0]
    assert nan == 1
    assert pg_rows(schema, "select pg_typeof(list_price)::text from {s}.dim_product limit 1")[0][0] == "numeric"


@pg
def test_float32_columns_arrive_bit_for_bit(warehouse, schema, tmp_path):
    """DuckDB FLOAT -> PostgreSQL real keeps every stored value exactly, and validation agrees.
    Regression: PostgreSQL sends real as short text, so comparing without widening failed (1e-8 off)."""
    o = migrate(warehouse, schema, "dimensions", tmp_path)
    assert o.decision == "PROMOTED", o.report.get("reason")
    statuses = {c["name"]: c["status"] for c in check_table(o, "dim_store")}
    assert statuses["profile"] == statuses["sample_rows"] == "PASS"
    con = duckdb.connect(str(warehouse), read_only=True)
    src = con.execute("select store, income::double, age9::double, incsigma::double from dim_store order by store").fetchall()
    con.close()
    tgt = pg_rows(schema, "select store, income::float8, age9::float8, incsigma::float8 from {s}.dim_store order by store")
    assert pg_rows(schema, "select pg_typeof(age9)::text from {s}.dim_store limit 1")[0][0] == "real"
    same = lambda a, b: a == b or (a != a and b != b)  # noqa: E731  (NaN == NaN)
    assert all(same(a, b) for rs, rt in zip(src, tgt, strict=True) for a, b in zip(rs, rt, strict=True))


@pg
def test_missing_dependency_blocks_the_run(warehouse, schema, tmp_path):
    o = migrate(warehouse, schema, "facts", tmp_path)
    assert (o.decision, o.exit_code) == ("BLOCKED", EXIT_BLOCKED)
    assert "dimensions" in o.report["reason"]
    assert pg_rows(schema, "select count(*) from information_schema.tables where table_schema = %s "
                           "and table_name like 'fact%%'", [schema])[0][0] == 0


@pg
def test_dry_run_writes_nothing(warehouse, schema, tmp_path):
    o = migrate(warehouse, schema, "dimensions", tmp_path, dry_run=True)
    assert (o.decision, o.exit_code) == ("DRY_RUN", EXIT_OK)
    assert [t["table"] for t in o.report["plan"]["tables"]] == ["dim_date", "dim_store", "dim_product"]
    tables = pg_rows(schema, "select table_name from information_schema.tables where table_schema = %s", [schema])
    assert [r[0] for r in tables] == ["_migration_log"]


# Each defect is applied to the incoming tables after the load, before validation.
DEFECTS = {
    "row_deleted": ("facts", "delete from {s}.fact_sales_weekly__incoming where ctid = "
                             "(select min(ctid) from {s}.fact_sales_weekly__incoming)",
                    "fact_sales_weekly", {"row_count"}),
    "row_duplicated": ("facts", "insert into {s}.fact_sales_weekly__incoming "
                                "select * from {s}.fact_sales_weekly__incoming limit 1",
                       "fact_sales_weekly", {"row_count", "key"}),
    "value_nulled": ("facts", "update {s}.fact_sales_weekly__incoming set revenue = null where ctid = "
                              "(select min(ctid) from {s}.fact_sales_weekly__incoming)",
                     "fact_sales_weekly", {"profile", "data_tests"}),
    "text_changed": ("dimensions", "update {s}.dim_store__incoming set city = 'Evanston' where city = 'Évanston'",
                     "dim_store", {"profile", "fingerprint"}),
    "float_drift": ("facts", "update {s}.fact_store_traffic_weekly__incoming "
                             "set beer_sales_dollars = beer_sales_dollars * (1 + 1e-6)",
                    "fact_store_traffic_weekly", {"profile", "sample_rows"}),
    "orphan_key": ("facts", "update {s}.fact_sales_weekly__incoming set store = 999 where ctid = "
                            "(select min(ctid) from {s}.fact_sales_weekly__incoming)",
                   "fact_sales_weekly", {"data_tests", "fingerprint"}),
    # incsigma is a 32-bit FLOAT around 2.4e6 (spacing 0.25): +1 is a real, representable change
    "float32_changed": ("dimensions", "update {s}.dim_store__incoming set incsigma = incsigma + 1 where store = 2",
                        "dim_store", {"profile", "sample_rows"}),
    "type_changed": ("dimensions", "alter table {s}.dim_date__incoming alter column week_of_year type text",
                     "dim_date", {"schema"}),
}


@pg
@pytest.mark.parametrize("defect", DEFECTS)
def test_injected_defect_is_caught_and_nothing_goes_live(warehouse, schema, tmp_path, defect):
    cohort, statement, table, expected = DEFECTS[defect]
    if cohort == "facts":
        assert migrate(warehouse, schema, "dimensions", tmp_path).exit_code == EXIT_OK
    o = migrate(warehouse, schema, cohort, tmp_path, before_validate=lambda t: pg_exec(schema, statement))
    assert (o.decision, o.exit_code) == ("NOT_PROMOTED", EXIT_FAILED)
    failed = {c["name"] for t in o.report["tables"] if t["table"] == table for c in t["checks"] if c["status"] == "FAIL"}
    assert expected <= failed, failed
    others = [t["table"] for t in o.report["tables"] if t["table"] != table and t["status"] == "FAIL"]
    assert others == []                                      # the defect is pinned to its table
    for t in COHORTS[cohort].tables:                         # whole cohort held back, incoming kept
        live = pg_rows(schema, "select to_regclass(%s) is not null", [f'"{schema}".{t}'])[0][0]
        kept = pg_rows(schema, "select to_regclass(%s) is not null", [f'"{schema}".{t}__incoming'])[0][0]
        assert (live, kept) == (False, True)
    assert "FAIL" in (o.out_dir / "signoff.md").read_text(encoding="utf-8")


@pg
def test_regression_names_the_failing_dbt_test(warehouse, schema, tmp_path):
    assert migrate(warehouse, schema, "dimensions", tmp_path).exit_code == EXIT_OK
    o = migrate(warehouse, schema, "facts", tmp_path, before_validate=lambda t: pg_exec(
        schema, "update {s}.fact_store_traffic_weekly__incoming set days_reported = 9 where store = 2"))
    c = check(o, "fact_store_traffic_weekly", "data_tests")
    assert c["status"] == "FAIL" and "traffic_days_reported_1_to_7" in c["detail"]
    row = next(r for r in c["data"]["tests"] if r["test"] == "traffic_days_reported_1_to_7")
    assert row["source_failures"] == 0 and row["target_failures"] > 0 and row["result"] == "REGRESSION"


@pg
def test_warn_severity_failures_do_not_block(warehouse, schema, tmp_path):
    migrate(warehouse, schema, "dimensions", tmp_path)
    o = migrate(warehouse, schema, "facts", tmp_path)
    c = check(o, "fact_sales_weekly", "data_tests")
    assert o.decision == "PROMOTED" and c["status"] == "WARN"
    assert "fact_sales_margin_between_minus100_and_100" in c["detail"]


@pg
def test_failed_run_leaves_the_live_version_untouched(warehouse, schema, tmp_path):
    assert migrate(warehouse, schema, "dimensions", tmp_path).exit_code == EXIT_OK
    before = pg_rows(schema, "select count(*), sum(store) from {s}.dim_store")
    o = migrate(warehouse, schema, "dimensions", tmp_path, before_validate=lambda t: pg_exec(
        schema, "delete from {s}.dim_store__incoming"))
    assert o.decision == "NOT_PROMOTED"
    assert pg_rows(schema, "select count(*), sum(store) from {s}.dim_store") == before


@pg
def test_rollback_swaps_versions_and_respects_dependents(tmp_path, schema):
    small, large = tmp_path / "small.duckdb", tmp_path / "large.duckdb"
    synthetic.build(small, stores=6)
    synthetic.build(large, stores=9)
    assert migrate(small, schema, "dimensions", tmp_path).exit_code == EXIT_OK
    assert migrate(large, schema, "dimensions", tmp_path).exit_code == EXIT_OK
    count = lambda: pg_rows(schema, "select count(*) from {s}.dim_store")[0][0]  # noqa: E731
    assert count() == 9

    assert rollback_cohort("dimensions", PG_URL, schema).decision == "ROLLED_BACK"
    assert count() == 6
    assert rollback_cohort("dimensions", PG_URL, schema).decision == "ROLLED_BACK"   # rolls forward
    assert count() == 9

    # facts go live on top of dimensions: rolling dimensions back now needs --force
    assert migrate(large, schema, "facts", tmp_path).exit_code == EXIT_OK
    o = rollback_cohort("dimensions", PG_URL, schema)
    assert (o.decision, o.exit_code) == ("BLOCKED", EXIT_BLOCKED) and "facts" in o.report["reason"]
    assert count() == 9
    assert rollback_cohort("dimensions", PG_URL, schema, force=True).decision == "ROLLED_BACK"
    assert count() == 6


@pg
def test_validate_mode_rechecks_live_tables(warehouse, schema, tmp_path):
    migrate(warehouse, schema, "dimensions", tmp_path)
    o = run_cohort("dimensions", warehouse, PG_URL, schema, out_root=tmp_path, mode="validate")
    assert (o.decision, o.exit_code) == ("VALIDATED", EXIT_OK)
    pg_exec(schema, "update {s}.dim_product set brand = 'X' where upc = 1000000001")
    o = run_cohort("dimensions", warehouse, PG_URL, schema, out_root=tmp_path, mode="validate")
    assert (o.decision, o.exit_code) == ("VALIDATION_FAILED", EXIT_FAILED)
    assert check(o, "dim_product", "fingerprint")["status"] == "FAIL"


@pg
def test_cli_runs_all_cohorts_and_writes_structured_logs(warehouse, schema, tmp_path, capsys):
    code = cli(["run", "--cohort", "all", "--source", str(warehouse), "--target-url", PG_URL,
                "--schema", schema, "--out", str(tmp_path / "runs"), "--batch-size", "1000"])
    assert code == EXIT_OK
    out = capsys.readouterr().out
    assert out.count("[PROMOTED]") == 3 and "s3cret" not in out
    logs = list((tmp_path / "runs").glob("*facts*/run.log.jsonl"))
    events = [line for line in logs[0].read_text(encoding="utf-8").splitlines()]
    assert any('"event": "batch"' in e for e in events) and any('"event": "decision"' in e for e in events)
    assert cli(["status", "--target-url", PG_URL, "--schema", schema]) == EXIT_OK
