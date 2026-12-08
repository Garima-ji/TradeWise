"""Phase 3 invariants checked on the built warehouse (skipped if it has not been built).

These complement the dbt tests and unit tests in dbt/models/*/_*.yml with checks that are easier to
state in Python: gap handling of lag/lead features on real data, and the modelling-set rule.
"""
from pathlib import Path

import duckdb
import pytest

DB = Path(__file__).resolve().parents[1] / "data" / "processed" / "warehouse" / "tradewise.duckdb"
pytestmark = pytest.mark.skipif(not DB.exists(), reason="build the warehouse first (dbt build --target prod)")


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect(str(DB), read_only=True)
    yield c
    c.close()


def one(con, sql):
    return con.execute(sql).fetchall()[0][0]


def test_lags_null_when_adjacent_week_unobserved(con):
    bad = one(con, """
        select count(*) from panel_ppg_store_week p
        where (promo_last_week is not null and not exists (
                 select 1 from panel_ppg_store_week q
                 where q.store = p.store and q.ppg_id = p.ppg_id and q.week_id = p.week_id - 1))
           or (promo_next_week is not null and not exists (
                 select 1 from panel_ppg_store_week q
                 where q.store = p.store and q.ppg_id = p.ppg_id and q.week_id = p.week_id + 1))""")
    assert bad == 0


def test_lags_present_when_adjacent_week_observed(con):
    missing = one(con, """
        select count(*) from panel_ppg_store_week p
        join panel_ppg_store_week q on q.store = p.store and q.ppg_id = p.ppg_id and q.week_id = p.week_id - 1
        where p.promo_last_week is null or p.promo_last_week <> q.is_promo""")
    assert missing == 0


def test_weeks_since_last_promo_never_spans_a_gap(con):
    # The weeks between the last promo and now must all be observed for the series.
    bad = one(con, """
        select count(*) from panel_ppg_store_week p
        where weeks_since_last_promo is not null
          and (select count(*) from panel_ppg_store_week q
               where q.store = p.store and q.ppg_id = p.ppg_id
                 and q.week_id between p.week_id - p.weeks_since_last_promo and p.week_id) <> p.weeks_since_last_promo + 1""")
    assert bad == 0


def test_modelling_set_rule(con):
    rows = con.execute("select revenue_rank, revenue_share, cum_share from ppg_modelling_set order by revenue_rank").fetchall()
    assert 0 < len(rows) <= 25
    assert [r[0] for r in rows] == list(range(1, len(rows) + 1))
    # Every PPG but the last was added while the cumulative share was still below 80%.
    assert all(r[2] - r[1] < 0.80 for r in rows)


def test_no_zero_filled_rows(con):
    assert one(con, "select count(*) from panel_ppg_store_week where eq_volume <= 0 or revenue <= 0") == 0


def test_regular_price_is_backward_looking(con):
    # The reference window must end before the week itself (window_first_week < week_id when present).
    assert one(con, "select count(*) from int_price_promo where window_first_week >= week_id") == 0
