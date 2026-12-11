"""Migration cohorts: which warehouse tables move together, their keys and their dependencies.

A cohort goes live as a unit. A cohort can only be migrated once every cohort it depends on is live
in the target, because the data tests of its tables reference those tables (relationships tests).
Keys come from the unique / unique_combination tests in dbt/models/marts/_marts.yml (see datatests.py).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Cohort:
    name: str
    tables: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    description: str = ""


COHORTS: dict[str, Cohort] = {
    c.name: c
    for c in (
        Cohort("dimensions", ("dim_date", "dim_store", "dim_product"),
               description="Conformed dimensions; everything else references them."),
        Cohort("facts", ("fact_sales_weekly", "fact_store_traffic_weekly"), ("dimensions",),
               description="Weekly sales and store traffic facts."),
        Cohort("modelling", ("ppg_modelling_set", "panel_ppg_store_week", "panel_ppg_store_week_v2"),
               ("dimensions",),
               description="Modelling set and the Phase 3 / Phase 4 panels."),
    )
}


def get_cohort(name: str) -> Cohort:
    try:
        return COHORTS[name]
    except KeyError:
        raise ValueError(f"unknown cohort {name!r}; choose from {', '.join(COHORTS)}") from None


def cohort_of(table: str) -> str | None:
    for c in COHORTS.values():
        if table in c.tables:
            return c.name
    return None
