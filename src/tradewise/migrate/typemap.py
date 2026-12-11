"""DuckDB column type -> PostgreSQL column type.

Unsigned and 128-bit integers widen to the next type that holds every value. Types with no safe
equivalent (LIST, STRUCT, MAP, UNION, ...) raise UnsupportedType so the plan fails before anything
is written.
"""
from __future__ import annotations

import re

_SIMPLE = {
    "BOOLEAN": "boolean",
    "TINYINT": "smallint",
    "SMALLINT": "smallint",
    "INTEGER": "integer",
    "BIGINT": "bigint",
    "HUGEINT": "numeric(39,0)",
    "UTINYINT": "smallint",
    "USMALLINT": "integer",
    "UINTEGER": "bigint",
    "UBIGINT": "numeric(20,0)",
    "UHUGEINT": "numeric(39,0)",
    "FLOAT": "real",
    "DOUBLE": "double precision",
    "VARCHAR": "text",
    "DATE": "date",
    "TIME": "time",
    "TIMESTAMP": "timestamp",
    "TIMESTAMP_S": "timestamp",
    "TIMESTAMP_MS": "timestamp",
    "TIMESTAMP_NS": "timestamp",
    "TIMESTAMP WITH TIME ZONE": "timestamptz",
    "INTERVAL": "interval",
    "BLOB": "bytea",
    "UUID": "uuid",
}
_DECIMAL = re.compile(r"^DECIMAL\((\d+),\s*(\d+)\)$")

# Families used when comparing values: how a column is profiled and compared.
NUMERIC_TYPES = {"smallint", "integer", "bigint", "real", "double precision"}
FLOAT_TYPES = {"real", "double precision"}


class UnsupportedType(ValueError):
    pass


def pg_type(duckdb_type: str) -> str:
    t = duckdb_type.strip().upper()
    if t in _SIMPLE:
        return _SIMPLE[t]
    m = _DECIMAL.match(t)
    if m:
        return f"numeric({m.group(1)},{m.group(2)})"
    raise UnsupportedType(f"no PostgreSQL mapping for DuckDB type {duckdb_type!r}")


def family(pg: str) -> str:
    """numeric / float / boolean / temporal / text / other: decides the column profile."""
    if pg in FLOAT_TYPES:
        return "float"
    if pg in NUMERIC_TYPES or pg.startswith("numeric"):
        return "numeric"
    if pg == "boolean":
        return "boolean"
    if pg in {"date", "time", "timestamp", "timestamptz"}:
        return "temporal"
    if pg == "text":
        return "text"
    return "other"


# PostgreSQL reports some types under other names in information_schema / format_type().
_PG_ALIASES = {"timestamp without time zone": "timestamp", "timestamp with time zone": "timestamptz",
               "time without time zone": "time", "character varying": "text"}


def normalise_pg(name: str) -> str:
    n = name.strip().lower()
    return _PG_ALIASES.get(n, n)
