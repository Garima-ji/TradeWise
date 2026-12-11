"""The dbt data tests of the migrated models, as portable SQL that runs on DuckDB and on PostgreSQL.

Read from dbt/models/marts/_marts.yml so the migration is checked against the same rules the
warehouse is built with. Jinja in expressions ({{ var(...) }}) is rendered with the vars from
dbt/dbt_project.yml. Every test compiles to "select count(*) ..." = number of failing rows,
the same semantics as dbt (a test passes when it returns no rows):

  not_null            column is null
  unique              key value occurs more than once (counts every row in a duplicated group;
                      dbt returns one row per group, so the count differs but pass/fail agrees)
  accepted_values     non-null value outside the list
  relationships       non-null value with no match in the parent table
  unique_combination  (project macro) column tuple occurs more than once
  expression_true     (project macro) rows where the expression is false, optionally under a condition

Unit tests in the yml are not data tests and are ignored. A relationships test whose parent is not a
warehouse table (e.g. ref('stg_sale_codes'), an ephemeral model) cannot run and is reported SKIP.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable

import jinja2
import yaml

ROOT = Path(__file__).resolve().parents[3]
DBT_DIR = ROOT / "dbt"
MARTS_YML = DBT_DIR / "models" / "marts" / "_marts.yml"

# Returns a SQL-ready table reference, or None when the table is not available on that side.
Resolver = Callable[[str], "str | None"]

_REF = re.compile(r"""^\s*ref\(\s*['"]([A-Za-z0-9_]+)['"]\s*\)\s*$""")


@dataclass(frozen=True)
class DataTest:
    name: str
    model: str
    kind: str
    severity: str = "error"          # "warn" tests never block sign-off
    column: str | None = None
    columns: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    to: str | None = None
    to_field: str | None = None
    expression: str | None = None
    condition: str | None = None
    refs: tuple[str, ...] = field(default=())

    def sql(self, resolve: Resolver, quote: Callable[[str], str]) -> str | None:
        """Failing-row count query, or None if a referenced table is unavailable."""
        t = resolve(self.model)
        if t is None:
            return None
        q = quote
        if self.kind == "not_null":
            return f"select count(*) from {t} where {q(self.column)} is null"
        if self.kind in ("unique", "unique_combination"):
            cols = (self.column,) if self.kind == "unique" else self.columns
            c = ", ".join(q(x) for x in cols)
            nn = " and ".join(f"{q(x)} is not null" for x in cols) if self.kind == "unique" else "true"
            return (f"select coalesce(sum(n), 0) from (select count(*) as n from {t} where {nn} "
                    f"group by {c} having count(*) > 1) d")
        if self.kind == "accepted_values":
            vals = ", ".join("'" + v.replace("'", "''") + "'" for v in self.values)
            return f"select count(*) from {t} where {q(self.column)} is not null and {q(self.column)} not in ({vals})"
        if self.kind == "relationships":
            parent = resolve(self.to)
            if parent is None:
                return None
            return (f"select count(*) from {t} c where c.{q(self.column)} is not null and not exists "
                    f"(select 1 from {parent} p where p.{q(self.to_field)} = c.{q(self.column)})")
        if self.kind == "expression_true":
            cond = f" and ({self.condition})" if self.condition else ""
            # Same as macros/generic_tests.sql: rows where the expression is null are not failures.
            return f"select count(*) from {t} where not ({self.expression}){cond}"
        raise ValueError(f"unsupported test kind {self.kind}")


def _project_vars() -> dict:
    proj = yaml.safe_load((DBT_DIR / "dbt_project.yml").read_text(encoding="utf-8"))
    return proj.get("vars", {}) or {}


def _render(text: str | None, env: jinja2.Environment) -> str | None:
    if text is None:
        return None
    return env.from_string(str(text)).render()


def _ref_name(to: str) -> str:
    m = _REF.match(to)
    if not m:
        raise ValueError(f"relationships 'to' must be ref('model'), got {to!r}")
    return m.group(1)


def _parse_one(spec, model: str, column: str | None, env) -> DataTest:
    if isinstance(spec, str):
        kind, args, cfg, name = spec, {}, {}, None
    else:
        (kind, body), = spec.items()
        body = body or {}
        args = body.get("arguments", {}) or {}
        cfg = body.get("config", {}) or {}
        name = body.get("name")
    severity = str(cfg.get("severity", "error")).lower()
    default = f"{kind}_{model}" + (f"_{column}" if column else "")
    kw: dict = dict(name=name or default, model=model, kind=kind, severity=severity, column=column)
    if kind in ("not_null", "unique"):
        pass
    elif kind == "accepted_values":
        kw["values"] = tuple(str(v) for v in args["values"])
    elif kind == "relationships":
        kw["to"] = _ref_name(args["to"])
        kw["to_field"] = args["field"]
        kw["refs"] = (kw["to"],)
    elif kind == "unique_combination":
        kw["columns"] = tuple(args["columns"])
        if not name:
            kw["name"] = f"unique_combination_{model}_" + "_".join(kw["columns"])
    elif kind == "expression_true":
        kw["expression"] = _render(args["expression"], env)
        kw["condition"] = _render(args.get("condition"), env)
    else:
        raise ValueError(f"data test {kind!r} on {model} is not supported by the migration validator")
    return DataTest(**kw)


def load_data_tests(yml: Path = MARTS_YML, models: set[str] | None = None) -> list[DataTest]:
    """All data tests in the yml, optionally only those on the given models."""
    variables = _project_vars()
    env = jinja2.Environment(undefined=jinja2.StrictUndefined)
    env.globals["var"] = lambda name, default=None: variables.get(name, default)
    doc = yaml.safe_load(yml.read_text(encoding="utf-8"))
    tests: list[DataTest] = []
    for m in doc.get("models", []):
        model = m["name"]
        if models is not None and model not in models:
            continue
        for spec in m.get("data_tests", []) or []:
            tests.append(_parse_one(spec, model, None, env))
        for col in m.get("columns", []) or []:
            for spec in col.get("data_tests", []) or []:
                tests.append(_parse_one(spec, model, col["name"], env))
    return tests


def keys_from_tests(tests: list[DataTest]) -> dict[str, tuple[str, ...]]:
    """Primary key per model: its unique_combination test, else its single-column unique test."""
    keys: dict[str, tuple[str, ...]] = {}
    for t in tests:
        if t.kind == "unique_combination":
            keys[t.model] = t.columns
    for t in tests:
        if t.kind == "unique" and t.model not in keys:
            keys[t.model] = (t.column,)
    return keys
