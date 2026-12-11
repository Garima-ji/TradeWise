"""Source-vs-target validation for one migrated table.

Checks (each PASS / FAIL / WARN / SKIP):
  schema         same columns, same order, each with its mapped PostgreSQL type
  row_count      same number of rows
  key            key columns not null and unique in the target
  profile        per column: non-null count; numeric sum/min/max; float sum (tolerance), min/max and
                 NaN count; boolean true count; text byte length and C-collation min/max; temporal min/max
  fingerprint    order-independent hash over every exact-typed column (integers, decimals, text,
                 booleans, dates): sum over rows of md5(row text). Any changed, missing or extra
                 value in those columns changes it.
  sample_rows    N rows picked by key from the source (repeatable sample), compared value by value
  data_tests     the dbt data tests of the table run on both sides; target must match source
                 (a test that fails on the target but not on the source is a regression)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from decimal import Decimal

from .datatests import DataTest
from .source import Column, Source, qd
from .target import Target
from .typemap import family, normalise_pg

FLOAT_REL_TOL = 1e-9      # sums of doubles: summation order differs between engines
VALUE_REL_TOL = 1e-12     # single double values after the CSV round trip


@dataclass
class Check:
    name: str
    status: str                       # PASS / FAIL / WARN / SKIP
    detail: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class TableResult:
    table: str
    source_rows: int | None = None
    target_rows: int | None = None
    checks: list[Check] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "FAIL" if any(c.status == "FAIL" for c in self.checks) else "PASS"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status
        return d


# ---- helpers ------------------------------------------------------------------------------------
def _close(a, b, rel: float, scale: float | None = None) -> bool:
    if a is None or b is None:
        return a is b
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    tol = rel * max(abs(a), abs(b), scale or 0.0)
    return abs(a - b) <= tol


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return _close(a, b, VALUE_REL_TOL)
    if isinstance(a, Decimal) or isinstance(b, Decimal):
        if a is None or b is None:
            return a is b
        return Decimal(str(a)) == Decimal(str(b))
    return a == b


# ---- profile SQL --------------------------------------------------------------------------------
def _as_float8(col: Column, quoted: str, side: str) -> str:
    """32-bit floats (DuckDB FLOAT / PostgreSQL real) read as 64-bit on both sides. PostgreSQL sends real
    as shortest text (0.0950895), which read back as a double is ~1e-8 off the stored value, and sums
    real in 32-bit; DuckDB returns the exact value and sums FLOAT in 64-bit. Widening first compares
    the stored values exactly and sums both in double precision."""
    if col.target_type != "real":
        return quoted
    return f"{quoted}::double" if side == "source" else f"{quoted}::float8"


def _profile_exprs(col: Column, quote, side: str) -> list[tuple[str, str]]:
    """(label, sql expression) pairs; the same labels on both sides."""
    c = _as_float8(col, quote(col.name), side)
    fam = family(col.target_type)
    out = [("non_null", f"count({c})")]
    if fam == "numeric":
        # integer sums can overflow 64 bits in DuckDB; PostgreSQL widens to numeric by itself
        widen = side == "source" and col.target_type in ("smallint", "integer", "bigint")
        out += [("sum", f"sum({c}::hugeint)" if widen else f"sum({c})"), ("min", f"min({c})"), ("max", f"max({c})")]
    elif fam == "float":
        isnan = f"isnan({c})" if side == "source" else f"{c} = 'NaN'::float8"
        finite = f"not isnan({c}) and not isinf({c})" if side == "source" else \
                 f"{c} not in ('NaN'::float8, 'Infinity'::float8, '-Infinity'::float8)"
        out += [("nan", f"count(*) filter (where {isnan})"),
                ("sum", f"sum({c}) filter (where {finite})"),
                ("abs_sum", f"sum(abs({c})) filter (where {finite})"),
                ("min", f"min({c}) filter (where {finite})"), ("max", f"max({c}) filter (where {finite})")]
    elif fam == "boolean":
        out += [("true", f"count(*) filter (where {c})")]
    elif fam == "text":
        length = f"strlen({c})" if side == "source" else f"octet_length({c})"
        coll = "" if side == "source" else ' collate "C"'
        out += [("bytes", f"sum({length})"), ("min", f"min({c}{coll})"), ("max", f"max({c}{coll})")]
    elif fam == "temporal":
        out += [("min", f"min({c})"), ("max", f"max({c})")]
    return out


def _run_profile(run, table_ref: str, exprs: dict[str, list[tuple[str, str]]]) -> dict[str, dict]:
    flat = [(col, label, e) for col, pairs in exprs.items() for label, e in pairs]
    row = run(f"select {', '.join(e for _, _, e in flat)} from {table_ref}")
    out: dict[str, dict] = {}
    for (col, label, _), v in zip(flat, row):
        out.setdefault(col, {})[label] = v
    return out


def _fingerprint_expr(cols: list[Column], quote, side: str) -> str | None:
    exact = [c for c in cols if family(c.target_type) in ("numeric", "text", "boolean") or c.target_type == "date"]
    if not exact:
        return None
    parts = ", ".join(f"coalesce(cast({quote(c.name)} as {'varchar' if side == 'source' else 'text'}), '\\N')"
                      for c in exact)
    row = f"concat_ws('|', {parts})"
    if side == "source":
        return f"sum((('0x' || substr(md5({row}), 1, 15))::bigint)::hugeint)"
    return f"sum((('x' || substr(md5({row}), 1, 15))::bit(60)::bigint)::numeric)"


# ---- main entry ---------------------------------------------------------------------------------
def validate_table(source: Source, target: Target, table: str, target_table: str, columns: list[Column],
                   key: tuple[str, ...] | None, tests: list[DataTest], resolve_source, resolve_target,
                   sample_rows: int = 200) -> TableResult:
    res = TableResult(table)
    tref = target.ref(target_table)
    sref = qd(table)
    qt = Target.quote

    # schema
    expected = [(c.name, normalise_pg(c.target_type)) for c in columns]
    actual = [(n, normalise_pg(t)) for n, t in target.columns(target_table)]
    if expected == actual:
        res.checks.append(Check("schema", "PASS", f"{len(expected)} columns"))
    else:
        diff = [f"{e} != {a}" for e, a in zip(expected, actual) if e != a]
        if len(expected) != len(actual):
            diff.append(f"{len(expected)} columns expected, {len(actual)} found")
        res.checks.append(Check("schema", "FAIL", "; ".join(diff[:5]), {"expected": expected, "actual": actual}))
        return res   # every later check assumes the same columns

    # row count
    res.source_rows = source.count(table)
    res.target_rows = target.scalar(f"select count(*) from {tref}")
    res.checks.append(Check("row_count", "PASS" if res.source_rows == res.target_rows else "FAIL",
                            f"source {res.source_rows:,} / target {res.target_rows:,}"))

    # key
    if key:
        k = ", ".join(qt(x) for x in key)
        nulls = target.scalar(f"select count(*) from {tref} where " + " or ".join(f"{qt(x)} is null" for x in key))
        dups = target.scalar(f"select coalesce(sum(n), 0) from (select count(*) n from {tref} "
                             f"group by {k} having count(*) > 1) d")
        ok = nulls == 0 and dups == 0
        res.checks.append(Check("key", "PASS" if ok else "FAIL",
                                f"({', '.join(key)}): {nulls} null, {dups} rows in duplicate keys",
                                {"null_keys": nulls, "duplicate_rows": int(dups)}))
    else:
        res.checks.append(Check("key", "SKIP", "no key defined"))

    # profile
    src_p = _run_profile(lambda q: source.con.execute(q).fetchone(), sref,
                         {c.name: _profile_exprs(c, qd, "source") for c in columns})
    tgt_p = _run_profile(lambda q: target.fetchall(q)[0], tref,
                         {c.name: _profile_exprs(c, qt, "target") for c in columns})
    mismatches = []
    for c in columns:
        sp, tp = src_p[c.name], tgt_p[c.name]
        fam = family(c.target_type)
        for label, sv in sp.items():
            tv = tp[label]
            if label == "abs_sum":
                continue
            if fam == "float" and label == "sum":
                ok = _close(sv, tv, FLOAT_REL_TOL, scale=float(sp.get("abs_sum") or 0))
            elif fam == "float":
                ok = _close(sv, tv, VALUE_REL_TOL)
            elif fam == "numeric" and label in ("sum", "min", "max"):
                ok = (sv is None and tv is None) or (sv is not None and tv is not None and Decimal(str(sv)) == Decimal(str(tv)))
            else:
                ok = sv == tv
            if not ok:
                mismatches.append({"column": c.name, "stat": label, "source": sv, "target": tv})
    res.checks.append(Check("profile", "FAIL" if mismatches else "PASS",
                            f"{len(mismatches)} mismatched column stats" if mismatches
                            else f"{len(columns)} columns profiled",
                            {"mismatches": mismatches[:20]}))

    # fingerprint
    fs = _fingerprint_expr(columns, qd, "source")
    if fs:
        sv = source.scalar(f"select {fs} from {sref}")
        tv = target.scalar(f"select {_fingerprint_expr(columns, qt, 'target')} from {tref}")
        ok = (sv is None and tv is None) or (sv is not None and tv is not None and int(sv) == int(tv))
        res.checks.append(Check("fingerprint", "PASS" if ok else "FAIL",
                                "exact-typed columns hash identical" if ok else "row hash differs",
                                {"source": str(sv), "target": str(tv)}))

    # sample rows
    if key and sample_rows > 0 and res.source_rows:
        res.checks.append(_sample_rows(source, target, table, tref, columns, key, sample_rows))
    else:
        res.checks.append(Check("sample_rows", "SKIP", "no key or empty table"))

    # data tests
    res.checks.append(_data_tests(source, target, tests, resolve_source, resolve_target))
    return res


def _sample_rows(source: Source, target: Target, table: str, tref: str, columns: list[Column],
                 key: tuple[str, ...], n: int) -> Check:
    qt = Target.quote
    cols = [c.name for c in columns]
    kidx = [cols.index(k) for k in key]
    src_sel = ", ".join(_as_float8(c, qd(c.name), "source") for c in columns)
    tgt_sel = ", ".join(_as_float8(c, qt(c.name), "target") for c in columns)
    src_rows = source.fetchall(f"select {src_sel} from {qd(table)} "
                               f"using sample reservoir({n} rows) repeatable (42)")
    keys = [tuple(r[i] for i in kidx) for r in src_rows]
    if not keys:
        return Check("sample_rows", "SKIP", "empty sample")
    cond = " or ".join("(" + " and ".join(f"{qt(k)} = %s" for k in key) + ")" for _ in keys)
    params = [v for kv in keys for v in kv]
    tgt_rows = target.fetchall(f"select {tgt_sel} from {tref} where {cond}", params)
    tmap: dict = {}
    for r in tgt_rows:
        tmap.setdefault(tuple(r[i] for i in kidx), []).append(r)
    diffs = []
    for r in src_rows:
        k = tuple(r[i] for i in kidx)
        found = tmap.get(k, [])
        if len(found) != 1:
            diffs.append({"key": k, "problem": f"{len(found)} target rows"})
            continue
        for name, a, b in zip(cols, r, found[0]):
            if not _same(a, b):
                diffs.append({"key": k, "column": name, "source": a, "target": b})
    return Check("sample_rows", "FAIL" if diffs else "PASS",
                 f"{len(diffs)} differences in {len(src_rows)} sampled rows" if diffs
                 else f"{len(src_rows)} sampled rows identical",
                 {"differences": [{k: str(v) for k, v in d.items()} for d in diffs[:10]]})


def _data_tests(source: Source, target: Target, tests: list[DataTest], resolve_source, resolve_target) -> Check:
    rows, status = [], "PASS"
    for t in tests:
        s_sql = t.sql(resolve_source, qd)
        t_sql = t.sql(resolve_target, Target.quote)
        if s_sql is None or t_sql is None:
            rows.append({"test": t.name, "result": "SKIP", "why": "referenced table not in warehouse/target"})
            continue
        s_fail = int(source.scalar(s_sql))
        t_fail = int(target.scalar(t_sql))
        if s_fail == t_fail:
            result = "PASS" if t_fail == 0 else ("WARN" if t.severity == "warn" else "PRE_EXISTING")
        else:
            result = "REGRESSION"
        rows.append({"test": t.name, "severity": t.severity, "source_failures": s_fail,
                     "target_failures": t_fail, "result": result})
        if result == "REGRESSION" and t.severity != "warn":
            status = "FAIL"
        elif result in ("WARN", "PRE_EXISTING") or (result == "REGRESSION" and t.severity == "warn"):
            status = "WARN" if status == "PASS" else status
    run = [r for r in rows if r["result"] != "SKIP"]
    bad = [r["test"] for r in rows if r["result"] == "REGRESSION"]
    detail = (f"{len(run)} run, {len(rows) - len(run)} skipped"
              + (f"; regressions: {', '.join(bad)}" if bad else "")
              + "".join(f"; {r['test']} fails on source and target alike ({r['target_failures']} rows, "
                        f"{'warn severity' if r['result'] == 'WARN' else 'not caused by the migration'})"
                        for r in rows if r["result"] in ("WARN", "PRE_EXISTING")))
    if not tests:
        return Check("data_tests", "SKIP", "no data tests for this table")
    return Check("data_tests", status, detail, {"tests": rows})
