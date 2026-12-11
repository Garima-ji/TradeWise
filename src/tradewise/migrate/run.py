"""Orchestration: plan, run (load -> validate -> sign-off -> promote), validate-live, rollback, status."""
from __future__ import annotations

import json
import logging
import math
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

from .cohorts import COHORTS, Cohort, get_cohort
from .datatests import DataTest, keys_from_tests, load_data_tests
from .report import write_signoff
from .source import ROOT, Source, qd
from .target import INCOMING, PREVIOUS, Target, mask_url, now_utc
from .typemap import UnsupportedType
from .validate import validate_table

DEFAULT_OUT = ROOT / "data" / "migration"

# Exit codes: 0 promoted / dry run ok / validation passed; 1 validation failed (nothing promoted);
# 2 blocked or error (plan problem, missing dependency, connection error).
EXIT_OK, EXIT_FAILED, EXIT_BLOCKED = 0, 1, 2

log = logging.getLogger("tradewise.migrate")


@dataclass
class Outcome:
    decision: str
    exit_code: int
    run_id: str
    out_dir: Path | None
    report: dict


# ---- logging ------------------------------------------------------------------------------------
class _JsonLines(logging.Handler):
    def __init__(self, path: Path, run_id: str):
        super().__init__()
        self.f = path.open("a", encoding="utf-8")
        self.run_id = run_id

    def emit(self, record: logging.LogRecord) -> None:
        rec = {"ts": now_utc().isoformat(), "level": record.levelname, "run_id": self.run_id,
               "event": record.getMessage()}
        rec.update(getattr(record, "fields", {}))
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()
        super().close()


def _event(msg: str, level: int = logging.INFO, **fields) -> None:
    log.log(level, msg, extra={"fields": fields})


def _new_run_id(cohort: str) -> str:
    return f"{now_utc():%Y%m%dT%H%M%SZ}_{cohort}_{secrets.token_hex(3)}"


# ---- plan ---------------------------------------------------------------------------------------
def build_plan(source: Source, cohort: Cohort, tests: list[DataTest], batch_size: int,
               target: Target | None) -> dict:
    keys = keys_from_tests(tests)
    present = source.tables()
    problems, tables = [], []
    for t in cohort.tables:
        if t not in present:
            problems.append(f"table {t} is missing from the source warehouse")
            continue
        try:
            cols = source.columns(t)
        except UnsupportedType as e:
            problems.append(f"{t}: {e}")
            continue
        rows = source.count(t)
        tables.append({"table": t, "rows": rows, "key": list(keys.get(t, ())),
                       "columns": [{"name": c.name, "source": c.source_type, "target": c.target_type} for c in cols],
                       "data_tests": sum(1 for x in tests if x.model == t),
                       "batches": max(1, math.ceil(rows / batch_size))})
    deps = []
    for d in cohort.depends_on:
        live = None if target is None else all(target.exists(t) for t in COHORTS[d].tables)
        deps.append({"cohort": d, "live_in_target": live})
        if live is False:
            problems.append(f"dependency cohort '{d}' is not live in the target: migrate it first")
    return {"tables": tables, "dependencies": deps, "problems": problems}


def _resolvers(source: Source, target: Target, cohort: Cohort, use_incoming: bool):
    present = source.tables()

    def rs(name: str) -> str | None:
        return qd(name) if name in present else None

    def rt(name: str) -> str | None:
        if name in cohort.tables:
            name = name + INCOMING if use_incoming else name
            return target.ref(name) if target.exists(name) else None
        return target.ref(name) if target.exists(name) else None

    return rs, rt


# ---- run ----------------------------------------------------------------------------------------
def run_cohort(cohort_name: str, source_path: Path, target_url: str, schema: str = "tradewise",
               batch_size: int = 250_000, sample_rows: int = 200, dry_run: bool = False,
               out_root: Path = DEFAULT_OUT, mode: str = "migrate",
               before_validate: Callable[[Target], None] | None = None) -> Outcome:
    """mode 'migrate': load + validate + promote. mode 'validate': re-check the live tables only."""
    cohort = get_cohort(cohort_name)
    run_id = _new_run_id(cohort.name)
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    handler = _JsonLines(out_dir / "run.log.jsonl", run_id)
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    started, t0 = now_utc(), time.perf_counter()
    report = {"run_id": run_id, "cohort": cohort.name, "mode": "dry-run" if dry_run else mode,
              "started_at": started.isoformat(), "target": mask_url(target_url), "schema": schema,
              "settings": {"batch_size": batch_size, "sample_rows": sample_rows}}
    source = target = None
    decision, reason, code = "ERROR", "", EXIT_BLOCKED
    try:
        source = Source(source_path)
        report["source"] = source.fingerprint()
        target = Target(target_url, schema)
        tests = load_data_tests(models=set(cohort.tables))
        plan = build_plan(source, cohort, tests, batch_size, target)
        report["plan"] = plan
        _event("plan", cohort=cohort.name, tables=[t["table"] for t in plan["tables"]], problems=plan["problems"])
        if plan["problems"]:
            decision, reason = "BLOCKED", "; ".join(plan["problems"])
            target.log(run_id, cohort.name, "plan", "BLOCKED", {"problems": plan["problems"]})
            return _finish(report, decision, reason, code, out_dir, t0, handler)
        if dry_run:
            decision, code = "DRY_RUN", EXIT_OK
            return _finish(report, decision, "plan only, nothing written", code, out_dir, t0, handler)

        keys = keys_from_tests(tests)
        cols = {t: source.columns(t) for t in cohort.tables}
        if mode == "migrate":
            report["load"] = [_load_table(source, target, t, cols[t], batch_size, run_id, cohort.name)
                              for t in cohort.tables]
            if before_validate:
                before_validate(target)
        rs, rt = _resolvers(source, target, cohort, use_incoming=(mode == "migrate"))
        results = []
        for t in cohort.tables:
            tt = t + INCOMING if mode == "migrate" else t
            if not target.exists(tt):
                raise RuntimeError(f"target table {tt} does not exist")
            r = validate_table(source, target, t, tt, cols[t], keys.get(t),
                               [x for x in tests if x.model == t], rs, rt, sample_rows)
            _event("validated", table=t, status=r.status,
                   checks={c.name: c.status for c in r.checks})
            results.append(r)
        report["tables"] = [r.to_dict() for r in results]
        failed = [r.table for r in results if r.status == "FAIL"]
        target.log(run_id, cohort.name, "validate", "OK" if not failed else "FAIL",
                   {"failed_tables": failed})

        if mode == "validate":
            decision = "VALIDATED" if not failed else "VALIDATION_FAILED"
            code = EXIT_OK if not failed else EXIT_FAILED
            reason = "" if not failed else f"failed: {', '.join(failed)}"
        elif failed:
            decision, code = "NOT_PROMOTED", EXIT_FAILED
            reason = f"validation failed for {', '.join(failed)}; live tables untouched, incoming kept for inspection"
            target.log(run_id, cohort.name, "promote", "SKIPPED", {"reason": reason})
        else:
            try:
                target.promote(list(cohort.tables), keys, run_id)
            except Exception as e:  # promotion is one transaction: nothing changed
                decision, code, reason = "NOT_PROMOTED", EXIT_FAILED, f"promotion rolled back: {e}"
                target.log(run_id, cohort.name, "promote", "FAIL", {"error": str(e)})
            else:
                decision, code = "PROMOTED", EXIT_OK
                target.log(run_id, cohort.name, "promote", "OK", {"tables": list(cohort.tables)})
        _event("decision", decision=decision, reason=reason)
        return _finish(report, decision, reason, code, out_dir, t0, handler)
    except Exception as e:
        _event("error", logging.ERROR, error=repr(e))
        if target is not None:
            try:
                target.log(run_id, cohort.name, "run", "ERROR", {"error": repr(e)})
            except Exception:
                pass
        return _finish(report, "ERROR", repr(e), EXIT_BLOCKED, out_dir, t0, handler)
    finally:
        if source:
            source.close()
        if target:
            target.close()


def _load_table(source: Source, target: Target, table: str, cols, batch_size: int, run_id: str,
                cohort: str) -> dict:
    t0 = time.perf_counter()
    name = target.create_incoming(table, cols)
    total = batches = 0
    for batch in source.batches(table, cols, batch_size):
        bt = time.perf_counter()
        n = target.copy_batch(name, cols, batch)
        total += n
        batches += 1
        _event("batch", table=table, batch=batches, rows=n, rows_total=total,
               seconds=round(time.perf_counter() - bt, 3))
    target.analyze(name)
    secs = time.perf_counter() - t0
    info = {"table": table, "rows": total, "batches": batches, "seconds": round(secs, 2),
            "rows_per_s": round(total / secs) if secs > 0 else 0}
    _event("loaded", **info)
    target.log(run_id, cohort, "load", "OK", info)
    return info


def _finish(report: dict, decision: str, reason: str, code: int, out_dir: Path, t0: float,
            handler: logging.Handler) -> Outcome:
    report.update(decision=decision, reason=reason, exit_code=code, finished_at=now_utc().isoformat(),
                  seconds=round(time.perf_counter() - t0, 2))
    report.setdefault("source", {"path": "-"})
    write_signoff(out_dir, report)
    log.removeHandler(handler)
    handler.close()
    return Outcome(decision, code, report["run_id"], out_dir, report)


# ---- rollback / status --------------------------------------------------------------------------
def rollback_cohort(cohort_name: str, target_url: str, schema: str = "tradewise", force: bool = False) -> Outcome:
    cohort = get_cohort(cohort_name)
    run_id = _new_run_id(cohort.name) + "_rollback"
    target = Target(target_url, schema)
    try:
        mine = target.last_event(cohort.name, ("promote", "rollback"))
        blockers = []
        for other in COHORTS.values():
            if cohort.name in other.depends_on and all(target.exists(t) for t in other.tables):
                theirs = target.last_event(other.name, ("promote", "rollback"))
                if theirs and mine and theirs > mine:
                    blockers.append(other.name)
        if blockers and not force:
            reason = (f"cohort(s) {', '.join(blockers)} went live after '{cohort.name}' and depend on it; "
                      f"roll them back first or pass --force")
            target.log(run_id, cohort.name, "rollback", "BLOCKED", {"reason": reason})
            return Outcome("BLOCKED", EXIT_BLOCKED, run_id, None, {"reason": reason})
        try:
            target.rollback(list(cohort.tables))
        except Exception as e:
            target.log(run_id, cohort.name, "rollback", "FAIL", {"error": str(e)})
            return Outcome("ERROR", EXIT_BLOCKED, run_id, None, {"reason": str(e)})
        target.log(run_id, cohort.name, "rollback", "OK", {"tables": list(cohort.tables), "forced": force})
        return Outcome("ROLLED_BACK", EXIT_OK, run_id, None, {"tables": list(cohort.tables)})
    finally:
        target.close()


def status(target_url: str, schema: str = "tradewise") -> dict:
    target = Target(target_url, schema)
    try:
        out = {"cohorts": {}, "history": target.history(20)}
        for c in COHORTS.values():
            out["cohorts"][c.name] = {
                "live": all(target.exists(t) for t in c.tables),
                "previous_available": all(target.exists(t + PREVIOUS) for t in c.tables),
                "incoming_pending": [t for t in c.tables if target.exists(t + INCOMING)],
                "last_promote_or_rollback": target.last_event(c.name, ("promote", "rollback")),
            }
        return out
    finally:
        target.close()
