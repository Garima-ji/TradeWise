"""CLI. The target connection string comes from --target-url or the TRADEWISE_PG_URL environment variable.

  python -m tradewise.migrate plan     --cohort dimensions
  python -m tradewise.migrate run      --cohort dimensions [--dry-run] [--batch-size N] [--sample-rows N]
  python -m tradewise.migrate validate --cohort dimensions          # re-check live tables against the source
  python -m tradewise.migrate rollback --cohort dimensions [--force]
  python -m tradewise.migrate status

  python -m tradewise.migrate run --cohort all                      # dimensions, facts, modelling in order;
                                                                    # stops at the first cohort not promoted
Exit codes: 0 ok, 1 validation failed (nothing promoted), 2 blocked or error.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .cohorts import COHORTS
from .run import DEFAULT_OUT, EXIT_OK, rollback_cohort, run_cohort, status
from .source import DEFAULT_SOURCE


def _print_outcome(o) -> None:
    print(f"[{o.decision}] {o.run_id}" + (f" — {o.report.get('reason')}" if o.report.get("reason") else ""))
    for t in o.report.get("tables", []):
        failed = [c["name"] for c in t["checks"] if c["status"] == "FAIL"]
        print(f"  {t['table']:<28} {t['status']:<5} rows {t.get('source_rows') or 0:>12,} -> "
              f"{t.get('target_rows') or 0:>12,}" + (f"  failed: {', '.join(failed)}" if failed else ""))
    if o.out_dir:
        print(f"  report: {o.out_dir / 'signoff.md'}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tradewise.migrate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["plan", "run", "validate", "rollback", "status"])
    p.add_argument("--cohort", choices=[*COHORTS, "all"])
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="DuckDB warehouse file")
    p.add_argument("--target-url", default=os.environ.get("TRADEWISE_PG_URL"))
    p.add_argument("--schema", default="tradewise")
    p.add_argument("--batch-size", type=int, default=250_000)
    p.add_argument("--sample-rows", type=int, default=200)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where run reports go")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="rollback even if dependent cohorts are live")
    a = p.parse_args(argv)

    if not a.target_url:
        p.error("set --target-url or TRADEWISE_PG_URL")
    if a.command == "status":
        s = status(a.target_url, a.schema)
        for name, c in s["cohorts"].items():
            print(f"{name:<12} live={c['live']!s:<5} previous={c['previous_available']!s:<5} "
                  f"pending={','.join(c['incoming_pending']) or '-'}  last={c['last_promote_or_rollback']}")
        print("\nrecent:")
        for at, run_id, cohort, action, st in s["history"]:
            print(f"  {at:%Y-%m-%d %H:%M:%S}  {cohort:<11} {action:<9} {st:<8} {run_id}")
        return EXIT_OK
    if not a.cohort:
        p.error("--cohort is required")
    if a.command == "rollback":
        if a.cohort == "all":
            p.error("roll back one cohort at a time")
        o = rollback_cohort(a.cohort, a.target_url, a.schema, a.force)
        print(f"[{o.decision}] {o.report.get('reason', '')}")
        return o.exit_code

    cohorts = list(COHORTS) if a.cohort == "all" else [a.cohort]
    code = EXIT_OK
    for c in cohorts:
        o = run_cohort(c, a.source, a.target_url, a.schema, a.batch_size, a.sample_rows,
                       dry_run=(a.dry_run or a.command == "plan"), out_root=a.out,
                       mode="validate" if a.command == "validate" else "migrate")
        _print_outcome(o)
        code = max(code, o.exit_code)
        if o.exit_code != EXIT_OK and a.cohort == "all":
            print(f"stopping: cohort '{c}' was not completed")
            break
    return code


if __name__ == "__main__":
    sys.exit(main())
