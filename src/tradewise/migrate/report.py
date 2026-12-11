"""Sign-off report: signoff.json (machine-readable) and signoff.md (for the person signing off)."""
from __future__ import annotations

import json
from pathlib import Path


def write_signoff(out_dir: Path, report: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "signoff.json"
    jp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    mp = out_dir / "signoff.md"
    mp.write_text(render_markdown(report), encoding="utf-8")
    return jp, mp


def render_markdown(r: dict) -> str:
    lines = [
        f"# Migration sign-off: cohort `{r['cohort']}`",
        "",
        f"- Run: `{r['run_id']}` ({r['mode']})",
        f"- Decision: **{r['decision']}**" + (f" — {r['reason']}" if r.get("reason") else ""),
        f"- Source: `{r['source']['path']}`",
        f"- Target: `{r['target']}` schema `{r['schema']}`",
        f"- Started {r['started_at']}, finished {r['finished_at']} ({r['seconds']:.1f} s)",
        "",
    ]
    tables = r.get("tables", [])
    if tables:
        names = ["schema", "row_count", "key", "profile", "fingerprint", "sample_rows", "data_tests"]
        lines += ["| Table | Rows (source / target) | " + " | ".join(names) + " | Status |",
                  "|---|---|" + "---|" * len(names) + "---|"]
        for t in tables:
            by = {c["name"]: c["status"] for c in t["checks"]}
            rows = f"{t['source_rows']:,} / {t['target_rows']:,}" if t.get("source_rows") is not None else "-"
            lines.append(f"| `{t['table']}` | {rows} | " + " | ".join(by.get(n, "-") for n in names)
                         + f" | **{t['status']}** |")
        lines.append("")
        problems = [(t["table"], c) for t in tables for c in t["checks"] if c["status"] in ("FAIL", "WARN")]
        if problems:
            lines += ["## Findings", ""]
            for table, c in problems:
                lines.append(f"- `{table}` · {c['name']} · **{c['status']}**: {c['detail']}")
            lines.append("")
    if r.get("load"):
        lines += ["## Load", "", "| Table | Rows | Batches | Seconds | Rows/s |", "|---|---|---|---|---|"]
        for t in r["load"]:
            lines.append(f"| `{t['table']}` | {t['rows']:,} | {t['batches']} | {t['seconds']:.1f} | {t['rows_per_s']:,.0f} |")
        lines.append("")
    if r.get("plan"):
        lines += ["## Plan", ""]
        for t in r["plan"]["tables"]:
            lines.append(f"- `{t['table']}`: {t['rows']:,} rows, {len(t['columns'])} columns, key "
                         f"({', '.join(t['key'] or [])}), {t['data_tests']} data tests, {t['batches']} batches")
        for p in r["plan"].get("problems", []):
            lines.append(f"- PROBLEM: {p}")
        lines.append("")
    lines += ["Data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth "
              "School of Business. Academic use only.", ""]
    return "\n".join(lines)
