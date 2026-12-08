"""Extract reference tables from the Kilts Center Dominick's manual (docs/ PDF).

Outputs (every value carries the PDF page it came from):
  data/reference/weeks.csv       week decode table (pp. 21-28)
  data/reference/sale_codes.csv  sale-code definitions (p. 10, p. 11)
  data/reference/stores.csv      store table (pp. 14-19)
  docs/data_dictionary.md        variable definitions for movement, UPC, demographics, customer count

Nothing is filled in from memory: anything not found in the PDF is marked as such.
Page numbers are 1-based PDF page indices; in this manual they equal the printed page numbers.

Usage: python -I scripts/extract_reference.py
"""
from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "docs" / "Dominicks-Manual-and-Codebook_KiltsCenter.pdf"
RAW = ROOT / "data" / "raw"
REF = ROOT / "data" / "reference"
DICT_MD = ROOT / "docs" / "data_dictionary.md"

FOOTER = re.compile(r"KILTS CENTER FOR MARKETING: DOMINICK'S DATA MANUAL \d+\s*$")


def page_text(pdf, page_no: int) -> str:
    """Text of a 1-based page, footer removed."""
    text = pdf.pages[page_no - 1].extract_text() or ""
    return FOOTER.sub("", text).rstrip()


# --------------------------------------------------------------------------- weeks
WEEK_RE = re.compile(r"(\d{1,3}) (\d\d/\d\d/\d\d) (\d\d/\d\d/\d\d)")


def extract_weeks(pdf) -> pd.DataFrame:
    rows = []
    for page_no in range(21, 29):
        for line in page_text(pdf, page_no).splitlines():
            matches = list(WEEK_RE.finditer(line))
            for i, m in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(line)
                event = line[m.end():end].strip()
                rows.append({
                    "week": int(m.group(1)),
                    "start_date": datetime.strptime(m.group(2), "%m/%d/%y").date(),
                    "end_date": datetime.strptime(m.group(3), "%m/%d/%y").date(),
                    "special_event": event or None,
                    "source_page": page_no,
                })
    df = pd.DataFrame(rows).sort_values("week").reset_index(drop=True)

    # Structural checks: unique, contiguous, 7-day weeks, no gaps between weeks.
    assert df["week"].is_unique, "duplicate week numbers"
    assert (df["week"].diff().dropna() == 1).all(), "week numbers not contiguous"
    span = (pd.to_datetime(df["end_date"]) - pd.to_datetime(df["start_date"])).dt.days
    assert (span == 6).all(), f"weeks not 7 days: {df.loc[span != 6, 'week'].tolist()}"
    gap = (pd.to_datetime(df["start_date"]).shift(-1) - pd.to_datetime(df["end_date"])).dt.days.dropna()
    assert (gap == 1).all(), "gaps/overlaps between consecutive weeks"
    return df


# --------------------------------------------------------------------------- sale codes
def extract_sale_codes(pdf, all_text: dict[int, str]) -> pd.DataFrame:
    p10 = " ".join(page_text(pdf, 10).split())
    m = re.search(r"4\. Sales: (.*?)5\. OK:", p10)
    assert m, "sale remark not found on p. 10"
    remark = m.group(1).strip()
    defs = re.findall(r"'([A-Z])'\s+indicates?\s+an?\s+([^,.]+)", remark)
    assert defs, "no sale-code definitions parsed"

    p11 = " ".join(page_text(pdf, 11).split())
    m11 = re.search(r"sale (Sale code \([A-Z,]+\))", p11)

    rows = [{
        "sale_code": code,
        "definition": desc.strip(),
        "documented_in_pdf": True,
        "source_page": 10,
        "note": (f"Variable list p. 11 says: '{m11.group(1)}'. " if m11 else "")
                + "Caveat (p. 10): the variable is not set by DFF on a consistent basis; "
                  "if not set there might still be a promotion that week.",
    } for code, desc in defs]

    # Any other code observed in the data but not defined: search the whole PDF first.
    observed = set(duckdb.sql(
        f"select distinct trim(SALE) s from read_csv('{(RAW / 'wber.csv').as_posix()}', all_varchar=true) "
        f"union select distinct trim(SALE) from read_csv('{(RAW / 'wsdr.csv').as_posix()}', all_varchar=true)"
    ).df()["s"].dropna()) - {""}
    for code in sorted(observed - {r["sale_code"] for r in rows}):
        hits = [p for p, t in all_text.items() if re.search(rf"'{code}'|\({code}\)|code {code}\b", t)]
        rows.append({
            "sale_code": code,
            "definition": None,
            "documented_in_pdf": False,
            "source_page": None,
            "note": f"Observed in the movement data but NOT defined anywhere in the manual "
                    f"(searched all {len(all_text)} pages; pages quoting it: {hits or 'none'}). "
                    f"Meaning unknown - do not assume.",
        })
    return pd.DataFrame(rows), remark


# --------------------------------------------------------------------------- stores
STORE_COLS = ["store", "city", "price_tier", "zone", "zip", "address"]
HEADER_WORDS = {"Store", "City", "Price Tier", "Zone", "Zip", "Code", "Address"}


def extract_stores(pdf) -> pd.DataFrame:
    stores = []
    for page_no in range(14, 20):
        page = pdf.pages[page_no - 1]
        tables = [t for t in page.find_tables() if len(t.rows[0].cells) == 6]
        assert tables, f"no 6-column store table on p. {page_no}"
        table = max(tables, key=lambda t: len(t.rows))

        rows = []
        for row in table.rows:
            texts = []
            for cell in row.cells:
                t = (page.crop(cell).extract_text() or "").strip() if cell else ""
                texts.append(" ".join(t.split()))
            if not any(texts) or set(filter(None, texts)) <= HEADER_WORDS:
                continue
            y = (row.bbox[1] + row.bbox[3]) / 2
            rows.append((y, texts))

        anchors = [(y, t) for y, t in rows if re.fullmatch(r"\d+", t[0])]
        frags = {a[1][0]: [(a[0], a[1])] for a in anchors}
        for y, t in rows:
            if re.fullmatch(r"\d+", t[0]):
                continue
            nearest = min(anchors, key=lambda a: abs(a[0] - y))  # wrapped cell -> closest store row
            frags[nearest[1][0]].append((y, t))

        for store, parts in frags.items():
            parts.sort(key=lambda p: p[0])
            # The PDF table sometimes repeats a cell in two adjacent row slices (store 8: 'Low' twice);
            # drop a fragment identical to one already taken for the same column.
            rec = {c: " ".join(dict.fromkeys(p[1][i] for p in parts if p[1][i])).strip() or None
                   for i, c in enumerate(STORE_COLS)}
            rec["source_page"] = page_no
            stores.append(rec)

    df = pd.DataFrame(stores)
    df["store"] = df["store"].astype(int)
    df["zone"] = pd.to_numeric(df["zone"], errors="coerce").astype("Int64")
    df["status"] = None
    closed = df["address"].eq("Closed")
    df.loc[closed, "status"] = "closed"
    df.loc[closed, "address"] = None
    renamed = df["city"].fillna("").str.contains("Now known as")
    df.loc[renamed, "status"] = df.loc[renamed, "city"]
    df.loc[renamed, "city"] = None
    assert df["store"].is_unique
    return df.sort_values("store").reset_index(drop=True)


# --------------------------------------------------------------------------- data dictionary
TYPED_VAR = re.compile(r"^(\w+) (.+?) (Numeric|numeric|Character) (\d+)$")


def typed_vars(pdf, pages) -> list[dict]:
    out = []
    for p in pages:
        for line in page_text(pdf, p).splitlines():
            m = TYPED_VAR.match(line.strip())
            if m and m.group(1) != "Variable":
                out.append({"variable": m.group(1).lower(), "description": m.group(2),
                            "type": m.group(3).capitalize(), "length": int(m.group(4)), "page": p})
    return out


def demo_vars(pdf) -> list[dict]:
    out, on = [], False
    for p in (7, 8):
        for line in page_text(pdf, p).splitlines():
            if line.startswith("Variable Name Description"):
                on = True
                continue
            m = re.match(r"^([a-z0-9]+) (.+)$", line.strip())
            if on and m:
                out.append({"variable": m.group(1), "description": m.group(2), "page": p})
    return out


def between(pdf, page_no: int, start: str, stop: str | None) -> str:
    t = page_text(pdf, page_no)
    i = t.index(start)
    j = t.index(stop, i) if stop else len(t)
    return t[i:j].strip()


def actual_columns() -> dict[str, list[str]]:
    cols = {}
    for name in ("wber.csv", "upcber.csv"):
        cols[name] = [c.lower() for c in pd.read_csv(RAW / name, nrows=0, encoding="latin-1").columns]
    for key, path in (("demo.dta", RAW / "demo_stata" / "demo.dta"),
                      ("ccount.dta", RAW / "ccount_stata" / "ccount.dta")):
        with pd.read_stata(path, iterator=True) as r:
            cols[key] = [c.lower() for c in r.read(1).columns]
    return cols


def table_md(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def compress_names(names: list[str]) -> str:
    """`selas1`, ..., `selas24` -> `selas1..24`; other names unchanged, order kept."""
    groups: dict[str, list[int]] = {}
    order: list[str] = []
    for n in names:
        m = re.fullmatch(r"([a-z]+?)(\d+)", n)
        key = m.group(1) + "#" if m else n
        if key not in groups:
            groups[key] = []
            order.append(key)
        if m:
            groups[key].append(int(m.group(2)))
    out = []
    for key in order:
        nums = groups[key]
        if not key.endswith("#"):
            out.append(f"`{key}`")
        elif len(nums) == 1:
            out.append(f"`{key[:-1]}{nums[0]}`")
        else:
            out.append(f"`{key[:-1]}{min(nums)}..{max(nums)}`")
    return ", ".join(out)


def coverage_md(documented: list[str], actual: list[str], file: str) -> str:
    doc, act = set(documented), set(actual)
    missing = [c for c in actual if c not in doc]
    absent = [c for c in documented if c not in act]
    s = f"**Check against `{file}`:** {len(act & doc)} of {len(act)} columns in the file are documented in the PDF."
    if missing:
        s += f"\n\nIn the file but **not documented in the PDF** ({len(missing)}): " + compress_names(missing)
    if absent:
        s += f"\n\nDocumented in the PDF but **not in the file** ({len(absent)}): " + ", ".join(f"`{c}`" for c in absent)
    near = [(a, m) for a in absent for m in missing if a.replace("shop", "shp") == m or a.replace("shop", "shpk") == m]
    if near:
        s += ("\n\nName mismatch only (not confirmed by the PDF that they are the same variable): "
              + ", ".join(f"PDF `{a}` ~ file `{m}`" for a, m in near))
    return s


def quote(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines())


def build_dictionary(pdf, sale_remark: str) -> str:
    cols = actual_columns()
    mov = typed_vars(pdf, [11])
    upc = typed_vars(pdf, [9])
    cc = typed_vars(pdf, [4, 5, 6])
    demo = demo_vars(pdf)
    for v in mov:  # the movement table on p. 11 is headed "The UPC files contain..." - a typo in the manual
        v["page"] = 11

    md = [
        "# Dominick's data dictionary",
        "",
        "Generated by `scripts/extract_reference.py` from `docs/Dominicks-Manual-and-Codebook_KiltsCenter.pdf` "
        "(Kilts Center for Marketing, University of Chicago Booth School of Business; academic use only).",
        "Every definition cites its PDF page (PDF page index = printed page number in this manual). "
        "Text in quotes is verbatim from the PDF. Columns that exist in our files but are not in the PDF are listed "
        "explicitly; their meaning is **unknown** until documented elsewhere.",
        "",
        "## Movement files (`wber.csv`, `wsdr.csv`)",
        "",
        "Variable list: p. 11 (the PDF heads this table \"The UPC files contain the following variables\", "
        "but it lists the movement variables). Remarks: p. 10.",
        "",
        table_md(mov, ["variable", "description", "type", "length", "page"]),
        "| price_hex | Full-precision price in hexadecimal (CSV files only) | | | 3 |",
        "| profit_hex | Full-precision profit in hexadecimal (CSV files only) | | | 3 |",
        "",
        "Remarks (p. 10):",
        "",
        quote(between(pdf, 10, "1. UPC:", None)),
        "",
        "CSV note (p. 3):",
        "",
        quote(between(pdf, 3, "We have provided these files in CSV format", "• Download Table")),
        "",
        coverage_md([v["variable"] for v in mov] + ["price_hex", "profit_hex"], cols["wber.csv"], "wber.csv / wsdr.csv"),
        "",
        "## UPC files (`upcber.csv`, `upcsdr.csv`)",
        "",
        table_md(upc, ["variable", "description", "type", "length", "page"]),
        "",
        "Remarks (p. 9):",
        "",
        quote(between(pdf, 9, "1. UPC:", "Variable Description Type Length")),
        "",
        coverage_md([v["variable"] for v in upc], cols["upcber.csv"], "upcber.csv / upcsdr.csv"),
        "",
        "## Store-specific demographics (`demo.dta`)",
        "",
        quote(between(pdf, 7, "The demographics file consists", "Files can be downloaded")),
        "",
        table_md(demo, ["variable", "description", "page"]),
        "",
        coverage_md([v["variable"] for v in demo], cols["demo.dta"], "demo.dta"),
        "",
        "Zone / price-tier note (p. 19):",
        "",
        quote(between(pdf, 19, "When the Dominick's data was collected", None)),
        "",
        "## Customer count (`ccount.dta`)",
        "",
        quote(between(pdf, 4, "The customer count file includes", "Files can be downloaded")),
        "",
        table_md(cc, ["variable", "description", "type", "length", "page"]),
        "",
        coverage_md([v["variable"] for v in cc], cols["ccount.dta"], "ccount.dta"),
        "",
        "## Sale codes",
        "",
        "See `data/reference/sale_codes.csv`. Verbatim (p. 10):",
        "",
        quote(sale_remark),
        "",
    ]
    return "\n".join(md)


# --------------------------------------------------------------------------- main
def main() -> None:
    REF.mkdir(parents=True, exist_ok=True)
    with pdfplumber.open(PDF) as pdf:
        print(f"PDF pages: {len(pdf.pages)}")
        all_text = {i: page_text(pdf, i) for i in range(1, len(pdf.pages) + 1)}

        weeks = extract_weeks(pdf)
        weeks.to_csv(REF / "weeks.csv", index=False)
        print(f"weeks.csv: {len(weeks)} weeks ({weeks.week.min()}-{weeks.week.max()}), "
              f"{weeks.special_event.notna().sum()} with a special event")

        sale_codes, remark = extract_sale_codes(pdf, all_text)
        sale_codes.to_csv(REF / "sale_codes.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
        print("sale_codes.csv:")
        print(sale_codes[["sale_code", "definition", "documented_in_pdf", "source_page"]].to_string(index=False))

        stores = extract_stores(pdf)
        stores.to_csv(REF / "stores.csv", index=False)
        print(f"stores.csv: {len(stores)} stores, {stores.status.eq('closed').sum()} closed, "
              f"{stores.zone.isna().sum()} without zone")

        DICT_MD.write_text(build_dictionary(pdf, remark), encoding="utf-8")
        print(f"wrote {DICT_MD.relative_to(ROOT)}")

    # Week coverage check: weeks 1 and 399 and every movement week must be in weeks.csv.
    known = set(weeks["week"])
    assert {1, 399} <= known, "week 1 or 399 missing"
    for cat in ("ber", "sdr"):
        mw = set(duckdb.sql(
            f"select distinct WEEK from read_csv('{(RAW / f'w{cat}.csv').as_posix()}')").df()["WEEK"])
        missing = sorted(mw - known)
        print(f"w{cat}.csv: {len(mw)} distinct weeks, missing from weeks.csv: {missing or 'none'}")
        assert not missing


if __name__ == "__main__":
    main()
