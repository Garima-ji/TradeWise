"""Raw -> Parquet ingestion (Phase 1).

  movement CSVs -> data/processed/movement/category={ber,sdr}/data.parquet  (DuckDB, streaming)
  UPC CSVs      -> data/processed/upc_{ber,sdr}.parquet
  demo.dta      -> data/processed/demographics.parquet
  ccount.dta    -> data/processed/customer_count_daily.parquet          (chunked)

No filtering: every raw row is kept (ok==0 and price==0 included); filtering happens in dbt.
Only price_hex/profit_hex are dropped. Row counts are checked before vs after for every file.
data/raw/ is only ever read.

Usage: python -m tradewise.ingest [--raw DIR] [--out DIR] [--categories ber sdr]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = ("ber", "sdr")

# Explicit types: the CSV sniffer must not guess (e.g. SALE is empty for most rows).
MOVEMENT_TYPES = {
    "STORE": "INTEGER", "UPC": "BIGINT", "WEEK": "SMALLINT", "MOVE": "INTEGER", "QTY": "INTEGER",
    "PRICE": "DOUBLE", "SALE": "VARCHAR", "PROFIT": "DOUBLE", "OK": "TINYINT",
    "PRICE_HEX": "VARCHAR", "PROFIT_HEX": "VARCHAR",
}
DROP_COLS = {"PRICE_HEX", "PROFIT_HEX"}
CCOUNT_CHUNK = 50_000


def _check(name: str, before: int, after: int) -> dict:
    status = "OK" if before == after else "MISMATCH"
    print(f"  {name:<32} raw rows {before:>12,}  parquet rows {after:>12,}  {status}")
    if before != after:
        raise RuntimeError(f"row count mismatch for {name}: {before} != {after}")
    return {"file": name, "rows_raw": before, "rows_parquet": after}


def _stata_nobs(reader) -> int:
    """Row count from the .dta header (pandas exposes no public attribute; header is parsed on first read)."""
    return int(reader._nobs)


def _parquet_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def ingest_movement(raw: Path, out: Path, cat: str, con: duckdb.DuckDBPyConnection) -> dict:
    src = (raw / f"w{cat}.csv").as_posix()
    dest_dir = out / "movement" / f"category={cat}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "data.parquet"
    reader = f"read_csv('{src}', header=true, columns={MOVEMENT_TYPES!r})"
    keep = ", ".join(f"{c} AS {c.lower()}" for c in MOVEMENT_TYPES if c not in DROP_COLS)

    before = con.execute(f"SELECT count(*) FROM {reader}").fetchone()[0]
    con.execute(f"COPY (SELECT {keep} FROM {reader}) TO '{dest.as_posix()}' "
            f"(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)")
    return _check(f"w{cat}.csv", before, _parquet_rows(dest))


def ingest_upc(raw: Path, out: Path, cat: str) -> dict:
    src = raw / f"upc{cat}.csv"
    dest = out / f"upc_{cat}.parquet"
    df = pd.read_csv(src, encoding="latin-1", dtype={"DESCRIP": "string", "SIZE": "string"})
    df.columns = df.columns.str.lower()
    with open(src, "rb") as f:  # independent count: data lines in the file (header excluded)
        before = sum(1 for line in f if line.strip()) - 1
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dest)
    return _check(src.name, before, _parquet_rows(dest))


def ingest_demo(raw: Path, out: Path) -> dict:
    src = raw / "demo_stata" / "demo.dta"
    dest = out / "demographics.parquet"
    with pd.read_stata(src, iterator=True) as r:
        df = r.read()
        before = _stata_nobs(r)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), dest)
    return _check(src.name, before, _parquet_rows(dest))


def ingest_ccount(raw: Path, out: Path, chunksize: int = CCOUNT_CHUNK) -> dict:
    src = raw / "ccount_stata" / "ccount.dta"
    dest = out / "customer_count_daily.parquet"
    writer, schema = None, None
    try:
        with pd.read_stata(src, chunksize=chunksize) as r:
            for chunk in r:
                table = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer is None:
                    # Numerics as float64 / int64 so a later chunk can't break the schema.
                    schema = pa.schema([
                        pa.field(f.name, pa.string() if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)
                                 else pa.int64() if pa.types.is_integer(f.type) else pa.float64())
                        for f in table.schema
                    ])
                    writer = pq.ParquetWriter(dest, schema, compression="zstd")
                writer.write_table(table.cast(schema))
            before = _stata_nobs(r)
    finally:
        if writer is not None:
            writer.close()
    return _check(src.name, before, _parquet_rows(dest))


def run(raw: Path, out: Path, categories=CATEGORIES) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with duckdb.connect() as con:
        for cat in categories:
            results.append(ingest_movement(raw, out, cat, con))
    for cat in categories:
        results.append(ingest_upc(raw, out, cat))
    results.append(ingest_demo(raw, out))
    results.append(ingest_ccount(raw, out))
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    a = p.parse_args()
    print(f"Ingesting {a.raw} -> {a.out}")
    run(a.raw, a.out, a.categories)
    print("All row counts match.")


if __name__ == "__main__":
    main()
