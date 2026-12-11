"""Source side: the DuckDB warehouse, opened read-only."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator

import duckdb
import pyarrow as pa

from .typemap import pg_type

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT / "data" / "processed" / "warehouse" / "tradewise.duckdb"


@dataclass(frozen=True)
class Column:
    name: str
    source_type: str
    target_type: str


def qd(name: str) -> str:
    """Quote a DuckDB identifier."""
    return '"' + name.replace('"', '""') + '"'


class Source:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"source warehouse not found: {self.path}")
        self.con = duckdb.connect(str(self.path), read_only=True)

    def close(self) -> None:
        self.con.close()

    def fingerprint(self) -> dict:
        st = self.path.stat()
        return {"path": str(self.path), "bytes": st.st_size, "modified": st.st_mtime}

    def tables(self) -> set[str]:
        rows = self.con.execute(
            "select table_name from information_schema.tables where table_schema = 'main'").fetchall()
        return {r[0] for r in rows}

    def columns(self, table: str) -> list[Column]:
        rows = self.con.execute(
            "select column_name, data_type from information_schema.columns "
            "where table_schema = 'main' and table_name = ? order by ordinal_position", [table]).fetchall()
        if not rows:
            raise ValueError(f"table {table} not found in source")
        return [Column(n, t, pg_type(t)) for n, t in rows]

    def count(self, table: str) -> int:
        return self.con.execute(f"select count(*) from {qd(table)}").fetchone()[0]

    def scalar(self, sql: str, params=None):
        return self.con.execute(sql, params or []).fetchone()[0]

    def fetchall(self, sql: str, params=None) -> list[tuple]:
        return self.con.execute(sql, params or []).fetchall()

    def batches(self, table: str, columns: list[Column], batch_size: int) -> Iterator[pa.Table]:
        """The table in chunks of batch_size rows (the last one smaller). DuckDB streams in small
        vectors; they are regrouped here so each COPY carries a full batch."""
        cols = ", ".join(qd(c.name) for c in columns)
        reader = self.con.sql(f"select {cols} from {qd(table)}").to_arrow_reader(batch_size)
        pending: list[pa.RecordBatch] = []
        n = 0
        for rb in reader:
            pending.append(rb)
            n += rb.num_rows
            if n >= batch_size:
                t = pa.Table.from_batches(pending)
                yield t.slice(0, batch_size)
                rest = t.slice(batch_size)
                pending, n = rest.to_batches(), rest.num_rows
        if n:
            yield pa.Table.from_batches(pending, schema=reader.schema)
