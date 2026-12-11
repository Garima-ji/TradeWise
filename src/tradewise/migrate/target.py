"""Target side: PostgreSQL. Loading, promotion, rollback and the migration log.

Naming in the target schema (default "tradewise"):
  <table>             live
  <table>__incoming   loaded by the current run, not live yet
  <table>__previous   what was live before the last promotion (rollback target)
  _migration_log      one row per load / validate / promote / rollback, with details as jsonb
"""
from __future__ import annotations

import io
import json
import re
from datetime import datetime, UTC

import psycopg
import pyarrow as pa
import pyarrow.csv as pacsv
from psycopg import sql

from .source import Column

INCOMING = "__incoming"
PREVIOUS = "__previous"


def mask_url(url: str) -> str:
    """postgresql://user:secret@host/db -> postgresql://user:***@host/db"""
    return re.sub(r"(://[^:/@]+:)[^@]*@", r"\1***@", url)


class Target:
    def __init__(self, url: str, schema: str = "tradewise"):
        self.url = url
        self.schema = schema
        self.con = psycopg.connect(url, autocommit=True)
        with self.con.cursor() as cur:
            cur.execute(sql.SQL("create schema if not exists {}").format(sql.Identifier(schema)))
            cur.execute(sql.SQL("""
                create table if not exists {}._migration_log (
                    id bigserial primary key,
                    run_id text not null,
                    cohort text not null,
                    action text not null,
                    status text not null,
                    at timestamptz not null default now(),
                    details jsonb
                )""").format(sql.Identifier(schema)))

    def close(self) -> None:
        self.con.close()

    # ---- naming -------------------------------------------------------------------------------
    def ident(self, table: str) -> sql.Composed:
        return sql.Identifier(self.schema, table)

    def ref(self, table: str) -> str:
        """Plain-text qualified, quoted name for hand-written SQL (data tests, profiles)."""
        return self.ident(table).as_string(self.con)

    @staticmethod
    def quote(name: str) -> str:
        return '"' + name.replace('"', '""') + '"'

    # ---- reads --------------------------------------------------------------------------------
    def exists(self, table: str) -> bool:
        with self.con.cursor() as cur:
            cur.execute("select to_regclass(%s) is not null", [f'"{self.schema}"."{table}"'])
            return cur.fetchone()[0]

    def scalar(self, query: str, params=None):
        with self.con.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchone()[0]

    def fetchall(self, query: str, params=None) -> list[tuple]:
        with self.con.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()

    def columns(self, table: str) -> list[tuple[str, str]]:
        """(name, type as format_type prints it) in column order."""
        return self.fetchall(
            """select a.attname, format_type(a.atttypid, a.atttypmod)
               from pg_attribute a join pg_class c on c.oid = a.attrelid
               join pg_namespace n on n.oid = c.relnamespace
               where n.nspname = %s and c.relname = %s and a.attnum > 0 and not a.attisdropped
               order by a.attnum""", [self.schema, table])

    # ---- load ---------------------------------------------------------------------------------
    def create_incoming(self, table: str, columns: list[Column]) -> str:
        name = table + INCOMING
        cols = sql.SQL(", ").join(
            sql.SQL("{} {}").format(sql.Identifier(c.name), sql.SQL(c.target_type)) for c in columns)
        with self.con.cursor() as cur:
            cur.execute(sql.SQL("drop table if exists {}").format(self.ident(name)))
            # Unlogged while loading: no WAL for the bulk copy. Made logged before it goes live.
            cur.execute(sql.SQL("create unlogged table {} ({})").format(self.ident(name), cols))
        return name

    def copy_batch(self, table: str, columns: list[Column], batch: pa.Table) -> int:
        """COPY one Arrow batch as CSV. Non-null values are quoted, nulls are bare empty fields,
        so PostgreSQL keeps '' and NULL apart."""
        buf = io.BytesIO()
        pacsv.write_csv(batch, buf, pacsv.WriteOptions(include_header=False, quoting_style="all_valid"))
        names = sql.SQL(", ").join(sql.Identifier(c.name) for c in columns)
        stmt = sql.SQL("copy {} ({}) from stdin (format csv)").format(self.ident(table), names)
        with self.con.cursor() as cur:
            with cur.copy(stmt) as cp:
                cp.write(buf.getvalue())
        return batch.num_rows

    def analyze(self, table: str) -> None:
        with self.con.cursor() as cur:
            cur.execute(sql.SQL("analyze {}").format(self.ident(table)))

    # ---- promotion / rollback (each one transaction) -------------------------------------------
    def promote(self, tables: list[str], keys: dict[str, tuple[str, ...]], run_id: str) -> None:
        """incoming -> live for every table, previous kept; all or nothing."""
        tag = re.sub(r"[^a-z0-9]", "", run_id.lower())[-10:]
        with self.con.transaction():
            with self.con.cursor() as cur:
                for t in tables:
                    inc = t + INCOMING
                    cur.execute(sql.SQL("alter table {} set logged").format(self.ident(inc)))
                    if t in keys:
                        # Re-checks uniqueness inside the transaction: a duplicate aborts the promotion.
                        cur.execute(sql.SQL("alter table {} add constraint {} primary key ({})").format(
                            self.ident(inc), sql.Identifier(f"{t}_pk_{tag}"),
                            sql.SQL(", ").join(sql.Identifier(k) for k in keys[t])))
                    cur.execute(sql.SQL("drop table if exists {}").format(self.ident(t + PREVIOUS)))
                    cur.execute(sql.SQL("alter table if exists {} rename to {}").format(
                        self.ident(t), sql.Identifier(t + PREVIOUS)))
                    cur.execute(sql.SQL("alter table {} rename to {}").format(
                        self.ident(inc), sql.Identifier(t)))

    def rollback(self, tables: list[str]) -> None:
        """Swap live and previous for every table; all or nothing. Running it twice rolls forward."""
        missing = [t for t in tables if not self.exists(t + PREVIOUS)]
        if missing:
            raise RuntimeError(f"no previous version to roll back to for: {', '.join(missing)}")
        with self.con.transaction():
            with self.con.cursor() as cur:
                for t in tables:
                    swap = t + "__swap"
                    cur.execute(sql.SQL("alter table if exists {} rename to {}").format(
                        self.ident(t), sql.Identifier(swap)))
                    cur.execute(sql.SQL("alter table {} rename to {}").format(
                        self.ident(t + PREVIOUS), sql.Identifier(t)))
                    cur.execute(sql.SQL("alter table if exists {} rename to {}").format(
                        self.ident(swap), sql.Identifier(t + PREVIOUS)))

    def drop_incoming(self, tables: list[str]) -> None:
        with self.con.cursor() as cur:
            for t in tables:
                cur.execute(sql.SQL("drop table if exists {}").format(self.ident(t + INCOMING)))

    # ---- log ----------------------------------------------------------------------------------
    def log(self, run_id: str, cohort: str, action: str, status: str, details: dict | None = None) -> None:
        with self.con.cursor() as cur:
            cur.execute(sql.SQL("insert into {}._migration_log (run_id, cohort, action, status, details) "
                                "values (%s, %s, %s, %s, %s)").format(sql.Identifier(self.schema)),
                        [run_id, cohort, action, status, json.dumps(details or {}, default=str)])

    def history(self, limit: int = 50) -> list[tuple]:
        return self.fetchall(sql.SQL("select at, run_id, cohort, action, status from {}._migration_log "
                                     "order by id desc limit %s").format(sql.Identifier(self.schema)), [limit])

    def last_event(self, cohort: str, actions: tuple[str, ...]) -> datetime | None:
        return self.scalar(sql.SQL("select max(at) from {}._migration_log where cohort = %s and action = any(%s) "
                                   "and status = 'OK'").format(sql.Identifier(self.schema)), [cohort, list(actions)])


def now_utc() -> datetime:
    return datetime.now(UTC)
